"""Assemble many codestreams into one, in a single pass over one canvas.

The rules that cannot be bent:

* every tile must carry the same sampling, precision and quantization tables as
  the canvas it joins — a different table would silently requantize the copied
  coefficients (measured on the corpus: max |delta| 9 over the covered region);
* every tile must start on an iMCU boundary — otherwise its blocks straddle the
  destination's blocks and no coefficient copy can express the overlap;
* the canvas is sized from the output raster, never from a tile.

Structure is read with the pure-Python header parser before anything is opened
in libjpeg: geometry, compatibility and placement are all decidable there, which
 keeps the library objects to a minimum.  Tiles are then opened one at a time and
released as soon as they are pasted, so resident memory is one canvas plus one
tile, not one of each tile at once.

The coefficient write path emits no metadata of its own, so the APP and COM
segments are carried separately, from the first tile: see `jpeg/metadata.py`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .grid import (
    MAX_RESTART_INTERVAL,
    ComponentGeometry,
    PlacementError,
    Rect,
    blocks_for,
    fit_inside,
    is_aligned,
    plan_paste,
    unaligned_message,
)
from .jpeg import headers
from .jpeg import metadata as meta
from .jpeg.libjpeg import BACKINGS, Canvas, CoefficientSource

LOGGER = logging.getLogger("multidrop")

#: The library's own allocator ceiling, per object; ``None`` keeps the default.
#: A cap cannot be used to bound memory on the distribution build of libjpeg: it
#: has no virtual-array backing store, so asking for less than the planes need is
#: an error ("Backing store not supported"), not a paging trade.  Measured here:
#: one 15 MB 1x1 codestream reads fine uncapped (507 MiB of planes), four such
#: sources plus a canvas already exceed the default and fail.
DEFAULT_MAX_MEM: int | None = None

#: How the coefficient stores are backed; see ``libjpeg.BACKINGS``.  ``"file"`` is
#: the one that bounds resident memory: the planes live in a temporary file, and
#: the rows behind the access frontier are released from the page cache.
DEFAULT_BACKING = "library"


@dataclass(frozen=True)
class Tile:
    """One input codestream and where it belongs on the canvas."""

    x: int
    y: int
    data: bytes
    name: str = ""


@dataclass(frozen=True)
class TileSpec:
    """What a tile's codestream declares, read without libjpeg."""

    name: str
    width: int
    height: int
    precision: int
    process: str
    sampling: tuple[tuple[int, int], ...]
    quant_ids: tuple[int, ...]
    quant_tables: tuple[tuple[int, tuple[int, ...]], ...]

    @property
    def mcu(self) -> tuple[int, int]:
        return (
            8 * max(h for h, _ in self.sampling),
            8 * max(v for _, v in self.sampling),
        )

    def blocks(self, component: int) -> tuple[int, int]:
        """Block grid this tile's codestream must hold, per libjpeg's formula."""
        max_h = max(h for h, _ in self.sampling)
        max_v = max(v for _, v in self.sampling)
        h_samp, v_samp = self.sampling[component]
        return (
            blocks_for(self.width, h_samp, max_h),
            blocks_for(self.height, v_samp, max_v),
        )


@dataclass
class Report:
    """What the assembly did, for the caller to log or assert on."""

    canvas: tuple[int, int]
    mcu: tuple[int, int]
    placements: list[Rect] = field(default_factory=list)
    clipped: list[int] = field(default_factory=list)
    overlaps: list[tuple[int, int, Rect]] = field(default_factory=list)
    source_bytes: int = 0
    output_bytes: int = 0
    mapped_bytes: int = 0
    released_bytes: int = 0
    metadata_policy: str = meta.DEFAULT_POLICY
    metadata_bytes: int = 0
    metadata_kinds: tuple[str, ...] = ()


def read_spec(tile: Tile) -> TileSpec:
    """Parse one tile's headers, refusing what the copy path cannot express."""
    name = tile.name or f"tile at ({tile.x}, {tile.y})"
    try:
        image = headers.parse(tile.data)
    except headers.JpegStructureError as exc:
        raise PlacementError(f"{name}: {exc}") from exc
    if image.lossless or image.differential:
        raise PlacementError(
            f"{name}: {image.process_name} is not supported; the copy path handles "
            f"the sequential and progressive DCT processes"
        )
    if image.precision != 8:
        raise PlacementError(f"{name}: {image.precision}-bit samples are not supported, only 8-bit")
    return TileSpec(
        name=name,
        width=image.width,
        height=image.height,
        precision=image.precision,
        process=image.process_name,
        sampling=tuple((c.h_sampling, c.v_sampling) for c in image.components),
        quant_ids=tuple(c.quant_tbl_no for c in image.components),
        quant_tables=tuple(sorted(image.quant_tables.items())),
    )


def check_compatible(specs: Sequence[TileSpec]) -> None:
    """Refuse a set of tiles that cannot share one codestream.

    Tables are compared by value, not by id: a file may re-use one slot for two
    components, and two encoders may number identical tables differently.  The
    id each component points at is compared as well, because the assembled
    stream declares the tables of the first tile: a coefficient decoded through
    another component's table is requantized.
    """
    first = specs[0]
    for tile in specs[1:]:
        if len(tile.sampling) != len(first.sampling):
            raise PlacementError(
                f"{tile.name}: {len(tile.sampling)} components, but {first.name} has "
                f"{len(first.sampling)}"
            )
        if tile.precision != first.precision:
            raise PlacementError(
                f"{tile.name}: {tile.precision}-bit samples, but {first.name} is "
                f"{first.precision}-bit"
            )
        for index, (mine, theirs) in enumerate(zip(first.sampling, tile.sampling, strict=True)):
            if mine != theirs:
                raise PlacementError(
                    f"{tile.name}: component {index} is h{theirs[0]}v{theirs[1]}, but in "
                    f"{first.name} it is h{mine[0]}v{mine[1]}"
                )
        if tile.quant_ids != first.quant_ids:
            raise PlacementError(
                f"{tile.name}: its components point at quantization tables "
                f"{tile.quant_ids}, but {first.name} uses {first.quant_ids}"
            )
        if tile.quant_tables != first.quant_tables:
            raise PlacementError(
                f"{tile.name}: its quantization tables differ from {first.name}; "
                f"copying coefficients across different tables requantizes them"
            )


def _canvas_size(canvas: tuple[int, int] | None, rects: Sequence[Rect]) -> tuple[int, int]:
    if canvas is not None:
        width, height = canvas
        if width <= 0 or height <= 0:
            raise PlacementError(f"canvas size {width}x{height} is not positive")
        return (width, height)
    return (max(rect.right for rect in rects), max(rect.bottom for rect in rects))


def _geometry(component) -> ComponentGeometry:
    return ComponentGeometry(
        h_sampling=component.h_sampling,
        v_sampling=component.v_sampling,
        width_in_blocks=component.width_in_blocks,
        height_in_blocks=component.height_in_blocks,
    )


def _check_block_grid(source: CoefficientSource, spec: TileSpec) -> None:
    """Refuse a codestream whose block grid is smaller than its own headers claim.

    The parser says how many blocks a raster needs; the library says how many the
    file really carries.  A codestream that stops short would paste zeros, and a
    truncated scan is exactly the kind of input that produces that silently.
    """
    for index, component in enumerate(source.components):
        want_w, want_h = spec.blocks(index)
        if (component.width_in_blocks, component.height_in_blocks) != (want_w, want_h):
            raise PlacementError(
                f"{spec.name}: component {index} holds "
                f"{component.width_in_blocks}x{component.height_in_blocks} blocks, "
                f"its {spec.width}x{spec.height} raster needs {want_w}x{want_h}"
            )


def _crosscheck_exif_raster(
    carried: Sequence[meta.Segment], width: int, height: int, name: str
) -> None:
    """Warn when the Exif block of the first tile declares another raster.

    A metadata block copied onto a canvas of a different size describes a picture
    that is not this file.  That is what a resized multi-crop looks like: the
    tiles still carry the camera's dimensions, the canvas has the resized ones.
    The extent is not changed by it — a warning keeps the accident in the log.
    """
    for segment in carried:
        if segment.kind != meta.KIND_EXIF:
            continue
        declared = meta.declared_raster(segment.payload)
        if declared is not None and declared != (width, height):
            LOGGER.warning(
                "%s declares %dx%d in its Exif block, the canvas is %dx%d: "
                "the metadata describes a different raster",
                name,
                declared[0],
                declared[1],
                width,
                height,
            )
        return


def assemble(
    tiles: Iterable[Tile],
    *,
    canvas: tuple[int, int] | None = None,
    background: str = "zero",
    optimize_coding: bool = False,
    max_mem: int | None = DEFAULT_MAX_MEM,
    backing: str = DEFAULT_BACKING,
    memory_window: int | None = None,
    restart_interval: int = 0,
    clip_overhang: bool = False,
    metadata: str = meta.DEFAULT_POLICY,
) -> tuple[bytes, Report]:
    """Return the assembled codestream and a report of what was placed.

    Tiles are painted in list order: a later tile wins where two overlap.
    A tile whose origin is not on the iMCU grid is refused, never moved.
    Nothing is written when a rule is refused.

    ``restart_interval`` is the DRI value in MCUs: the scan then carries
    ``RSTn`` markers every so many MCUs, which is what lets several canvas
    bands be joined into one conform scan.  ``clip_overhang`` lets a tile cross
    the canvas's top or bottom edge and truncates it there — a band boundary is
    always a whole iMCU row, so no block is ever cut.

    ``metadata`` is the policy for the APP and COM segments of the **first** tile,
    which are the only metadata the output carries: ``"exif-xmp"`` keeps the Exif
    and XMP blocks, ``"all"`` keeps every APP and COM segment that tile has,
    ``"none"`` keeps none.  Payloads are copied verbatim, never merged.
    """
    if not 0 <= restart_interval <= MAX_RESTART_INTERVAL:
        raise PlacementError(
            f"restart_interval must be 0 (no reset) or 1..{MAX_RESTART_INTERVAL} "
            f"MCUs, got {restart_interval}"
        )
    if backing not in BACKINGS:
        raise PlacementError(f"backing must be one of {sorted(BACKINGS)}, got {backing!r}")
    try:
        meta.check_policy(metadata)
    except meta.MetadataError as exc:
        raise PlacementError(str(exc)) from exc
    if memory_window is not None and memory_window <= 0:
        raise PlacementError(f"memory_window must be positive, got {memory_window}")
    if background != "zero":
        raise PlacementError(f"background must be 'zero' for now, got {background!r}")

    tile_list = list(tiles)
    if not tile_list:
        raise PlacementError("no tiles to assemble")

    # Structure first, in pure Python: nothing is opened in libjpeg until every
    # placement rule and compatibility check has been settled.
    specs = [read_spec(tile) for tile in tile_list]
    check_compatible(specs)
    mcu = specs[0].mcu

    report = Report(canvas=(0, 0), mcu=mcu)
    rects: list[Rect] = []
    for tile, spec in zip(tile_list, specs, strict=True):
        size = Rect(0, 0, spec.width, spec.height)
        if not (is_aligned(tile.x, mcu[0]) and is_aligned(tile.y, mcu[1])):
            raise PlacementError(unaligned_message(Rect(tile.x, tile.y, 0, 0), size, mcu))
        rects.append(Rect(tile.x, tile.y, spec.width, spec.height))

    width, height = _canvas_size(canvas, rects)
    report.canvas = (width, height)
    canvas_rect = Rect(0, 0, width, height)
    for index, (rect, spec) in enumerate(zip(rects, specs, strict=True)):
        fit_inside(rect, Rect(0, 0, spec.width, spec.height), canvas_rect, clip_overhang)
        if rect.y < 0 or rect.bottom > height:
            report.clipped.append(index)
            LOGGER.info(
                "tile %s crosses the canvas edge and is cut at row %d",
                spec.name,
                height,
            )

    for index, (rect, spec) in enumerate(zip(rects, specs, strict=True)):
        for earlier in rects[:index]:
            overlap = earlier.intersection(rect)
            if overlap is not None:
                report.overlaps.append((rects.index(earlier), index, overlap))
                LOGGER.warning(
                    "tile %s covers %dx%d px already painted by tile %d",
                    spec.name,
                    overlap.w,
                    overlap.h,
                    index,
                )

    # The canvas is opened from the first tile's specs and that tile is released
    # again straight away: what stays resident is the canvas plus one tile, never
    # one tile per input piled up.  The encoder needs a live codestream for its
    # tables, so the first tile is read once more when the canvas is written.
    first_data = tile_list[0].data
    carried = meta.select(meta.read(first_data), metadata)
    report.metadata_policy = metadata
    report.metadata_bytes = sum(segment.size for segment in carried)
    report.metadata_kinds = tuple(segment.kind for segment in carried)
    _crosscheck_exif_raster(carried, width, height, specs[0].name)
    if carried:
        LOGGER.info(
            "carrying %s from tile %s onto the output", meta.describe(carried), specs[0].name
        )
    with CoefficientSource(
        first_data, specs[0].name, max_mem=max_mem, backing=backing, window_bytes=memory_window
    ) as opener:
        _check_block_grid(opener, specs[0])
        surface = Canvas(
            opener,
            width,
            height,
            pre_zero=True,
            max_mem=max_mem,
            backing=backing,
            window_bytes=memory_window,
        )
    try:
        for index, (rect, spec) in enumerate(zip(rects, specs, strict=True)):
            with CoefficientSource(
                tile_list[index].data,
                spec.name,
                max_mem=max_mem,
                backing=backing,
                window_bytes=memory_window,
            ) as source:
                _check_block_grid(source, spec)
                for component, geometry in enumerate(source.components):
                    plan = plan_paste(
                        rect,
                        Rect(0, 0, spec.width, spec.height),
                        canvas_rect,
                        _geometry(geometry),
                        _geometry(surface.components[component]),
                        component,
                        mcu,
                        clip_overhang,
                    )
                    for paste in plan:
                        surface.paste(
                            source,
                            paste.component,
                            dst_row=paste.dst_row,
                            src_row=paste.src_row,
                            nrows=paste.nrows,
                            dst_col=paste.dst_col,
                            src_col=paste.src_col,
                            ncols=paste.ncols,
                        )
        # Read the memory counters before encoding: the compressor's teardown
        # releases the shared manager's arrays and zeroes its counters.
        stats = surface.mem_stats()
        with CoefficientSource(
            first_data, specs[0].name, max_mem=max_mem, backing=backing, window_bytes=memory_window
        ) as template:
            out = surface.write(
                template,
                optimize_coding=optimize_coding,
                restart_interval=restart_interval,
            )
        # Metadata goes on last, in front of the tables libjpeg wrote: it is not
        # part of the coefficient copy, and keeping it out of the encode keeps the
        # band heads of `--jobs` comparable (see `splice._heads_agree`).
        out = meta.insert(out, carried)
    finally:
        surface.close()

    if stats:
        report.mapped_bytes, report.released_bytes = stats
    report.placements = rects
    report.source_bytes = sum(len(tile.data) for tile in tile_list)
    report.output_bytes = len(out)
    return out, report


def copy_codestream(
    data: bytes,
    *,
    optimize_coding: bool = False,
    max_mem: int | None = DEFAULT_MAX_MEM,
    backing: str = DEFAULT_BACKING,
    memory_window: int | None = None,
    metadata: str = meta.DEFAULT_POLICY,
) -> bytes:
    """One tile, one canvas: the single-source round trip the harness measures.

    Under the default policy the source's Exif and XMP come back out of the copy,
    which is the difference between "the same pixels" and "the same file".
    """
    out, _ = assemble(
        [Tile(0, 0, data, "source")],
        optimize_coding=optimize_coding,
        max_mem=max_mem,
        backing=backing,
        memory_window=memory_window,
        metadata=metadata,
    )
    return out
