"""Assemble the canvas in parallel: one horizontal band per worker.

The canvas is cut into bands of whole iMCU rows, one per worker.  Each worker
runs the ordinary single-pass assembly on its own slice, with a restart
interval that divides its MCU count, so its scan ends exactly where the band
ends.  The parent then joins the payloads with :mod:`multidrop.splice`: one
header, one scan, one restart counter.  Nothing is re-encoded, and the
coefficients are the same bytes the single pass would have written.

Why bands and not tiles: the copy path is one canvas of coefficient arrays that
one process walks in increasing row order — that order is what keeps the memory
manager's sweep frontier working.  A band is the largest unit that can be walked
on its own canvas without anyone sharing an array, and a horizontal cut is the
only one a JPEG scan can be reset at.

Each worker owns its canvas, its memory manager and its scratch mappings, so no
lock is needed anywhere: the peak is ``jobs`` times a band, never the canvas.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import inputs
from .assemble import (
    DEFAULT_BACKING,
    DEFAULT_MAX_MEM,
    Tile,
    _assemble,
    _canvas_size,
    _crosscheck_exif_raster,
    check_compatible,
    opened,
    read_spec,
)
from .grid import (
    Band,
    PlacementError,
    Rect,
    mcus_per_row,
    pick_restart_interval,
    split_bands,
)
from .jpeg import metadata as meta
from .meminfo import peak_rss_kib
from .splice import splice, splice_to

LOGGER = logging.getLogger("multidrop")


@dataclass(frozen=True)
class BandReport:
    """What one worker did, as the parent has to report it."""

    index: int
    y0: int
    height: int
    mcu_rows: int
    tiles: int
    crossed: int
    seconds: float
    peak_kib: int
    mapped_bytes: int
    released_bytes: int
    output_bytes: int


@dataclass(frozen=True)
class ParallelReport:
    """The parallel run: geometry, the shared interval, and one row per band."""

    jobs: int
    canvas: tuple[int, int]
    mcu: tuple[int, int]
    restart_interval: int
    mcus: int
    markers: int
    bands: tuple[BandReport, ...]
    seconds: float
    peak_kib: int
    output_bytes: int
    source_bytes: int
    #: Largest single input: what one mapping costs at the peak when the tiles come
    #: from paths (ADR 007).
    input_tile_bytes: int = 0
    metadata_policy: str = meta.DEFAULT_POLICY
    metadata_bytes: int = 0
    metadata_kinds: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Job:
    """One band's work, small enough to pickle to a worker."""

    tiles: tuple[Tile, ...]
    band: Band
    canvas_width: int
    restart_interval: int
    backing: str
    memory_window: int | None
    max_mem: int | None


def _assemble_band(job: _Job) -> tuple[bytes, BandReport]:
    """Worker side: assemble one band, and report what it cost."""
    band = job.band
    started = time.perf_counter()
    out, report = _assemble(
        job.tiles,
        canvas=(job.canvas_width, band.height),
        backing=job.backing,
        memory_window=job.memory_window,
        max_mem=job.max_mem,
        restart_interval=job.restart_interval,
        clip_overhang=True,
        # A band carries no metadata of its own: `splice` keeps band 0's head and
        # requires every other band's head to match it byte for byte, and the
        # first tile of each band has its own segments.  The parent puts the
        # chosen ones on the joined codestream, once.
        metadata="none",
    )
    elapsed = time.perf_counter() - started
    band_report = BandReport(
        index=band.index,
        y0=band.y0,
        height=band.height,
        mcu_rows=band.mcu_rows,
        tiles=len(job.tiles),
        crossed=sum(1 for rect in report.placements if rect.y < 0 or rect.bottom > band.height),
        seconds=elapsed,
        peak_kib=peak_rss_kib(),
        mapped_bytes=report.mapped_bytes,
        released_bytes=report.released_bytes,
        output_bytes=len(out),
    )
    return out, band_report


def _band_tiles(
    tiles: Sequence[Tile],
    specs: Sequence,
    band: Band,
) -> tuple[tuple[Tile, ...], int]:
    """Tiles that touch a band, shifted into the band's own coordinates.

    A tile that crosses the boundary is handed to both bands and cut at the
    edge by ``clip_overhang``: the boundary is a whole iMCU row, so each band
    gets its own rows of the same blocks.  That costs one extra decode of that
    tile, which is why the count is reported.
    """
    picked: list[Tile] = []
    crossed = 0
    for tile, spec in zip(tiles, specs, strict=True):
        bottom = tile.y + spec.height
        if tile.y >= band.bottom or bottom <= band.y0:
            continue
        if tile.y < band.y0 or bottom > band.bottom:
            crossed += 1
        # The bytes travel as the caller gave them: a path is opened by the worker
        # that pastes the tile, not carried across the process boundary as a buffer.
        picked.append(Tile(tile.x, tile.y - band.y0, tile.data, tile.name))
    return tuple(picked), crossed


def assemble_parallel(
    tiles: Iterable[Tile],
    *,
    jobs: int,
    canvas: tuple[int, int] | None = None,
    optimize_coding: bool = False,
    max_mem: int | None = DEFAULT_MAX_MEM,
    backing: str = DEFAULT_BACKING,
    memory_window: int | None = None,
    metadata: str = meta.DEFAULT_POLICY,
) -> tuple[bytes, ParallelReport]:
    """Assemble in ``jobs`` bands and join them into one codestream.

    The joined codestream is returned.  :func:`assemble_parallel_to` writes the
    same bytes onto a file and keeps the joined copy out of memory.
    """
    out, report = _assemble_parallel(
        tiles,
        jobs=jobs,
        canvas=canvas,
        optimize_coding=optimize_coding,
        max_mem=max_mem,
        backing=backing,
        memory_window=memory_window,
        metadata=metadata,
    )
    assert out is not None
    return out, report


def assemble_parallel_to(
    output: Path, tiles: Iterable[Tile], *, jobs: int, **options
) -> ParallelReport:
    """Assemble in bands onto an open file, returning the report.

    The join is written into the file as it is assembled: what is resident is one
    band payload at a time, not the joined codestream beside the bands it came
    from.  The file is opened truncated, so a run refused part way leaves a
    partial file: write to a sibling name and rename to get all or nothing.
    """
    fd = os.open(os.fspath(output), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        _, report = _assemble_parallel(tiles, jobs=jobs, out_fd=fd, **options)
    finally:
        os.close(fd)
    return report


def _assemble_parallel(
    tiles: Iterable[Tile],
    *,
    jobs: int,
    canvas: tuple[int, int] | None = None,
    optimize_coding: bool = False,
    max_mem: int | None = DEFAULT_MAX_MEM,
    backing: str = DEFAULT_BACKING,
    memory_window: int | None = None,
    metadata: str = meta.DEFAULT_POLICY,
    out_fd: int | None = None,
) -> tuple[bytes | None, ParallelReport]:
    """Assemble in ``jobs`` bands and join them into one codestream.

    ``jobs == 1`` is the single pass of :func:`multidrop.assemble`, byte for
    byte, and is what the default stays on.  ``optimize_coding`` is refused
    here by the caller, not silently ignored: each band would optimize its own
    Huffman tables and one scan can only carry one set.

    ``metadata`` follows the same policy as the single pass, and it is applied to
    the joined codestream: the segments are taken from the first tile of the whole
    set and inserted once, after the splice, never inside a band.

    ``out_fd`` is an already open descriptor.  The join is then written onto it,
    one band payload at a time, and the returned codestream is ``None``.  The
    carried segments go in right after ``SOI``, which is where ``meta.insert``
    puts them, so both paths write the same bytes.
    """
    if optimize_coding:
        raise PlacementError(
            "optimize_coding builds Huffman tables per band, and a spliced scan "
            "has one table set; assemble in one pass to optimize"
        )
    try:
        meta.check_policy(metadata)
    except meta.MetadataError as exc:
        raise PlacementError(str(exc)) from exc
    if jobs == 1:
        started = time.perf_counter()
        out, report = _assemble(
            tiles,
            canvas=canvas,
            backing=backing,
            memory_window=memory_window,
            max_mem=max_mem,
            metadata=metadata,
            out_fd=out_fd,
        )
        band = BandReport(
            index=0,
            y0=0,
            height=report.canvas[1],
            mcu_rows=-(-report.canvas[1] // report.mcu[1]),
            tiles=len(report.placements),
            crossed=0,
            seconds=time.perf_counter() - started,
            peak_kib=peak_rss_kib(),
            mapped_bytes=report.mapped_bytes,
            released_bytes=report.released_bytes,
            output_bytes=report.output_bytes,
        )
        return out, ParallelReport(
            jobs=1,
            canvas=report.canvas,
            mcu=report.mcu,
            restart_interval=0,
            mcus=mcus_per_row(report.canvas[0], report.mcu[0]) * band.mcu_rows,
            markers=0,
            bands=(band,),
            seconds=band.seconds,
            peak_kib=band.peak_kib,
            output_bytes=report.output_bytes,
            source_bytes=report.source_bytes,
            input_tile_bytes=report.input_tile_bytes,
            metadata_policy=report.metadata_policy,
            metadata_bytes=report.metadata_bytes,
            metadata_kinds=report.metadata_kinds,
        )

    tile_list = list(tiles)
    if not tile_list:
        raise PlacementError("no tiles to assemble")

    specs = [read_spec(tile) for tile in tile_list]
    check_compatible(specs)
    mcu = specs[0].mcu
    rects = [
        Rect(tile.x, tile.y, spec.width, spec.height)
        for tile, spec in zip(tile_list, specs, strict=True)
    ]
    width, height = _canvas_size(canvas, rects)

    # The metadata decision belongs to the parent: the workers assemble their bands
    # with no APP segment at all, so the heads splice cleanly and the output carries
    # one copy, from the first tile in painter order.  The read is the parent's own:
    # a path is mapped for it and released right after.
    first = specs[0]
    with opened(tile_list[0].data, first.name, expected_bytes=first.source_bytes) as data:
        carried = meta.select(meta.read(data), metadata)
    _crosscheck_exif_raster(carried, width, height, first.name)
    if carried:
        LOGGER.info(
            "carrying %s from tile %s onto the joined output",
            meta.describe(carried),
            first.name,
        )

    bands = split_bands(height, mcu[1], jobs)
    interval = pick_restart_interval(width, mcu[0], bands)
    mcus = mcus_per_row(width, mcu[0]) * sum(band.mcu_rows for band in bands)

    jobs_for_bands: list[_Job] = []
    for band in bands:
        picked, crossed = _band_tiles(tile_list, specs, band)
        if not picked:
            raise PlacementError(
                f"band {band.index} at rows {band.y0}..{band.bottom} holds no tile; a "
                f"band needs one tile to carry the quantization and Huffman tables"
            )
        LOGGER.info(
            "band %d: rows %d..%d, %d tile(s), %d crossing the edge",
            band.index,
            band.y0,
            band.bottom,
            len(picked),
            crossed,
        )
        jobs_for_bands.append(
            _Job(
                tiles=picked,
                band=band,
                canvas_width=width,
                restart_interval=interval,
                backing=backing,
                memory_window=memory_window,
                max_mem=max_mem,
            )
        )

    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(_assemble_band, jobs_for_bands))
    elapsed = time.perf_counter() - started

    streams = [codestream for codestream, _ in results]
    markers = mcus // interval - 1
    if out_fd is None:
        out = splice(
            streams,
            canvas_height=height,
            restart_interval=interval,
            total_mcus=mcus,
        )
        out = meta.insert(out, carried)
        written = len(out)
    else:
        # The join goes straight onto the descriptor: the parent never holds the
        # joined codestream, only the band payloads the workers sent back.
        out = None
        written = splice_to(
            out_fd,
            streams,
            canvas_height=height,
            restart_interval=interval,
            total_mcus=mcus,
            inject=meta.encode(carried),
        )
    LOGGER.info(
        "joined %d bands: interval %d MCUs, %d restart markers, %d -> %d bytes",
        jobs,
        interval,
        markers,
        sum(inputs.size_of(job.tiles[0].data) for job in jobs_for_bands),
        written,
    )
    sizes = [inputs.size_of(tile.data) for tile in tile_list]
    return out, ParallelReport(
        jobs=jobs,
        canvas=(width, height),
        mcu=mcu,
        restart_interval=interval,
        mcus=mcus,
        markers=markers,
        bands=tuple(report for _, report in results),
        seconds=elapsed,
        peak_kib=max(report.peak_kib for _, report in results),
        output_bytes=written,
        source_bytes=sum(sizes),
        input_tile_bytes=max(sizes),
        metadata_policy=metadata,
        metadata_bytes=sum(segment.size for segment in carried),
        metadata_kinds=tuple(segment.kind for segment in carried),
    )
