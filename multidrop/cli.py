"""Command line front end: the only module in this package that prints.

Two commands:

* ``multidrop info INPUT.jpg`` reports what a codestream is: process, sampling,
  iMCU grid, block grid, and what one canvas of its coefficients would cost.
* ``multidrop assemble OUT.jpg`` places tiles onto one canvas and writes a
  single codestream.

Tile positions come from a manifest file, one ``x,y,path`` line per tile in
painter order, or from ``--dir`` plus ``--grid`` for a regular grid of
same-sized tiles.  In the ``--dir`` form a name of the shape ``C_L.jpg`` (column
``C``, row ``L``) carries the position of its own tile, and the painter order is
row first, then column; a directory whose names all lack that shape is walked in
sorted order, row-major.  Mixing the two is refused.  A refusal exits 1 with the
constraint that failed and leaves no output file: the library refuses before
writing anything, the CLI only reports it.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from . import inputs
from .assemble import DEFAULT_BACKING, PlacementError, Tile, assemble_to
from .grid import BAND_COUNTS, blocks_for
from .jpeg import headers
from .jpeg import metadata as meta
from .jpeg.libjpeg import BACKINGS, LibjpegError
from .meminfo import peak_rss_kib
from .naming import NamingError, is_tile, outside_grid, placed_tiles
from .parallel import ParallelReport, assemble_parallel_to

LOGGER = logging.getLogger("multidrop")

GRID_RE = re.compile(r"^(\d+)\s*[xX]\s*(\d+)$")


class CliError(Exception):
    """A problem the user can act on: reported as one line, exit 1."""


def _extent(text: str) -> tuple[int, int]:
    """Parse ``8x4`` or ``13000x6500``."""
    match = GRID_RE.match(text)
    if match is None:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"WIDTHxHEIGHT must be positive, got {text!r}")
    return width, height


def read_manifest(path: Path) -> list[Tile]:
    """Tiles from ``x,y,path`` lines, in file order: that is painter order.

    Blank lines and ``#`` comments are ignored; a relative path is resolved
    against the directory holding the manifest, so a manifest can move with the
    tiles it names.
    """
    tiles: list[Tile] = []
    for number, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            raise CliError(f"{path}:{number}: expected 'x,y,path', got {raw.strip()!r}")
        try:
            x, y = int(parts[0]), int(parts[1])
        except ValueError:
            raise CliError(
                f"{path}:{number}: x and y must be pixel offsets, got {parts[0]!r}, {parts[1]!r}"
            ) from None
        tile_path = Path(parts[2])
        if not tile_path.is_absolute():
            tile_path = path.parent / tile_path
        if not tile_path.is_file():
            raise CliError(f"{path}:{number}: no such tile: {tile_path}")
        # The path travels to the copy: the tile is read one mapping at a time, so a
        # manifest of a thousand tiles costs one tile of memory, not a thousand.
        tiles.append(Tile(x, y, tile_path, tile_path.name))
    if not tiles:
        raise CliError(f"{path}: no tile lines")
    return tiles


def grid_tiles(directory: Path, grid: tuple[int, int]) -> list[Tile]:
    """Tiles of a regular grid.

    A name of the shape ``C_L.jpg`` places its tile by itself: ``C`` is the
    column, ``L`` the row, and the painter order is row first then column,
    whatever the sort order of the names.  A directory whose names all lack that
    shape keeps the old rule: the sorted names walked row-major, with ``--grid``
    as the row length.  Mixing the two is refused, because the two rules disagree
    about where a tile belongs.

    The stride comes from the tile of column 0, row 0: a grid cut with
    ``jpegtran -crop`` has same-sized tiles except at the right and bottom edges,
    and those edges keep their own (smaller) raster.
    """
    paths = sorted(p for p in directory.iterdir() if is_tile(p))
    if not paths:
        raise CliError(f"{directory}: no .jpg tiles to read")
    columns, rows = grid
    try:
        placed = placed_tiles(paths)
    except NamingError as error:
        raise CliError(f"{directory}: {error}") from error
    if placed is None:
        cells = [(path, index % columns, index // columns) for index, path in enumerate(paths)]
    else:
        cells = [(item.path, item.column, item.row) for item in placed]
    loose = outside_grid(((column, row) for _, column, row in cells), columns, rows)
    if loose:
        raise CliError(
            f"{directory}: {len(loose)} tile(s) fall outside a {columns}x{rows} grid, the first "
            f"at column {loose[0][0]}, row {loose[0][1]}"
        )
    anchor = next((path for path, column, row in cells if (column, row) == (0, 0)), cells[0][0])
    with inputs.open_input(anchor, anchor.name) as data:
        stride = headers.parse(data)
    return [
        Tile(column * stride.width, row * stride.height, path, path.name)
        for path, column, row in cells
    ]


def describe_codestream(data: bytes, grid: tuple[int, int] | None) -> dict:
    """Structure of one codestream, plus the cost of one canvas of it."""
    image = headers.parse(data)
    report = image.to_dict()
    report["sampling"] = image.sampling_label()
    mcu_w, mcu_h = image.mcu_size
    report["mcu"] = [mcu_w, mcu_h]
    max_h = max(component.h_sampling for component in image.components)
    max_v = max(component.v_sampling for component in image.components)
    blocks = sum(
        blocks_for(image.width, component.h_sampling, max_h)
        * blocks_for(image.height, component.v_sampling, max_v)
        * 64
        for component in image.components
    )
    report["coefficient_samples"] = blocks
    report["coefficient_bytes"] = blocks * 2
    segments = meta.read(data)
    report["metadata"] = [
        {"kind": segment.kind, "marker": f"0x{segment.marker:02X}", "bytes": len(segment.payload)}
        for segment in segments
    ]
    report["metadata_bytes"] = sum(segment.size for segment in segments)
    if grid is not None:
        tile_w = -(-image.width // grid[0])
        tile_h = -(-image.height // grid[1])
        report["grid"] = list(grid)
        report["tile"] = [
            -(-tile_w // mcu_w) * mcu_w,
            -(-tile_h // mcu_h) * mcu_h,
        ]
    return report


def _add_assemble_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "output",
        type=Path,
        help="the single codestream to write",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        help="file of 'x,y,path' tile lines, in painter order (repeatable)",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        help=(
            "directory of tiles for a regular grid; a name C_L.jpg carries its "
            "column and row, other names are taken in sorted order, row-major"
        ),
    )
    parser.add_argument(
        "--grid",
        type=_extent,
        default=(8, 4),
        metavar="WxH",
        help="grid counts used with --dir (default: 8x4)",
    )
    parser.add_argument(
        "--canvas",
        type=_extent,
        metavar="WxH",
        help="output raster; by default the tiles' outer bounds",
    )
    parser.add_argument(
        "--backing",
        choices=tuple(BACKINGS),
        default=DEFAULT_BACKING,
        help=(
            "where the coefficient arrays live: the library's own manager, a "
            "file-backed mapping, or an anonymous mapping (default: "
            f"{DEFAULT_BACKING})"
        ),
    )
    parser.add_argument(
        "--window",
        type=int,
        metavar="MiB",
        help="resident coefficient window for a file backing",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="collect Huffman tables from the data instead of the standard tables",
    )
    parser.add_argument(
        "--metadata",
        choices=meta.POLICIES,
        default=meta.DEFAULT_POLICY,
        metavar="POLICY",
        help=(
            "APP and COM segments to carry onto the output, taken from the first tile: "
            "'exif-xmp' keeps the Exif and XMP blocks (the default), 'all' keeps every "
            "APP and COM segment that tile has, 'none' writes a bare codestream"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        choices=BAND_COUNTS,
        default=1,
        help=(
            "assemble the canvas in that many horizontal bands, one process each, and "
            "join their entropy payloads into one scan with restart markers "
            "(default: 1, one pass; needs --jobs 1 with --optimize)"
        ),
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="overwrite the output file if it exists",
    )
    parser.add_argument(
        "--report",
        type=Path,
        metavar="FILE",
        help="write the run report as JSON to FILE",
    )


def _report_payload(tiles: Sequence[Tile], report, peak_kib: int) -> dict:
    return {
        "jobs": 1,
        "tiles": len(tiles),
        "canvas": [report.canvas[0], report.canvas[1]],
        "mcu": [report.mcu[0], report.mcu[1]],
        "placements": [[rect.x, rect.y, rect.w, rect.h] for rect in report.placements],
        "overlaps": [
            [first, second, rect.x, rect.y, rect.w, rect.h]
            for first, second, rect in report.overlaps
        ],
        "source_bytes": report.source_bytes,
        "input_tile_bytes": report.input_tile_bytes,
        "output_bytes": report.output_bytes,
        "metadata": {
            "policy": report.metadata_policy,
            "bytes": report.metadata_bytes,
            "kinds": list(report.metadata_kinds),
        },
        "mapped_bytes": report.mapped_bytes,
        "released_bytes": report.released_bytes,
        "peak_rss_kib": peak_kib,
    }


def _parallel_payload(tiles: Sequence[Tile], run: ParallelReport, peak_kib: int) -> dict:
    return {
        "jobs": run.jobs,
        "tiles": len(tiles),
        "pastes": sum(band.tiles for band in run.bands),
        "canvas": [run.canvas[0], run.canvas[1]],
        "mcu": [run.mcu[0], run.mcu[1]],
        "restart_interval": run.restart_interval,
        "mcus": run.mcus,
        "markers": run.markers,
        "bands": [
            {
                "index": band.index,
                "rows": [band.y0, band.y0 + band.height],
                "mcu_rows": band.mcu_rows,
                "tiles": band.tiles,
                "crossed": band.crossed,
                "seconds": round(band.seconds, 3),
                "peak_rss_kib": band.peak_kib,
                "mapped_bytes": band.mapped_bytes,
                "released_bytes": band.released_bytes,
                "output_bytes": band.output_bytes,
            }
            for band in run.bands
        ],
        "source_bytes": run.source_bytes,
        "input_tile_bytes": run.input_tile_bytes,
        "output_bytes": run.output_bytes,
        "metadata": {
            "policy": run.metadata_policy,
            "bytes": run.metadata_bytes,
            "kinds": list(run.metadata_kinds),
        },
        "mapped_bytes": sum(band.mapped_bytes for band in run.bands),
        "released_bytes": sum(band.released_bytes for band in run.bands),
        "peak_rss_kib": peak_kib,
    }


def command_info(args: argparse.Namespace) -> int:
    try:
        with inputs.open_input(args.input, args.input.name) as data:
            report = describe_codestream(data, args.grid)
    except inputs.InputError as exc:
        raise CliError(str(exc)) from exc
    except headers.JpegStructureError as exc:
        raise CliError(f"{args.input}: {exc}") from exc
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"{args.input}: {report['width']}x{report['height']}, {report['process']}")
    print(
        f"  components {len(report['components'])}, sampling {report['sampling']}, "
        f"{report['precision']}-bit"
    )
    print(
        f"  iMCU {report['mcu'][0]}x{report['mcu'][1]}, scans {report['scans']}, "
        f"restart interval {report['restart_interval']}"
    )
    print(
        f"  one canvas of coefficients: {report['coefficient_bytes'] / 1048576:.0f} MiB "
        f"({report['coefficient_samples']} samples)"
    )
    listed = ", ".join(f"{item['kind']} {item['bytes']} B" for item in report["metadata"])
    print(f"  metadata: {listed or 'none'}, {report['metadata_bytes']} B with segment headers")
    if args.grid is not None:
        print(
            f"  grid {args.grid[0]}x{args.grid[1]} -> tiles {report['tile'][0]}x{report['tile'][1]}"
        )
    return 0


def command_assemble(args: argparse.Namespace) -> int:
    if args.manifest is None and args.dir is None:
        raise CliError("give tiles with --manifest FILE or with --dir DIRECTORY")
    if args.manifest is not None and args.dir is not None:
        raise CliError("--manifest and --dir are alternatives, not both")
    if args.output.exists() and not args.replace:
        raise CliError(f"{args.output} exists; pass --replace to overwrite it")
    if args.window is not None and args.window <= 0:
        raise CliError(f"--window must be positive, got {args.window}")
    if args.jobs > 1 and args.optimize:
        raise CliError(
            "--optimize optimizes Huffman tables per band; a spliced scan has one "
            "table set, so --optimize needs --jobs 1"
        )

    tiles: list[Tile] = []
    if args.dir is not None:
        tiles.extend(grid_tiles(args.dir, args.grid))
    for manifest in args.manifest or []:
        tiles.extend(read_manifest(manifest))
    window = (args.window << 20) if args.window else None

    started = time.perf_counter()
    # The codestream goes to a sibling name and is moved into place only once it
    # is whole: a run refused part way, or stopped by a write error, leaves
    # neither an output file nor a half file where a codestream was expected.
    staging = args.output.with_name(f"{args.output.name}.multidrop.part")
    complete = False
    try:
        if args.jobs == 1:
            report = assemble_to(
                staging,
                tiles,
                canvas=args.canvas,
                optimize_coding=args.optimize,
                backing=args.backing,
                memory_window=window,
                metadata=args.metadata,
            )
            payload = _report_payload(tiles, report, peak_rss_kib())
        else:
            run = assemble_parallel_to(
                staging,
                tiles,
                jobs=args.jobs,
                canvas=args.canvas,
                backing=args.backing,
                memory_window=window,
                metadata=args.metadata,
            )
            payload = _parallel_payload(tiles, run, peak_rss_kib())
        payload["seconds"] = round(time.perf_counter() - started, 3)
        payload["streamed"] = True
        staging.replace(args.output)
        complete = True
    finally:
        if not complete:
            staging.unlink(missing_ok=True)

    if args.report is not None:
        args.report.write_text(json.dumps(payload, indent=2))
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"{args.output}: {payload['canvas'][0]}x{payload['canvas'][1]} from "
        f"{payload['tiles']} tiles, iMCU {payload['mcu'][0]}x{payload['mcu'][1]}"
    )
    print(
        f"  bytes {payload['source_bytes']} -> {payload['output_bytes']} "
        f"(tiles {'+' if payload['output_bytes'] > payload['source_bytes'] else ''}"
        f"{100 * payload['output_bytes'] / payload['source_bytes'] - 100:.2f} %)"
    )
    metadata = payload["metadata"]
    if metadata["bytes"]:
        print(
            f"  metadata {metadata['policy']}: {'+'.join(metadata['kinds'])} "
            f"({metadata['bytes']} B) taken from the first tile"
        )
    largest = payload["input_tile_bytes"]
    print(
        f"  input {payload['source_bytes'] / 1048576:.1f} MiB in "
        f"{payload['tiles']} tile(s), largest {largest / 1048576:.2f} MiB: "
        "a path is mapped for one read at a time"
    )
    if payload["jobs"] > 1:
        print(
            f"  {payload['jobs']} bands joined by restart markers: interval "
            f"{payload['restart_interval']} MCUs, {payload['markers']} marker(s), "
            f"{payload['seconds']} s wall"
        )
        for band in payload["bands"]:
            crossed = f", {band['crossed']} tile(s) clipped" if band["crossed"] else ""
            print(
                f"    band {band['index']}: rows {band['rows'][0]}-{band['rows'][1]}, "
                f"{band['tiles']} tile(s), {band['seconds']:.2f} s, "
                f"peak {band['peak_rss_kib'] / 1024:.0f} MiB{crossed}"
            )
    if payload.get("overlaps"):
        print(f"  {len(payload['overlaps'])} overlapping pair(s), later tile wins")
    if payload["mapped_bytes"]:
        print(
            f"  backing {args.backing}: mapped {payload['mapped_bytes'] / 1048576:.0f} "
            f"MiB, released {payload['released_bytes'] / 1048576:.0f} MiB"
        )
    if payload["peak_rss_kib"]:
        print(f"  peak RSS {payload['peak_rss_kib'] / 1024:.0f} MiB")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="multidrop",
        description=(
            "reassemble one JPEG codestream from many, by copying DCT "
            "coefficients: no requantization, no pixel decode"
        ),
    )
    parser.add_argument("-v", "--verbose", action="count", default=0, help="log warnings and info")
    subcommands = parser.add_subparsers(dest="command", required=True)

    info = subcommands.add_parser("info", help="report the structure of a codestream")
    info.add_argument("input", type=Path)
    info.add_argument(
        "--grid",
        type=_extent,
        metavar="WxH",
        help="also report the tile size this image would split into",
    )
    info.add_argument("--json", action="store_true", help="machine-readable output")
    info.set_defaults(func=command_info)

    assemble_parser = subcommands.add_parser(
        "assemble", help="place tiles on one canvas and write one codestream"
    )
    _add_assemble_options(assemble_parser)
    assemble_parser.add_argument("--json", action="store_true", help="report as JSON")
    assemble_parser.set_defaults(func=command_assemble)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    level = logging.WARNING
    if args.verbose == 1:
        level = logging.INFO
    elif args.verbose > 1:
        level = logging.DEBUG
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")

    try:
        return args.func(args)
    except (
        CliError,
        PlacementError,
        LibjpegError,
        inputs.InputError,
        headers.JpegStructureError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
