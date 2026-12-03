"""Milestone A gate: coefficient-exact round trip through the libjpeg shim.

For every input, in one process:

1. read the codestream structure in pure Python (``multidrop.jpeg.headers``);
2. read the coefficients through libjpeg (``CoefficientSource``);
3. cross-check the two views — this is what turns a wrong struct layout into a
   loud failure instead of corrupted memory;
4. encode a canvas holding a copy of those coefficients, in one pass;
5. re-read the result and compare every coefficient, then compare the decoded
   pixels (``djpeg -bmp`` digest) against the source.

Step 5 must be exact: identical coefficients through identical tables means the
entropy stream may differ only in end-of-scan padding.

Run:  python spike_a.py [--optimize] [--keep-fixtures]
"""

from __future__ import annotations

import argparse
import hashlib
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy

import multidrop
import paths
from multidrop.jpeg import headers
from multidrop.jpeg.libjpeg import CoefficientSource, LibjpegError, abi_probe, jpeg_lib_version

CORPUS = paths.corpus_dir()
FIXTURES = paths.fixtures_dir()


# ---------------------------------------------------------------- fixtures


def _run(cmd: list[str], stdin: Path | None = None) -> bytes:
    """Run a command, return stdout, raise with stderr on failure."""
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"command failed: {' '.join(cmd)}\n{proc.stderr.decode('utf-8', 'replace')}"
        )
    return proc.stdout


def peak_rss_mib() -> float:
    """High-water resident size of this process, in MiB."""
    with open("/proc/self/status", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def gradient_ppm(width: int, height: int) -> bytes:
    """A P6 pixmap with structure: gradients plus a hard edge.

    Flat or random pixels would let a broken coefficient path look fine; smooth
    gradients plus a discontinuity put energy in every DCT band and make a wrong
    block boundary visible in the comparisons.
    """
    rows = numpy.arange(height, dtype=numpy.int32)[:, None]
    cols = numpy.arange(width, dtype=numpy.int32)[None, :]
    ramp_x = (cols * 255) // max(width - 1, 1)
    ramp_y = (rows * 255) // max(height - 1, 1)
    luminance = (ramp_x + (rows > height // 2) * 32) % 256
    red, green, blue = numpy.broadcast_arrays(luminance, (ramp_x * 4) % 200, (ramp_y * 4) % 200)
    pixels = numpy.stack(
        (red.astype(numpy.uint8), green.astype(numpy.uint8), blue.astype(numpy.uint8)), axis=-1
    ).tobytes()
    return f"P6\n{width} {height}\n255\n".encode("ascii") + pixels


def seed_image() -> Path:
    """The image the fixtures are derived from.

    A corpus panorama when the corpus is on the machine, otherwise a synthetic
    codestream of the same raster: CI and a fresh clone have no panoramas, and
    the fixture recipes only need a real baseline JPEG to recompress.  Keeping
    the 5760x2880 raster keeps every fixture at the dimensions the grid tests
    assume, so the local run and the CI run exercise the same geometry.
    """
    corpus_seed = CORPUS / "gopromax1.JPG"
    if corpus_seed.is_file():
        return corpus_seed
    synthetic = FIXTURES / "seed.jpg"
    if not synthetic.is_file():
        FIXTURES.mkdir(parents=True, exist_ok=True)
        pixmap = FIXTURES / "seed.ppm"
        pixmap.write_bytes(gradient_ppm(5760, 2880))
        synthetic.write_bytes(_run(["cjpeg", "-quality", "85", str(pixmap)]))
        pixmap.unlink()
    return synthetic


def make_fixtures(source: Path) -> dict[str, Path]:
    """Build the coverage the corpus lacks: gray, restarts, progressive,
    arithmetic, 4:2:0, 4:4:4.  Idempotent: existing files are reused."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    bmp = FIXTURES / "base.bmp"
    if not bmp.exists():
        with open(bmp, "wb") as handle:
            handle.write(_run(["djpeg", "-bmp", "-nosmooth", str(source)]))
    recipes = {
        "gray.jpg": ["cjpeg", "-grayscale", "-quality", "85", str(bmp)],
        "restart.jpg": ["cjpeg", "-quality", "85", "-restart", "4", str(bmp)],
        "420.jpg": ["cjpeg", "-quality", "85", "-sample", "2x2,1x1,1x1", str(bmp)],
        "444.jpg": ["cjpeg", "-quality", "85", "-sample", "1x1,1x1,1x1", str(bmp)],
        "progressive.jpg": ["jpegtran", "-progressive", "-copy", "none", str(source)],
        "arithmetic.jpg": ["jpegtran", "-arithmetic", "-copy", "none", str(source)],
    }
    made: dict[str, Path] = {}
    for name, cmd in recipes.items():
        target = FIXTURES / name
        if not target.exists():
            target.write_bytes(_run(cmd))
        made[name] = target
    bmp.unlink(missing_ok=True)
    return made


# ------------------------------------------------------------------ checks


def cross_check(path: Path, src: CoefficientSource, struct: headers.JpegCodestream) -> list[str]:
    """Compare the libjpeg view with the pure-Python marker parse."""
    problems: list[str] = []
    if (src.width, src.height) != (struct.width, struct.height):
        problems.append(
            f"raster: libjpeg {src.width}x{src.height} vs markers {struct.width}x{struct.height}"
        )
    if src.num_components != len(struct.components):
        problems.append(
            f"components: libjpeg {src.num_components} vs markers {len(struct.components)}"
        )
    if src.precision != struct.precision:
        problems.append(f"precision: libjpeg {src.precision} vs markers {struct.precision}")
    if src.progressive != struct.progressive:
        problems.append(f"progressive: libjpeg {src.progressive} vs markers {struct.progressive}")
    if src.restart_interval != struct.restart_interval:
        problems.append(
            f"restart interval: libjpeg {src.restart_interval} vs markers {struct.restart_interval}"
        )
    for index, comp in enumerate(src.components):
        marker = struct.components[index]
        if (comp.h_sampling, comp.v_sampling) != (marker.h_sampling, marker.v_sampling):
            problems.append(
                f"component {index} sampling: libjpeg h{comp.h_sampling}v{comp.v_sampling} "
                f"vs markers h{marker.h_sampling}v{marker.v_sampling}"
            )
        if comp.quant_tbl_no != marker.quant_tbl_no:
            problems.append(
                f"component {index} quant id: libjpeg {comp.quant_tbl_no} "
                f"vs markers {marker.quant_tbl_no}"
            )
        want = struct.blocks(index)
        got = (comp.width_in_blocks, comp.height_in_blocks)
        if got != want:
            problems.append(f"component {index} blocks: libjpeg {got} vs markers {want}")
    tables_src = src.quant_tables()
    for table_id, values in struct.quant_tables.items():
        if table_id not in tables_src:
            problems.append(f"quant table {table_id}: missing from libjpeg")
        elif tuple(tables_src[table_id]) != values:
            problems.append(f"quant table {table_id}: values differ from the codestream")
    return problems


def compare_coefficients(a: CoefficientSource, b: CoefficientSource) -> tuple[int, str]:
    """Component-by-component, row-group-by-row-group coefficient diff."""
    mismatches = 0
    first = ""
    for index, comp in enumerate(a.components):
        other = b.components[index]
        if (comp.width_in_blocks, comp.height_in_blocks) != (
            other.width_in_blocks,
            other.height_in_blocks,
        ):
            return -1, (
                f"component {index} block grid {comp.width_in_blocks}x"
                f"{comp.height_in_blocks} vs {other.width_in_blocks}x"
                f"{other.height_in_blocks}"
            )
        rows_a = a.iter_coefficients(index)
        rows_b = b.iter_coefficients(index)
        row = 0
        for block_a, block_b in zip(rows_a, rows_b, strict=True):
            diff = block_a != block_b
            count = int(diff.sum())
            if count:
                mismatches += count
                if not first:
                    y, x, k = next(zip(*numpy.nonzero(diff), strict=True))
                    first = f"component {index} row {row + y} block {x} coefficient {k}"
            row += block_a.shape[0]
    return mismatches, first


def pixel_digest(path: Path) -> str:
    return hashlib.md5(_run(["djpeg", "-bmp", "-nosmooth", str(path)])).hexdigest()


@dataclass
class Result:
    name: str
    raster: str
    sampling: str
    scans: int
    source_bytes: int
    std_bytes: int
    opt_bytes: int
    coefficient_mismatches: int
    pixels_match: bool
    read_seconds: float
    write_seconds: float
    note: str

    def row(self) -> str:
        return (
            f"{self.name:<18} {self.raster:<12} {self.sampling:<18} "
            f"{self.source_bytes:>9} {self.std_bytes:>9} {self.opt_bytes:>9} "
            f"{self.coefficient_mismatches:>8} {'ok' if self.pixels_match else 'DIFF':>5} "
            f"{self.read_seconds:>6.2f} {self.write_seconds:>6.2f}  {self.note}"
        )


def check(path: Path, optimize: bool) -> Result:
    data = path.read_bytes()
    struct = headers.parse(data)

    start = time.perf_counter()
    src = CoefficientSource(data, name=path.name)
    read_seconds = time.perf_counter() - start

    problems = cross_check(path, src, struct)
    if problems:
        raise SystemExit(
            f"{path.name}: libjpeg and marker parsing disagree:\n  " + "\n  ".join(problems)
        )

    start = time.perf_counter()
    encoded = multidrop.copy_codestream(data)
    optimized = multidrop.copy_codestream(data, optimize_coding=True) if optimize else b""
    write_seconds = time.perf_counter() - start

    with CoefficientSource(encoded, name=f"{path.name}(re-read)") as again:
        mismatches, first = compare_coefficients(src, again)
    pixels_match = pixel_digest(path) == pixel_digest_src(path, encoded)
    src.close()

    note = ""
    if mismatches:
        note = f"first difference: {first}"
    # libjpeg's transcode path keeps the tables and the coefficients, but the
    # entropy process is whatever the compressor was configured for: an
    # arithmetic or progressive source comes back Huffman baseline unless the
    # destination is configured to match.  Record it instead of hiding it.
    written = headers.parse(encoded)
    if written.process_name != struct.process_name:
        note = (
            f"{note}; process {struct.process_name} -> {written.process_name}"
            f" ({struct.scans} scan -> {written.scans})"
        )
    return Result(
        name=path.name,
        raster=f"{struct.width}x{struct.height}",
        sampling=struct.sampling_label(),
        scans=struct.scans,
        source_bytes=len(data),
        std_bytes=len(encoded),
        opt_bytes=len(optimized),
        coefficient_mismatches=mismatches,
        pixels_match=pixels_match,
        read_seconds=read_seconds,
        write_seconds=write_seconds,
        note=note,
    )


def pixel_digest_src(path: Path, encoded: bytes) -> str:
    """Decode the written codestream the same way the source is decoded."""
    tmp = Path(f"/tmp/opencode/multidrop-roundtrip-{path.name}")
    tmp.write_bytes(encoded)
    try:
        return pixel_digest(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--optimize", action="store_true", help="also measure the optimize_coding=TRUE variant"
    )
    parser.add_argument("--only", metavar="NAME", help="run one input by file name")
    args = parser.parse_args(argv)

    print(f"libjpeg ABI: JPEG_LIB_VERSION={jpeg_lib_version()}")
    probe = abi_probe()
    for name in (
        "sizeof(jpeg_decompress_struct)",
        "sizeof(jpeg_component_info)",
        "sizeof(JBLOCK)",
        "sizeof(JCOEF)",
        "sizeof(void *)",
    ):
        print(f"  {name:<34} {probe[name]}")

    if not CORPUS.is_dir():
        raise SystemExit(f"corpus not found in {CORPUS}")
    fixtures = make_fixtures(CORPUS / "gopromax1.JPG")
    inputs = sorted(CORPUS.glob("*.JPG")) + sorted(CORPUS.glob("*.jpg")) + sorted(fixtures.values())
    if args.only:
        inputs = [path for path in inputs if path.name == args.only]
        if not inputs:
            raise SystemExit(f"no input named {args.only}")

    header = (
        f"{'file':<18} {'raster':<12} {'sampling':<18} "
        f"{'bytes':>9} {'std':>9} {'opt':>9} {'coef≠':>8} {'pix':>5} "
        f"{'read':>6} {'write':>6}  note"
    )
    print()
    print(header)
    print("-" * len(header))
    failures = 0
    read_total = write_total = 0.0
    for path in inputs:
        try:
            result = check(path, args.optimize)
        except LibjpegError as exc:
            print(f"{path.name:<18} refused: {exc}")
            failures += 1
            continue
        print(result.row())
        read_total += result.read_seconds
        write_total += result.write_seconds
        if result.coefficient_mismatches or not result.pixels_match:
            failures += 1

    peak = peak_rss_mib()
    print(
        f"\n{len(inputs)} codestreams, reads {read_total:.2f} s, writes {write_total:.2f} s, "
        f"peak RSS {peak:.0f} MiB, failures {failures}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
