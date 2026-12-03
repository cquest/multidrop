"""Milestone B: two tiles, one canvas, one pass.

The reference is always the source codestream the tiles came from: a `jpegtran
-crop` is a verbatim block copy, so assembling the crops back must give back the
source coefficients exactly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import jpegbuild
import numpy
import pytest
from conftest import have_tools

import multidrop
from multidrop import PlacementError, Tile
from multidrop.jpeg import headers, libjpeg

needs_tools = pytest.mark.skipif(
    not have_tools("jpegtran", "djpeg", "cjpeg"), reason="libjpeg CLI tools are missing"
)


def crop(path, width: int, height: int, x: int, y: int) -> bytes:
    """An aligned, metadata-free crop: the block copy the assembler must undo."""
    done = subprocess.run(
        ["jpegtran", "-crop", f"{width}x{height}+{x}+{y}", "-copy", "none", str(path)],
        capture_output=True,
        check=True,
    )
    return done.stdout


def planes(source) -> tuple[numpy.ndarray, ...]:
    return tuple(source.all_coefficients(index) for index in range(source.num_components))


def pixel_digest(data: bytes) -> bytes:
    """md5 of the raw decoded pixels, the corpus-wide equality oracle."""
    done = subprocess.run(
        ["djpeg", "-bmp", "-nosmooth"], input=data, capture_output=True, check=True
    )
    return subprocess.run(["md5sum"], input=done.stdout, capture_output=True, check=True).stdout


@needs_tools
def test_two_halves_rebuild_the_source_exactly(corpus):
    path = corpus[0]
    source = path.read_bytes()
    halves = [crop(path, 2880, 2880, 0, 0), crop(path, 2880, 2880, 2880, 0)]

    out, report = multidrop.assemble(
        [Tile(0, 0, halves[0], "left"), Tile(2880, 0, halves[1], "right")]
    )

    assert report.canvas == (5760, 2880)
    assert report.mcu == (16, 8)
    assert report.overlaps == []
    # The payload may not inflate: the two crops already carry these coefficients, and the
    # assembled file keeps one set of tables instead of two.  The source file size is not
    # the yardstick here - metadata and restart markers are not part of the copy, and a
    # re-encoded scan is not byte-for-byte the source's entropy stream.
    assert len(out) <= len(halves[0]) + len(halves[1])

    with (
        libjpeg.CoefficientSource(source, "source") as want,
        libjpeg.CoefficientSource(out, "assembled") as got,
    ):
        for index, (mine, theirs) in enumerate(zip(planes(got), planes(want), strict=True)):
            assert mine.shape == theirs.shape, index
            assert numpy.array_equal(mine, theirs), (index, int((mine != theirs).sum()))
    assert pixel_digest(out) == pixel_digest(source)


@needs_tools
def test_the_uncovered_half_of_the_canvas_stays_zero(corpus):
    path = corpus[0]
    left = crop(path, 2880, 2880, 0, 0)

    out, _ = multidrop.assemble([Tile(0, 0, left, "left")], canvas=(5760, 2880))

    with (
        libjpeg.CoefficientSource(path.read_bytes(), "source") as want,
        libjpeg.CoefficientSource(out, "assembled") as got,
    ):
        for index in range(want.num_components):
            mine = got.all_coefficients(index)
            theirs = want.all_coefficients(index)
            half = theirs.shape[1] // 2
            assert numpy.array_equal(mine[:, :half], theirs[:, :half]), index
            assert not mine[:, half:].any(), (index, "the canvas background must be zeroed")


@needs_tools
def test_an_off_grid_tile_is_refused_and_names_the_two_candidates(corpus):
    path = corpus[0]
    right = crop(path, 2880, 2880, 2880, 0)

    with pytest.raises(PlacementError) as caught:
        multidrop.assemble([Tile(2881, 0, right, "right")], canvas=(5760, 2880))

    message = str(caught.value)
    assert "not on the iMCU grid 16x8" in message
    assert "(2880, 0)" in message and "(2896, 0)" in message
    assert "block on block" in message
    assert "requantize" not in message


def test_a_lossless_or_differential_frame_is_refused():
    """Those processes have no DCT blocks to copy, so nothing can be stitched."""
    lossless = jpegbuild.codestream(
        jpegbuild.frame(0xC3, width=16, height=16),
        jpegbuild.quant_table([1] * 64),
        jpegbuild.huff_table(),
        jpegbuild.scan_start(),
    )
    with pytest.raises(PlacementError) as caught:
        multidrop.assemble([Tile(0, 0, lossless, "lossless")])
    assert "lossless" in str(caught.value).lower()

    differential = jpegbuild.codestream(
        jpegbuild.frame(0xC6, width=16, height=16),
        jpegbuild.quant_table([1] * 64),
        jpegbuild.huff_table(),
        jpegbuild.scan_start(),
    )
    with pytest.raises(PlacementError) as caught:
        multidrop.assemble([Tile(0, 0, differential, "differential")])
    assert "differential" in str(caught.value).lower()


def test_a_twelve_bit_frame_is_refused_by_name():
    """The copy path is 8-bit: the shim would misread every coefficient plane."""
    twelve_bit = jpegbuild.codestream(
        jpegbuild.frame(0xC0, width=16, height=16, precision=12),
        jpegbuild.quant_table([1] * 64, precision=16),
        jpegbuild.huff_table(),
        jpegbuild.scan_start(),
    )
    with pytest.raises(PlacementError) as caught:
        multidrop.assemble([Tile(0, 0, twelve_bit, "twelve-bit")])
    assert "12-bit" in str(caught.value)


def test_the_backing_options_are_validated_before_anything_is_read():
    """An unknown backing is a typo: it must be named, not passed to libjpeg."""
    with pytest.raises(PlacementError, match="backing must be one of"):
        multidrop.assemble([Tile(0, 0, b"not a jpeg", "empty")], backing="disk")
    with pytest.raises(PlacementError, match="memory_window must be positive"):
        multidrop.assemble([Tile(0, 0, b"not a jpeg", "empty")], backing="file", memory_window=0)


@needs_tools
def test_a_tile_with_other_quant_tables_is_refused(corpus, tmp_path):
    path = corpus[0]
    left = crop(path, 2880, 2880, 0, 0)
    pixels = tmp_path / "left.bmp"
    subprocess.run(["djpeg", "-bmp", "-outfile", str(pixels)], input=left, check=True)
    other = subprocess.run(
        ["cjpeg", "-quality", "60", "-sample", "2x1,1x1,1x1", str(pixels)],
        capture_output=True,
        check=True,
    ).stdout

    with pytest.raises(PlacementError, match="quantization tables differ"):
        multidrop.assemble([Tile(0, 0, left), Tile(2880, 0, other)])


@needs_tools
def test_a_later_tile_wins_where_two_tiles_overlap(corpus):
    """Painter order, checked where the two tiles disagree.

    The second tile starts 16 px before the first one ends, and its pixels come
    from elsewhere in the source, so the two disagree over two luma block
    columns: the winner must be the later tile, and the seam must be clean.
    """
    path = corpus[0]
    left = crop(path, 2880, 2880, 0, 0)
    right = crop(path, 2880, 2880, 2880, 0)

    out, report = multidrop.assemble([Tile(0, 0, left, "left"), Tile(2864, 0, right, "right")])

    assert len(report.overlaps) == 1
    _, _, overlap = report.overlaps[0]
    assert (overlap.x, overlap.w) == (2864, 16)
    assert report.canvas == (5744, 2880)

    with (
        libjpeg.CoefficientSource(path.read_bytes(), "source") as want,
        libjpeg.CoefficientSource(out, "assembled") as got,
        libjpeg.CoefficientSource(right, "right") as tile,
    ):
        for component in range(want.num_components):
            source = want.all_coefficients(component)
            mine = got.all_coefficients(component)
            moved = tile.all_coefficients(component)
            # Where the second tile takes over, in this component's blocks.
            first = mine.shape[1] - moved.shape[1]
            expected = numpy.concatenate((source[:, :first], moved), axis=1)
            assert mine.shape == expected.shape, component
            assert numpy.array_equal(mine, expected), (
                component,
                int((mine != expected).sum()),
            )
            # The winner differs from the source there, so the check above has teeth.
            assert not numpy.array_equal(source[:, first : first + 2], moved[:, :2]), component


HALVES_PROBE = '''
"""Assemble the v6m.jpg halves in a clean process, then report its peak RSS.

The peak is measured in a child because VmHWM is a process high-water mark:
the rest of the test session has already pushed it up.
"""
import subprocess
import sys

sys.path.insert(0, sys.argv[1])
from multidrop import Tile, assemble

source, backing, window = sys.argv[2], sys.argv[3], int(sys.argv[4])


def crop(width, height, x, y):
    done = subprocess.run(
        ["jpegtran", "-crop", f"{width}x{height}+{x}+{y}", "-copy", "none", source],
        capture_output=True,
        check=True,
    )
    return done.stdout


halves = [crop(6504, 6500, 0, 0), crop(6496, 6500, 6504, 0)]
assemble([Tile(0, 0, halves[0], "left"), Tile(6504, 0, halves[1], "right")],
         canvas=(13000, 6500), backing=backing,
         memory_window=(window << 20) if window else None)
status = open("/proc/self/status").read()
print(int(status.split("VmHWM:")[1].split()[0]) // 1024)
'''


@needs_tools
def test_memory_is_the_canvas_plus_one_tile(corpus):
    """A cap cannot bound memory here; the order of operations does.

    The distribution build of libjpeg-turbo has no virtual-array backing store
    (jmemnobs, no temporary file), so ``max_memory_to_use`` can only be lowered
    until the planes still fit: below that, reading a codestream is an error,
    not a paging trade.

    What does bound memory is opening one tile at a time.  v6m.jpg needs 483
    MiB of canvas plus 242 MiB for the larger half, and a clean process peaks
    near 800 MiB; opening both halves before pasting measured 1007 MiB.  The
    bound below is a guard on that order, not on the machine.
    """
    path = next((p for p in corpus if p.name == "v6m.jpg"), None)
    if path is None:
        pytest.skip("v6m.jpg is not in the corpus")
    # 6504 + 6496 = 13000, both multiples of the 8x8 iMCU of this file.
    halves = [crop(path, 6504, 6500, 0, 0), crop(path, 6496, 6500, 6504, 0)]
    tiles = [Tile(0, 0, halves[0], "left"), Tile(6504, 0, halves[1], "right")]

    with pytest.raises(libjpeg.LibjpegError, match="Backing store not supported"):
        multidrop.assemble(tiles, canvas=(13000, 6500), max_mem=8 << 20)

    out, report = multidrop.assemble(tiles, canvas=(13000, 6500), max_mem=None)
    assert report.canvas == (13000, 6500)

    root = Path(__file__).resolve().parents[1]
    probe = subprocess.run(
        [sys.executable, "-c", HALVES_PROBE, str(root), str(path), "library", "0"],
        capture_output=True,
        text=True,
        check=True,
    )
    peak = int(probe.stdout.strip())
    assert peak < 900, f"v6m.jpg halves peaked at {peak} MiB, expected under 900"

    with (
        libjpeg.CoefficientSource(path.read_bytes(), "source") as want,
        libjpeg.CoefficientSource(out, "assembled") as got,
    ):
        for component in range(want.num_components):
            mine = got.all_coefficients(component)
            assert numpy.array_equal(mine, want.all_coefficients(component))


@needs_tools
def test_a_file_backed_canvas_keeps_the_peak_below_the_planes(corpus):
    """Our own memory manager trades resident memory for a scratch file.

    With ``backing="file"`` the coefficient arrays live in a file-backed mapping
    that is released behind the sweep frontier with ``madvise(MADV_DONTNEED)``,
    so the resident set follows ``memory_window`` instead of the plane size.
    Measured on this file: 483 MiB of canvas coefficients, a clean process peaks
    near 808 MiB through the library manager and near 144 MiB through ours with
    an 8 MiB window.  The codestream that comes out is byte for byte the same.
    """
    path = next((p for p in corpus if p.name == "v6m.jpg"), None)
    if path is None:
        pytest.skip("v6m.jpg is not in the corpus")
    halves = [crop(path, 6504, 6500, 0, 0), crop(path, 6496, 6500, 6504, 0)]
    tiles = [Tile(0, 0, halves[0], "left"), Tile(6504, 0, halves[1], "right")]

    library, library_report = multidrop.assemble(tiles, canvas=(13000, 6500))
    assert library_report.mapped_bytes == 0
    assert library_report.released_bytes == 0

    file_out, file_report = multidrop.assemble(
        tiles, canvas=(13000, 6500), backing="file", memory_window=8 << 20
    )
    assert file_out == library
    # The counters come from the canvas object, read before the encode pass, so
    # they describe the paste sweep: everything was mapped, most of it released.
    assert file_report.mapped_bytes > 400 << 20, "the canvas planes must be mapped"
    assert file_report.released_bytes > 300 << 20, (
        "the trim must release rows behind the frontier it has swept"
    )

    root = Path(__file__).resolve().parents[1]
    probe = subprocess.run(
        [sys.executable, "-c", HALVES_PROBE, str(root), str(path), "file", "8"],
        capture_output=True,
        text=True,
        check=True,
    )
    peak = int(probe.stdout.strip())
    assert peak < 300, (
        f"v6m.jpg halves peaked at {peak} MiB with an 8 MiB window; the file uses "
        f"483 MiB of canvas coefficients"
    )

    with (
        libjpeg.CoefficientSource(path.read_bytes(), "source") as want,
        libjpeg.CoefficientSource(file_out, "assembled") as got,
    ):
        for component in range(want.num_components):
            assert numpy.array_equal(
                got.all_coefficients(component), want.all_coefficients(component)
            )


@needs_tools
def test_the_assembled_codestream_is_a_single_baseline_scan(corpus):
    path = corpus[0]
    halves = [crop(path, 2880, 2880, 0, 0), crop(path, 2880, 2880, 2880, 0)]
    out, _ = multidrop.assemble([Tile(0, 0, halves[0]), Tile(2880, 0, halves[1])])

    image = headers.parse(out)
    assert (image.width, image.height) == (5760, 2880)
    assert image.process_name == "baseline sequential"
    assert image.scans == 1
    assert image.sampling_label() == "1:h2v1,2:h1v1,3:h1v1"
