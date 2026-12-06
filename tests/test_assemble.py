"""Milestone B: two tiles, one canvas, one pass.

The reference is always the source codestream the tiles came from: a `jpegtran
-crop` is a verbatim block copy, so assembling the crops back must give back the
source coefficients exactly.
"""

from __future__ import annotations

import mmap
import os
import subprocess
import sys
from pathlib import Path

import jpegbuild
import numpy
import pytest
from conftest import have_tools

import multidrop
from multidrop import PlacementError, Tile, inputs
from multidrop.jpeg import headers, libjpeg
from multidrop.jpeg import metadata as meta

needs_tools = pytest.mark.skipif(
    not have_tools("jpegtran", "djpeg", "cjpeg"), reason="libjpeg CLI tools are missing"
)


def crop(path, width: int, height: int, x: int, y: int, *, keep_metadata: bool = False) -> bytes:
    """An aligned crop: the block copy the assembler must undo.

    ``keep_metadata`` switches ``jpegtran`` from ``-copy none`` to ``-copy all``, which
    keeps the source's Exif, XMP, ICC and comment segments on that window.  That is what
    the first tile of a real multi-crop carries, and the assembler takes its metadata
    from the first tile.
    """
    done = subprocess.run(
        [
            "jpegtran",
            "-crop",
            f"{width}x{height}+{x}+{y}",
            "-copy",
            "all" if keep_metadata else "none",
            str(path),
        ],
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


def carried(data: bytes) -> list[tuple[str, bytes]]:
    """The APP and COM segments of a codestream, as `(kind, payload)` pairs."""
    return [(segment.kind, segment.payload) for segment in meta.read(data)]


def carried_no_jfif(data: bytes) -> list[tuple[str, bytes]]:
    """The same, without the JFIF APP0 the coefficient encoder writes for itself."""
    return [(kind, payload) for kind, payload in carried(data) if kind != "jfif"]


@needs_tools
def test_two_halves_rebuild_the_source_exactly(corpus):
    path = corpus[0]
    source = path.read_bytes()
    # The first window keeps the source's metadata: that is what a real multi-crop
    # gives the assembler, and the output must come back with those tags on it.
    halves = [
        crop(path, 2880, 2880, 0, 0, keep_metadata=True),
        crop(path, 2880, 2880, 2880, 0),
    ]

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

    # The Exif and XMP blocks of the first half are on the output once each, ahead of
    # everything the encoder writes itself; the second half contributes nothing.
    want = [(kind, payload) for kind, payload in carried(halves[0]) if kind in ("exif", "xmp")]
    assert carried_no_jfif(out) == want
    order = [marker for marker, _offset, _payload in headers.iter_markers(out)]
    app_at = [index for index, marker in enumerate(order) if marker in headers.JPEG_APPn]
    assert app_at[: len(want)] == list(range(len(want))), "the carried segments come first"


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


# -------------------------------------------------------------------- metadata


@needs_tools
def test_the_first_tile_gives_the_output_its_exif_and_xmp(corpus, caplog) -> None:
    """The tags of the first window survive, byte for byte and exactly once."""
    path = corpus[0]
    tiles = [
        Tile(0, 0, crop(path, 2880, 2880, 0, 0, keep_metadata=True), "left"),
        Tile(2880, 0, crop(path, 2880, 2880, 2880, 0), "right"),
    ]
    out, report = multidrop.assemble(tiles)

    want = [(kind, payload) for kind, payload in carried(tiles[0].data) if kind in ("exif", "xmp")]
    assert carried_no_jfif(out) == want
    assert report.metadata_policy == "exif-xmp"
    assert report.metadata_kinds == tuple(kind for kind, _ in want)
    assert report.metadata_bytes == sum(len(payload) + 4 for _, payload in want)
    # This file's Exif block declares exactly the canvas the tiles build, so the
    # cross-check has nothing to say.
    assert not [record for record in caplog.records if "different raster" in record.getMessage()]


@needs_tools
def test_the_all_policy_reproduces_every_segment_of_the_first_tile(corpus) -> None:
    path = corpus[0]
    first = crop(path, 2880, 2880, 0, 0, keep_metadata=True)
    tiles = [Tile(0, 0, first, "left"), Tile(2880, 0, crop(path, 2880, 2880, 2880, 0), "right")]

    out, report = multidrop.assemble(tiles, metadata="all")

    assert carried_no_jfif(out) == carried_no_jfif(first)
    assert len([kind for kind, _ in carried(out) if kind == "jfif"]) == 1, (
        "only the encoder's own JFIF APP0, not the tile's as well"
    )
    assert report.metadata_bytes == sum(
        segment.size for segment in meta.select(meta.read(first), "all")
    )


@needs_tools
def test_carrying_metadata_changes_no_byte_of_the_scan(fixtures) -> None:
    """Metadata is inserted around the encode, never folded into it."""
    data = fixtures["444.jpg"].read_bytes()
    tags = (
        meta.Segment("exif", 0xE1, jpegbuild.exif_app1(5760, 2880)[4:]),
        meta.Segment("xmp", 0xE1, jpegbuild.xmp_app1()[4:]),
    )

    with_tags, report = multidrop.assemble([Tile(0, 0, meta.insert(data, tags), "one")])
    bare, bare_report = multidrop.assemble([Tile(0, 0, data, "one")])

    assert with_tags == meta.insert(bare, tags)
    assert report.metadata_bytes == sum(tag.size for tag in tags)
    assert bare_report.metadata_bytes == 0
    assert pixel_digest(with_tags) == pixel_digest(bare)


@needs_tools
def test_the_metadata_of_a_later_tile_is_not_carried(fixtures) -> None:
    """The first tile owns the metadata: two copies would be a merge conflict."""
    path = fixtures["gray.jpg"]
    tags = (meta.Segment("xmp", 0xE1, jpegbuild.xmp_app1()[4:]),)
    tiles = [
        Tile(0, 0, crop(path, 2880, 2880, 0, 0), "left"),
        Tile(2880, 0, meta.insert(crop(path, 2880, 2880, 2880, 0), tags), "right"),
    ]

    out, report = multidrop.assemble(tiles)

    assert carried_no_jfif(out) == []
    assert report.metadata_bytes == 0 and report.metadata_kinds == ()


@needs_tools
def test_the_none_policy_carries_nothing_of_the_tile_s(corpus) -> None:
    path = corpus[0]
    tiles = [
        Tile(0, 0, crop(path, 2880, 2880, 0, 0, keep_metadata=True), "left"),
        Tile(2880, 0, crop(path, 2880, 2880, 2880, 0), "right"),
    ]
    out, report = multidrop.assemble(tiles, metadata="none")

    # Only what the encoder writes for itself is left: one JFIF APP0.
    assert [kind for kind, _ in carried(out)] == ["jfif"]
    assert report.metadata_bytes == 0


def test_an_unknown_metadata_policy_is_refused_before_anything_is_read() -> None:
    with pytest.raises(PlacementError, match="exif-xmp all none"):
        multidrop.assemble([Tile(0, 0, b"not a jpeg", "junk")], metadata="everything")


@needs_tools
def test_a_canvas_that_is_not_the_exif_raster_warns(corpus, caplog) -> None:
    """A resized multi-crop keeps the tags and says out loud what they describe."""
    path = corpus[0]
    tiles = [
        Tile(0, 0, crop(path, 2880, 2880, 0, 0, keep_metadata=True), "left"),
        Tile(2880, 0, crop(path, 2880, 2880, 2880, 0), "right"),
    ]
    out, _ = multidrop.assemble(tiles, canvas=(5760, 2896))

    messages = [record.getMessage() for record in caplog.records]
    assert any("declares 5760x2880 in its Exif block" in line for line in messages)
    assert carried(out)[0][0] in ("exif", "xmp"), "the warning does not drop the tags"


# ---------------------------------------------------------------- the input window (ADR 007)


class _MappingCounter:
    """Stand-in for the `mmap` module inside `multidrop.inputs`.

    It counts how many mappings exist at once, which is the property the input
    window is about: the copy opens a tile, reads it, releases it, and only then
    touches the next one.
    """

    ACCESS_READ = mmap.ACCESS_READ

    def __init__(self) -> None:
        self.live = 0
        self.peak = 0
        self.opened = 0
        self.released = 0

    def mmap(self, fd: int, length: int, **kwargs) -> mmap.mmap:
        outer = self

        class Tracked(mmap.mmap):
            def close(self) -> None:
                outer.live -= 1
                outer.released += 1
                super().close()

        view = Tracked(fd, length, **kwargs)
        outer.opened += 1
        outer.live += 1
        outer.peak = max(outer.peak, outer.live)
        return view


def _tile_files(tmp_path: Path, halves: list[bytes]) -> list[Path]:
    """The same codestreams as files, which is how a real multi-crop arrives."""
    files = []
    for index, data in enumerate(halves):
        path = tmp_path / f"{index}_0.jpg"
        path.write_bytes(data)
        files.append(path)
    return files


@needs_tools
def test_a_tile_given_as_a_path_gives_the_identical_codestream(fixtures, tmp_path) -> None:
    """The contract is one codestream, whatever form the tile arrives in."""
    source = fixtures["444.jpg"]
    halves = [
        crop(source, 2880, 2880, 0, 0),
        crop(source, 2880, 2880, 2880, 0),
    ]
    files = _tile_files(tmp_path, halves)

    from_bytes, _ = multidrop.assemble(
        [Tile(0, 0, halves[0], "left"), Tile(2880, 0, halves[1], "right")]
    )
    from_paths, report = multidrop.assemble(
        [Tile(0, 0, files[0], "left"), Tile(2880, 0, files[1], "right")]
    )

    assert from_paths == from_bytes
    assert pixel_digest(from_paths) == pixel_digest(source.read_bytes())
    assert report.source_bytes == sum(len(data) for data in halves)
    assert report.input_tile_bytes == max(len(data) for data in halves)


@needs_tools
def test_no_two_tiles_are_ever_mapped_at_once(fixtures, tmp_path, monkeypatch) -> None:
    """Six reads, one at a time: that is the whole memory claim of ADR 007."""
    source = fixtures["444.jpg"]
    files = _tile_files(
        tmp_path,
        [
            crop(source, 2880, 2880, 0, 0),
            crop(source, 2880, 2880, 2880, 0),
        ],
    )
    counter = _MappingCounter()
    monkeypatch.setattr(inputs, "mmap", counter)

    multidrop.assemble([Tile(0, 0, files[0], "left"), Tile(2880, 0, files[1], "right")])

    # headers of each tile (2), then one read of the first tile serving both its APP
    # segments and the canvas opener, one read per paste (2), one for the write template.
    assert counter.opened == 6
    assert counter.peak == 1
    assert counter.released == counter.opened, "a mapping was left open"


def test_a_tile_file_that_is_not_there_is_refused_by_name(tmp_path) -> None:
    """Nothing is allocated before the tiles are known to be readable."""
    missing = tmp_path / "absent.jpg"
    with pytest.raises(PlacementError, match="absent.jpg: cannot read the tile"):
        multidrop.assemble([Tile(0, 0, missing, "absent.jpg")])
    with pytest.raises(PlacementError, match=r"tile at \(0, 0\): cannot read the tile"):
        multidrop.assemble([Tile(0, 0, missing, "")])


GRID_PROBE = '''
"""Assemble one 32-tile grid in a clean process and print its peak RSS.

``mode`` is ``bytes`` (every tile read into memory before the copy) or ``path``
(each tile mapped for one read), which is the whole difference ADR 007 is about.
VmHWM is a process high-water mark, so the two modes need separate processes.
"""
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from multidrop import Tile, assemble

manifest, mode = Path(sys.argv[2]), sys.argv[3]
backing, window = sys.argv[4], int(sys.argv[5])

tiles = []
for line in manifest.read_text().splitlines():
    x, y, raw = [part.strip() for part in line.split(",")]
    path = Path(raw)
    if not path.is_absolute():
        path = manifest.parent / path
    data = path if mode == "path" else path.read_bytes()
    tiles.append(Tile(int(x), int(y), data, path.name))

assemble(tiles, backing=backing, memory_window=(window << 20) if window else None)
status = open("/proc/self/status").read()
print(int(status.split("VmHWM:")[1].split()[0]) // 1024)
'''


def _grid_windows(width: int, height: int, columns: int, rows: int, mcu: int):
    """Tile windows of a regular grid, the way ``jpegtran -crop`` can cut them.

    The tile size is the grid share rounded up to a whole iMCU, so every offset
    is on the iMCU grid; the last column and row are clipped to the image, which
    is what the source's own partial iMCU row and column look like.
    """
    share_w = -(-width // columns)
    share_h = -(-height // rows)
    tile_w = -(-share_w // mcu) * mcu
    tile_h = -(-share_h // mcu) * mcu
    for y in range(0, height, tile_h):
        for x in range(0, width, tile_w):
            yield x, y, min(tile_w, width - x), min(tile_h, height - y)


@pytest.fixture(scope="session")
def v6m_grid(corpus, tmp_path_factory):
    """v6m.jpg cut into 32 tiles on disk: the input term at a realistic weight."""
    path = next((p for p in corpus if p.name == "v6m.jpg"), None)
    if path is None:
        pytest.skip("v6m.jpg is not in the corpus")
    directory = tmp_path_factory.mktemp("v6m-grid")
    lines = []
    for index, (x, y, width, height) in enumerate(_grid_windows(13000, 6500, 8, 4, 8)):
        tile = directory / f"{index:02d}.jpg"
        tile.write_bytes(crop(path, width, height, x, y))
        lines.append(f"{x},{y},{tile}")
    manifest = directory / "tiles.csv"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


@needs_tools
def test_a_path_backed_grid_keeps_its_input_out_of_the_peak(v6m_grid):
    """32 tiles on disk add one tile to the peak, not 32 tiles of memory.

    v6m.jpg on an 8x4 grid: 16.2 MiB of tiles, a canvas of 483 MiB of
    coefficients, and a file-backed run with an 8 MiB window that measured
    127 MiB with every tile resident.  The input is then a tenth of the peak,
    which is exactly what mapping one tile at a time removes.
    """
    root = Path(__file__).resolve().parents[1]
    peaks = {}
    for mode in ("bytes", "path"):
        probe = subprocess.run(
            [sys.executable, "-c", GRID_PROBE, str(root), str(v6m_grid), mode, "file", "8"],
            capture_output=True,
            text=True,
            check=True,
        )
        peaks[mode] = int(probe.stdout.strip())

    assert peaks["path"] < peaks["bytes"], peaks
    # The tiles weigh 16.2 MiB; a third of that is the smallest claim worth a guard.
    assert peaks["bytes"] - peaks["path"] >= 5, peaks


# ------------------------------------------------------ streamed destination (ADR 008)


@needs_tools
def test_the_streamed_write_gives_the_same_codestream(corpus, tmp_path) -> None:
    """A descriptor destination is another pipe, not another encoder.

    `assemble_to` hands the compressor a descriptor and one 16 KiB buffer, so the
    scan reaches the file through `empty_output_buffer` and `term_destination`
    instead of a memory buffer the caller copies out.  What arrives must still be
    the bytes the memory path returns: gopromax1.jpg's Exif and XMP are injected
    after `SOI` by the C side on this path, where `meta.insert` does it in Python
    on that one.
    """
    tiles = [Tile(0, 0, corpus[0].read_bytes(), "source")]
    in_memory, memory_report = multidrop.assemble(tiles)

    target = tmp_path / "streamed.jpg"
    streamed_report = multidrop.assemble_to(target, tiles)
    on_disk = target.read_bytes()

    assert on_disk == in_memory
    assert streamed_report.output_bytes == memory_report.output_bytes == len(in_memory)
    carried_on_disk = carried_no_jfif(on_disk)
    assert carried_on_disk == carried_no_jfif(in_memory)
    assert carried_on_disk, "the corpus file is expected to carry Exif and XMP"


@needs_tools
def test_a_stream_under_the_write_buffer_is_still_closed_out(fixtures, tmp_path) -> None:
    """A codestream smaller than the output buffer never fills it.

    The destination manager flushes when the buffer fills and hands over the rest
    when the encoder is done.  A 64x64 crop is under a kilobyte, so everything
    goes out in that last flush: the point to pin is that the `EOI` belongs to
    `jpeg_finish_compress`, so the destination manager must not add one of its own.
    """
    small = meta.insert(
        crop(fixtures["gray.jpg"], 64, 64, 0, 0),
        (meta.Segment(meta.KIND_EXIF, 0xE1, jpegbuild.exif_app1(64, 64)[4:]),),
    )
    assert len(small) < 16 << 10, len(small)

    in_memory, memory_report = multidrop.assemble([Tile(0, 0, small, "small")])
    assert len(in_memory) < 16 << 10, len(in_memory)

    target = tmp_path / "small.jpg"
    streamed_report = multidrop.assemble_to(target, [Tile(0, 0, small, "small")])
    on_disk = target.read_bytes()

    assert on_disk == in_memory
    assert on_disk[-2:] == b"\xff\xd9"
    assert headers.parse(on_disk).scans == 1
    assert streamed_report.metadata_bytes == memory_report.metadata_bytes > 0


STREAM_PROBE = '''
"""Write the v6m.jpg halves to memory or to a descriptor, then report the peak.

The peak is measured in a child because VmHWM is a process high-water mark, and
the mode is an argument so the two runs are the same encode through the only
difference that matters: where the codestream goes.
"""
import subprocess
import sys

sys.path.insert(0, sys.argv[1])
from multidrop import Tile, assemble, assemble_to

source, backing, window, mode, output = (
    sys.argv[2],
    sys.argv[3],
    int(sys.argv[4]),
    sys.argv[5],
    sys.argv[6],
)


def crop(width, height, x, y):
    done = subprocess.run(
        ["jpegtran", "-crop", f"{width}x{height}+{x}+{y}", "-copy", "none", source],
        capture_output=True,
        check=True,
    )
    return done.stdout


tiles = [
    Tile(0, 0, crop(6504, 6500, 0, 0), "left"),
    Tile(6504, 0, crop(6496, 6500, 6504, 0), "right"),
]
window_bytes = (window << 20) if window else None
if mode == "memory":
    codestream, _ = assemble(
        tiles, canvas=(13000, 6500), backing=backing, memory_window=window_bytes
    )
    print(len(codestream), file=sys.stderr)
else:
    assemble_to(
        output, tiles, canvas=(13000, 6500), backing=backing, memory_window=window_bytes
    )
status = open("/proc/self/status").read()
print(int(status.split("VmHWM:")[1].split()[0]) // 1024)
'''


@needs_tools
def test_the_streamed_write_keeps_the_output_out_of_the_peak(corpus, tmp_path) -> None:
    """What the peak carries is the canvas, not the codestream.

    v6m.jpg halves on a file-backed canvas with an 8 MiB window: the memory
    destination keeps the whole scan in a buffer the library grows, and the old
    path copied that buffer once more, so the run peaked 31 MiB higher than the
    same encode written straight to a descriptor (132 MiB against 101 MiB on the
    32-tile grid).  The guard is a fraction of the output, 16.9 MiB here: the term
    must not come back.
    """
    path = next((p for p in corpus if p.name == "v6m.jpg"), None)
    if path is None:
        pytest.skip("v6m.jpg is not in the corpus")

    root = Path(__file__).resolve().parents[1]
    peaks = {}
    for mode in ("memory", "file"):
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                STREAM_PROBE,
                str(root),
                str(path),
                "file",
                "8",
                mode,
                str(tmp_path / "streamed.jpg"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        peaks[mode] = int(probe.stdout.strip())

    assert peaks["file"] < peaks["memory"], peaks
    assert peaks["memory"] - peaks["file"] >= 8, peaks


# ------------------------------------------------ the memory manager's pool teardown


PERTURB_PROBE = '''
"""Assemble one file-backed canvas and print a digest of the codestream.

Run as a child so the allocator's settings belong to this assembly alone:
MALLOC_PERTURB_ is a process-wide knob and the rest of the session has its own
idea of what the heap should look like.
"""
import hashlib
import sys

sys.path.insert(0, sys.argv[1])
from multidrop import Tile, assemble

data = open(sys.argv[2], "rb").read()
out, _ = assemble([Tile(0, 0, data, "source")], backing="file", memory_window=8 << 20)
print(hashlib.md5(out).hexdigest(), len(out))
'''


@needs_tools
def test_freeing_a_pool_does_not_walk_its_freed_chunks(corpus) -> None:
    """A pool's virtual arrays are released before its chunks are freed.

    Their control blocks are bump-allocated out of those very chunks, so freeing
    the chunks first and walking the list afterwards reads ``v->next``,
    ``v->pool_id``, ``v->map`` and ``v->fd`` out of memory that ``free()`` may
    already have recycled, and ``md_virt_release`` writes two of them.  On glibc
    a freed chunk usually keeps its payload, which is why the wrong order passed
    every test for as long as it ran; ``MALLOC_PERTURB_`` fills every freed
    block, so it cannot pass by luck and the run dies on the spot.
    """
    path = next((p for p in corpus if p.name == "v6m.jpg"), None)
    if path is None:
        pytest.skip("v6m.jpg is not in the corpus")

    root = Path(__file__).resolve().parents[1]
    runs = {}
    for label, perturb in (("plain", None), ("perturbed", "165")):
        env = dict(os.environ)
        if perturb is not None:
            env["MALLOC_PERTURB_"] = perturb
        probe = subprocess.run(
            [sys.executable, "-c", PERTURB_PROBE, str(root), str(path)],
            capture_output=True,
            text=True,
            env=env,
        )
        assert probe.returncode == 0, (label, probe.returncode, probe.stderr[-2000:])
        runs[label] = probe.stdout.split()

    assert runs["perturbed"] == runs["plain"], runs
    assert int(runs["perturbed"][1]) > 0, runs
