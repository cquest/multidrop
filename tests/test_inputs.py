"""The input layer: bytes, one mapping per read, and the sizes a tile claims.

Nothing here needs the libjpeg tools or the compiled shim - what is under test is
how a codestream is reached, not what libjpeg makes of it - so these run in every
CI configuration.
"""

from __future__ import annotations

import mmap

import jpegbuild
import pytest

from multidrop import inputs
from multidrop.jpeg import headers
from multidrop.jpeg import metadata as meta


def tiny_codestream() -> bytes:
    """A 16x16 single component frame: enough structure for the parser."""
    return jpegbuild.codestream(
        jpegbuild.segment(0xE0, b"JFIF\x00\x01\x02\x01\x00H\x00H\x00\x00"),
        jpegbuild.exif_app1(16, 16),
        jpegbuild.quant_table([1] * 64),
        jpegbuild.frame(0xC0, width=16, height=16, specs=[(1, 1, 1, 0)]),
        jpegbuild.huff_table(),
        jpegbuild.scan_start([1]),
    )


def tagged_tiny_codestream() -> bytes:
    """The same frame with the Exif and XMP blocks a camera puts before the tables."""
    return jpegbuild.codestream(
        jpegbuild.segment(0xE0, b"JFIF\x00\x01\x02\x01\x00H\x00H\x00\x00"),
        jpegbuild.exif_app1(16, 16),
        jpegbuild.xmp_app1(),
        jpegbuild.quant_table([1] * 64),
        jpegbuild.frame(0xC0, width=16, height=16, specs=[(1, 1, 1, 0)]),
        jpegbuild.huff_table(),
        jpegbuild.scan_start([1]),
    )


@pytest.fixture
def tile_file(tmp_path):
    path = tmp_path / "0_0.jpg"
    path.write_bytes(tiny_codestream())
    return path


# -- bytes -------------------------------------------------------------------


def test_bytes_are_handed_back_as_they_are():
    data = tiny_codestream()
    with inputs.open_input(data) as view:
        assert view is data
    # Nothing to release: the caller owns these bytes and keeps them.
    assert inputs.size_of(data) == len(data)


# -- a path, read through one mapping ----------------------------------------


def test_a_path_is_read_as_a_read_only_mapping(tile_file):
    with inputs.open_input(tile_file) as view:
        assert isinstance(view, mmap.mmap)
        assert view[:2] == b"\xff\xd8"
        assert bytes(view) == tiny_codestream()
        mapped = view
    assert mapped.closed


def test_the_mapping_is_closed_when_the_body_raises(tile_file):
    with pytest.raises(RuntimeError), inputs.open_input(tile_file) as view:
        raise RuntimeError("a reader that gave up")
    assert view.closed
    # The file descriptor went with it: the path is readable again, unchanged.
    assert tile_file.read_bytes() == tiny_codestream()


def test_a_mapped_file_parses_like_the_same_bytes(tile_file):
    data = tile_file.read_bytes()
    with inputs.open_input(tile_file) as view:
        mapped = headers.parse(view)
    from_bytes = headers.parse(data)
    assert (mapped.width, mapped.height) == (from_bytes.width, from_bytes.height)
    assert mapped.sampling_label() == from_bytes.sampling_label()


def test_a_mapped_file_yields_the_same_metadata_segments(tile_file):
    with inputs.open_input(tile_file) as view:
        segments = meta.read(view)
    assert [(s.kind, s.payload) for s in segments] == [
        (s.kind, s.payload) for s in meta.read(tile_file.read_bytes())
    ]
    # A payload read out of a mapping is a copy: it stays a bytes object.
    assert all(isinstance(s.payload, bytes) for s in segments)


def test_two_reads_of_one_file_are_two_mappings(tmp_path):
    path = tmp_path / "two.jpg"
    path.write_bytes(tagged_tiny_codestream())
    seen: list[mmap.mmap] = []
    for _ in range(2):
        with inputs.open_input(path) as view:
            seen.append(view)
            assert not view.closed
    assert all(view.closed for view in seen)


# -- what is refused ---------------------------------------------------------


def test_a_missing_file_is_refused_by_name(tmp_path):
    missing = tmp_path / "nope.jpg"
    with pytest.raises(inputs.InputError, match="nope.jpg"), inputs.open_input(missing):
        pass


def test_a_directory_is_refused_as_a_tile(tmp_path):
    # os.open succeeds on a directory; it is the mapping that refuses it.
    with pytest.raises(inputs.InputError, match="cannot map the tile"), inputs.open_input(tmp_path):
        pass


def test_the_caller_s_label_wins_in_the_message(tmp_path):
    gone = tmp_path / "gone.jpg"
    with (
        pytest.raises(inputs.InputError, match="tile at 0, 0"),
        inputs.open_input(gone, "tile at 0, 0"),
    ):
        pass


def test_an_empty_file_reads_as_nothing_rather_than_failing_to_map(tmp_path):
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    with inputs.open_input(empty) as view:
        assert view == b""
    with pytest.raises(headers.JpegStructureError, match="missing SOI"):
        headers.parse(empty.read_bytes())


def test_a_file_that_changed_size_is_refused(tile_file):
    with (
        pytest.raises(inputs.InputError, match="changed size during the run"),
        inputs.open_input(tile_file, expected_bytes=len(tiny_codestream()) - 1),
    ):
        pass


def test_a_matching_expected_size_is_accepted(tile_file):
    with inputs.open_input(tile_file, expected_bytes=tile_file.stat().st_size) as view:
        assert len(view) == tile_file.stat().st_size


# -- sizes without reading ---------------------------------------------------


def test_size_of_reports_both_shapes_without_reading(tile_file):
    assert inputs.size_of(tile_file) == tile_file.stat().st_size
    assert inputs.size_of(tile_file.read_bytes()) == tile_file.stat().st_size


def test_size_of_a_missing_file_raises_oserror(tmp_path):
    with pytest.raises(FileNotFoundError):
        inputs.size_of(tmp_path / "nope.jpg")
