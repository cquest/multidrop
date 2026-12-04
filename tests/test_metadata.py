"""The metadata module: what it finds, what a policy keeps, where the bytes land.

Nothing here needs libjpeg or the corpus: the segments are built by ``jpegbuild``
and the codestream that carries them is a synthetic one, so this runs in CI.
"""

from __future__ import annotations

import jpegbuild
import pytest
from jpegbuild import LONG, SHORT, SLONG

from multidrop.assemble import _crosscheck_exif_raster
from multidrop.jpeg import headers
from multidrop.jpeg import metadata as meta


def jfif() -> bytes:
    return jpegbuild.segment(0xE0, b"JFIF\x00\x01\x02\x01\x00H\x00H\x00\x00")


def every_kind_stream() -> bytes:
    """A codestream with one segment of each kind the module names."""
    return jpegbuild.codestream(
        jfif(),
        jpegbuild.exif_app1(16, 16),
        jpegbuild.xmp_app1(),
        jpegbuild.segment(0xE2, b"ICC_PROFILE\x00\x01\x01" + bytes(12)),
        jpegbuild.segment(0xEE, b"Adobe\x00" + bytes(9)),
        jpegbuild.segment(0xE6, b"GoPro metadata stub"),
        jpegbuild.segment(0xFE, b"made by hand"),
        jpegbuild.frame(width=16, height=16),
        jpegbuild.quant_table(range(1, 65)),
        jpegbuild.huff_table(),
        jpegbuild.scan_start(),
    )


def bare_stream(width: int = 16, height: int = 16) -> bytes:
    """The same codestream with no APP or COM segment at all."""
    return jpegbuild.codestream(
        jpegbuild.frame(width=width, height=height),
        jpegbuild.quant_table(range(1, 65)),
        jpegbuild.huff_table(),
        jpegbuild.scan_start(),
    )


def test_the_kind_comes_from_the_signature_not_from_the_marker() -> None:
    assert meta.kind_of(0xE0, b"JFIF\x00\x01") == "jfif"
    assert meta.kind_of(0xE0, b"\x00\x01") == "app0"
    assert meta.kind_of(0xE1, b"Exif\x00\x00MM") == "exif"
    assert meta.kind_of(0xE1, meta.XMP_SIGNATURE + b"<x/>") == "xmp"
    assert meta.kind_of(0xE1, meta.XMP_EXTENDED_SIGNATURE + b"\x00") == "xmp-extended"
    assert meta.kind_of(0xE1, b"something else") == "app1"
    assert meta.kind_of(0xE2, b"ICC_PROFILE\x00\x01\x01") == "icc"
    assert meta.kind_of(0xE2, b"MPF") == "app2"
    assert meta.kind_of(0xEE, b"Adobe\x00\xff\x8c") == "adobe"
    assert meta.kind_of(0xE6, b"whatever") == "app6"
    assert meta.kind_of(headers.COM, b"a comment") == "comment"


def test_read_lists_every_app_and_comment_segment_in_source_order() -> None:
    segments = meta.read(every_kind_stream())
    assert [(segment.kind, hex(segment.marker)) for segment in segments] == [
        ("jfif", "0xe0"),
        ("exif", "0xe1"),
        ("xmp", "0xe1"),
        ("icc", "0xe2"),
        ("adobe", "0xee"),
        ("app6", "0xe6"),
        ("comment", "0xfe"),
    ]
    assert all(segment.payload for segment in segments)


def test_read_keeps_the_payloads_byte_for_byte() -> None:
    data = every_kind_stream()
    for segment in meta.read(data):
        marker = bytes((0xFF, segment.marker))
        length = (len(segment.payload) + 2).to_bytes(2, "big")
        assert marker + length + segment.payload in data


def test_the_default_policy_keeps_exif_and_xmp_only() -> None:
    kinds = [segment.kind for segment in meta.select(meta.read(every_kind_stream()), "exif-xmp")]
    assert kinds == ["exif", "xmp"]


def test_the_all_policy_keeps_every_app_and_comment_segment() -> None:
    segments = meta.read(every_kind_stream())
    # The JFIF APP0 is the encoder's own boilerplate and is never copied: see CARRIED.
    assert [segment.kind for segment in meta.select(segments, "all")] == [
        segment.kind for segment in segments if segment.kind != meta.KIND_JFIF
    ]
    # A segment with an unnamed signature is still carried by "all".
    odd = jpegbuild.codestream(
        jpegbuild.segment(0xE0, b"\x00\x01"), jpegbuild.frame(), jpegbuild.scan_start()
    )
    assert [segment.kind for segment in meta.select(meta.read(odd), "all")] == ["app0"]


def test_the_none_policy_keeps_nothing() -> None:
    assert meta.select(meta.read(every_kind_stream()), "none") == ()


def test_a_policy_that_is_not_offered_is_refused_by_name() -> None:
    with pytest.raises(meta.MetadataError, match="exif-xmp all none"):
        meta.check_policy("everything")
    assert meta.check_policy("all") == "all"


def test_a_segment_size_counts_the_marker_and_the_length_bytes() -> None:
    segment = meta.Segment("comment", headers.COM, b"ab")
    assert segment.size == 6
    assert len(meta.encode([segment])) == segment.size
    assert meta.Segment("comment", headers.COM, b"ab") in meta.read(
        jpegbuild.codestream(jpegbuild.segment(0xFE, b"ab"), jpegbuild.scan_start())
    )


def test_inserted_segments_land_right_after_soi_in_source_order() -> None:
    carried = meta.select(meta.read(every_kind_stream()), "all")
    out = meta.insert(bare_stream(), carried)

    order = [marker for marker, _offset, _payload in headers.iter_markers(out)]
    assert order[: len(carried)] == [segment.marker for segment in carried]
    # The encoder's own segments come after them, and the scan stays last.
    # (This synthetic stream puts SOF before DQT; real libjpeg writes the reverse.)
    assert order[len(carried) : len(carried) + 2] == [0xC0, headers.DQT]
    assert order[-2:] == [headers.SOS, headers.EOI]
    assert meta.read(out) == carried
    written = meta.encode(carried)
    assert out[2 : 2 + len(written)] == written
    assert len(out) == len(bare_stream()) + sum(segment.size for segment in carried)


def test_inserting_nothing_changes_nothing() -> None:
    data = bare_stream()
    assert meta.insert(data, ()) is data


def test_the_exif_raster_is_read_from_the_exif_sub_ifd() -> None:
    payload = jpegbuild.exif_app1(5760, 2880)[4:]
    assert meta.declared_raster(payload) == (5760, 2880)
    assert meta.declared_raster(jpegbuild.exif_app1(5760, 2880, order="big")[4:]) == (5760, 2880)


def test_the_exif_raster_falls_back_to_the_first_ifd() -> None:
    for order in ("little", "big"):
        payload = jpegbuild.exif_app1(13888, 6944, where="ifd0", order=order)[4:]
        assert meta.declared_raster(payload) == (13888, 6944)


def test_a_signed_or_long_dimension_is_read_as_well() -> None:
    for kind in (SHORT, LONG, SLONG):
        payload = jpegbuild.exif_app1(640, 480, kind=kind)[4:]
        assert meta.declared_raster(payload) == (640, 480)
        payload = jpegbuild.exif_app1(640, 480, kind=kind, where="ifd0")[4:]
        assert meta.declared_raster(payload) == (640, 480)


def test_a_malformed_or_absent_exif_block_has_no_rather_than_a_wrong_raster() -> None:
    assert meta.declared_raster(b"") is None
    assert meta.declared_raster(b"not a tiff at all") is None
    assert meta.declared_raster(b"Exif\x00\x00II*\x00") is None
    # A header that points past the end of the block.
    assert meta.declared_raster(b"Exif\x00\x00II*\x00" + (9999).to_bytes(4, "little")) is None
    # Zero and negative dimensions are not a raster.
    assert meta.declared_raster(jpegbuild.exif_app1(0, 0)[4:]) is None
    # An APP1 that is not Exif at all.
    assert meta.declared_raster(jpegbuild.xmp_app1()[4:]) is None


def test_the_crosscheck_warns_only_when_the_two_rasters_differ(caplog) -> None:
    exif = meta.Segment("exif", 0xE1, jpegbuild.exif_app1(5760, 2880)[4:])
    other = meta.Segment("xmp", 0xE1, jpegbuild.xmp_app1()[4:])

    caplog.clear()
    _crosscheck_exif_raster((exif,), 5760, 2880, "first.jpg")
    assert not caplog.records

    caplog.clear()
    _crosscheck_exif_raster((other, exif), 5760, 2896, "first.jpg")
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "first.jpg declares 5760x2880 in its Exif block" in message
    assert "the canvas is 5760x2896" in message

    caplog.clear()
    _crosscheck_exif_raster((), 5760, 2880, "first.jpg")
    assert not caplog.records


def test_describe_names_every_kind_and_size() -> None:
    segments = meta.select(meta.read(every_kind_stream()), "exif-xmp")
    assert meta.describe(segments) == ", ".join(
        f"{segment.kind} {len(segment.payload)} B" for segment in segments
    )
    assert meta.describe(()) == "none"
