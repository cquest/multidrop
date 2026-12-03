"""Marker-level parser tests.

No libjpeg, no corpus: every input is synthesized by ``jpegbuild`` so these
tests run anywhere, including on a machine without the compiled shim or the
test images.
"""

from __future__ import annotations

import json

import pytest
from jpegbuild import (
    codestream,
    frame,
    huff_table,
    marker_bytes,
    quant_table,
    restart_entropy,
    scan_start,
    segment,
)

from multidrop.jpeg import headers
from multidrop.jpeg.headers import (
    DIFFERENTIAL_PROCESSES,
    EOI,
    LOSSLESS_PROCESSES,
    PROGRESSIVE_PROCESSES,
    SOF_MARKERS,
    SOI,
    ZIGZAG,
    JpegStructureError,
)

DHT = 0xC4
DQT = 0xDB
DRI = 0xDD


def simple_stream(**kwargs) -> bytes:
    return codestream(
        quant_table(range(1, 65)),
        frame(**kwargs),
        huff_table(),
        scan_start(),
    )


def test_zigzag_is_the_transmission_order():
    assert sorted(ZIGZAG) == list(range(64))
    assert ZIGZAG[:8] == (0, 1, 8, 16, 9, 2, 3, 10)
    assert ZIGZAG[-1] == 63


def test_a_plain_frame_is_parsed():
    stream = simple_stream(width=32, height=16)
    image = headers.parse(stream)
    assert (image.width, image.height) == (32, 16)
    assert image.precision == 8
    assert image.process_name == "baseline sequential"
    assert image.scans == 1
    assert image.sampling_label() == "1:h2v2,2:h1v1,3:h1v1"


def test_mcu_and_block_grid_use_the_max_sampling_factors():
    image = headers.parse(simple_stream(width=17, height=15))
    assert image.mcu_size == (16, 16)
    # 2 MCU columns, 1 MCU row; component 0 is 2x2, chroma is 1x1.
    assert image.blocks(0) == (4, 2)
    assert image.blocks(1) == (2, 1)

    full = headers.parse(
        codestream(
            quant_table(range(1, 65)),
            frame(width=17, height=15, specs=((1, 1, 1, 0),)),
            scan_start((1,)),
        )
    )
    assert full.mcu_size == (8, 8)
    assert full.blocks(0) == (3, 2)  # 17 x 15 pixels -> 3 x 2 blocks


@pytest.mark.parametrize("marker", sorted(SOF_MARKERS))
def test_process_codes_are_decoded_from_the_sof_nibble(marker: int):
    code = marker & 0x0F
    image = headers.parse(codestream(quant_table(range(1, 65)), frame(marker=marker), scan_start()))
    assert image.process_code == code
    assert image.progressive is (code in PROGRESSIVE_PROCESSES)
    assert image.lossless is (code in LOSSLESS_PROCESSES)
    assert image.differential is (code in DIFFERENTIAL_PROCESSES)
    assert image.arithmetic is ((code & 0x08) != 0)
    assert image.process_name


def test_0xc9_is_arithmetic_sequential_not_progressive():
    # The bug this guards: treating the arithmetic bit as "progressive".
    image = headers.parse(codestream(quant_table(range(1, 65)), frame(marker=0xC9), scan_start()))
    assert image.process_name == "extended sequential, arithmetic"
    assert image.arithmetic
    assert not image.progressive


def test_quant_tables_come_back_in_natural_order():
    payload = list(range(1, 65))  # transmission (zig-zag) order
    image = headers.parse(codestream(quant_table(payload), frame(), scan_start()))
    table = image.quant_tables[0]
    assert len(table) == 64
    assert table[ZIGZAG[0]] == payload[0]
    assert table[ZIGZAG[63]] == payload[63]
    for index, natural in enumerate(ZIGZAG):
        assert table[natural] == payload[index]


def test_16bit_quant_table_precision():
    payload = [257 + index for index in range(64)]
    image = headers.parse(
        codestream(quant_table(payload, precision=16), frame(precision=12), scan_start())
    )
    assert image.precision == 12
    assert image.quant_tables[0][ZIGZAG[1]] == 258


def test_app_segments_are_opaque():
    # The gopromax1.JPG trap: an Exif thumbnail carries its own SOF0 and DHT.
    decoy = frame(width=1440, height=720) + huff_table()
    stream = codestream(
        segment(0xE1, b"Exif\x00\x00" + decoy),
        quant_table(range(1, 65)),
        frame(width=16, height=16),
        scan_start(),
    )
    image = headers.parse(stream)
    assert (image.width, image.height) == (16, 16)
    assert image.scans == 1


def test_fill_bytes_before_a_segment_are_tolerated():
    stream = codestream(quant_table(range(1, 65)), b"\xff" + frame(), scan_start())
    assert headers.parse(stream).width == 16


def test_restart_interval_from_dri():
    stream = codestream(
        quant_table(range(1, 65)),
        frame(),
        segment(DRI, (1440).to_bytes(2, "big")),
        scan_start(),
    )
    image = headers.parse(stream)
    assert image.restart_interval == 1440
    assert image.restart_markers == 0


def test_restart_interval_embedded_in_the_sof():
    # cjpeg -restart puts the interval in the frame, not in a DRI.
    stream = codestream(quant_table(range(1, 65)), frame(restart_interval=99), scan_start())
    image = headers.parse(stream)
    assert image.restart_interval == 99


def test_restart_markers_are_counted_and_entropy_resumes_after_them():
    stream = codestream(
        quant_table(range(1, 65)),
        frame(),
        scan_start(),
        entropy=restart_entropy(3),
    )
    image = headers.parse(stream)
    assert image.restart_markers == 3
    assert image.scans == 1


def test_missing_soi_is_rejected():
    with pytest.raises(JpegStructureError):
        headers.parse(b"\x00\x01\x02\x03")


def test_sos_before_any_frame_is_rejected():
    with pytest.raises(JpegStructureError, match="before any frame"):
        headers.parse(marker_bytes(SOI) + scan_start() + b"\x00\x00" + marker_bytes(EOI))


def test_two_frames_are_rejected():
    stream = codestream(
        quant_table(range(1, 65)),
        frame(width=16, height=16),
        frame(width=32, height=32),
        scan_start(),
    )
    with pytest.raises(JpegStructureError, match="multiple frames"):
        headers.parse(stream)


def test_truncated_stream_is_rejected():
    stream = codestream(quant_table(range(1, 65)), frame())
    with pytest.raises(JpegStructureError):
        headers.parse(stream[: len(stream) - 6])


def test_sampling_factors_outside_the_supported_range_are_rejected():
    for bad in ((1, 0, 1, 0), (1, 5, 1, 0), (1, 1, 9, 0)):
        with pytest.raises(JpegStructureError, match="outside the 1..4 range"):
            headers.parse(
                codestream(quant_table(range(1, 65)), frame(specs=(bad,)), scan_start((1,)))
            )


def test_to_dict_is_json_friendly():
    image = headers.parse(simple_stream())
    payload = json.loads(json.dumps(image.to_dict()))
    assert payload["sof"] == "0xC0"
    assert payload["process"] == "baseline sequential"
    assert payload["restart_markers"] == 0
    assert payload["restart_interval"] == 0
