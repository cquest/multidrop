"""Minimal JPEG codestream builder for parser tests.

Everything the parser has to cope with is cheaper to synthesize than to
collect: rejection paths, restart markers, the odd sampling factors and the
16-bit precision tables are all a few bytes of segment payload away.
"""

from __future__ import annotations

from collections.abc import Sequence

from multidrop.jpeg.headers import EOI, SOI, SOS

Marker = int


def marker_bytes(marker: Marker) -> bytes:
    """A standalone marker: 0xFF plus the code, no length, no payload."""
    return b"\xff" + bytes([marker])


def segment(marker: Marker, payload: bytes, *, fill: int = 0) -> bytes:
    """One marker segment, optionally preceded by ``fill`` 0xFF pad bytes."""
    if payload and len(payload) + 2 > 0xFFFF:
        raise ValueError("segment payload too long")
    # The length field covers itself: it is the payload plus these two bytes.
    length = (len(payload) + 2).to_bytes(2, "big")
    return b"\xff" * fill + marker_bytes(marker) + length + payload


def frame(
    marker: Marker = 0xC0,
    *,
    width: int = 16,
    height: int = 16,
    precision: int = 8,
    specs: Sequence[tuple[int, int, int, int]] = ((1, 2, 2, 0), (2, 1, 1, 1), (3, 1, 1, 1)),
    restart_interval: int | None = None,
) -> bytes:
    """An SOFn segment. ``specs`` is ``(component_id, h, v, quant_tbl_no)``."""
    body = bytearray([precision])
    body += height.to_bytes(2, "big")
    body += width.to_bytes(2, "big")
    body.append(len(specs))
    for component_id, h, v, quant_no in specs:
        body += bytes([component_id, (h << 4) | v, quant_no])
    if restart_interval is not None:
        # cjpeg -restart puts the interval here instead of emitting a DRI.
        body += restart_interval.to_bytes(2, "big")
    return segment(marker, bytes(body))


def quant_table(
    values: Sequence[int], *, table_id: int = 0, precision: int = 8, length_byte: bool = True
) -> bytes:
    """A DQT segment holding one table in transmission (zig-zag) order.

    ``length_byte`` is the one-byte form used by the common case of a single
    table per segment; with several tables the byte is a ``PpTt`` pair per
    table, which this builder does not need.
    """
    if precision == 8:
        payload = bytes([table_id]) + bytes(values)
    else:
        payload = bytes([0x10 | table_id]) + b"".join(v.to_bytes(2, "big") for v in values)
    return segment(0xDB, payload)


def huff_table(*, class_id: tuple[int, int] = (0, 0)) -> bytes:
    """A DHT segment with a table that has no codes: enough for the walker."""
    table_class, table_id = class_id
    return segment(0xC4, bytes([(table_class << 4) | table_id]) + bytes(16))


def scan_start(component_ids: Sequence[int] = (1, 2, 3)) -> bytes:
    body = bytearray([len(component_ids)])
    for component_id in component_ids:
        body += bytes([component_id, 0x00])
    body += bytes([0, 63, 0])
    return segment(SOS, bytes(body))


def codestream(
    *segments: bytes,
    entropy: bytes = b"\x00\x00\x00",
    trailing: bytes = b"",
) -> bytes:
    """Wrap segments in SOI/EOI and add entropy-coded data between them."""
    """Entropy-coded bytes, with the 0xFF pairs that are legal inside them.

    Restart markers and stuffed bytes are the only 0xFF sequences that may
    appear in entropy data, so anything else is a builder mistake.
    """
    index = 0
    while index < len(entropy):
        byte = entropy[index]
        if byte != 0xFF:
            index += 1
            continue
        if index + 1 >= len(entropy):
            raise ValueError("entropy data ends with a dangling 0xFF")
        follow = entropy[index + 1]
        if follow == 0x00 or follow == 0x01 or 0xD0 <= follow <= 0xD7:
            index += 2
        else:
            raise ValueError(f"0x{follow:02X} may not follow a 0xFF inside entropy data")
    return marker_bytes(SOI) + b"".join(segments) + entropy + trailing + marker_bytes(EOI)


def restart_entropy(count: int, chunk: bytes = b"\x00\x00") -> bytes:
    """Entropy data interrupted by ``count`` standalone RSTn markers.

    A restart marker sits inside the scan: entropy data resumes right after
    it, which is the bug the walker used to trip over.
    """
    out = bytearray(chunk)
    for index in range(count):
        out += b"\xff" + bytes([0xD0 + (index % 8)])
        out += chunk
    return bytes(out)
