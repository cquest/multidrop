"""Marker-level reading of a JPEG codestream, in pure Python.

Two jobs:

* tell the structure of a codestream (frame, sampling, tables, scans) without
  decoding a single pixel;
* act as an independent cross-check of what the libjpeg bindings report, which
  is what makes a struct-layout mismatch in the bindings loud rather than
  silent.

APP and COM payloads are treated as opaque blobs: they are never scanned for
markers.  An Exif thumbnail carries its own SOF0 and DHT, and a walker that
reads those bytes as if they belonged to the frame will find a second, wrong
frame.
"""

from __future__ import annotations

import mmap
from collections.abc import Iterator
from dataclasses import dataclass, field

#: What a codestream may be read from: bytes in memory, or the read-only mapping of
#: a file that ``inputs.open_input`` hands back.  Every reader here accepts both,
#: and none of them copies the buffer.
ReadBuffer = bytes | mmap.mmap

SOI = 0xD8
EOI = 0xD9
SOS = 0xDA
DHT = 0xC4
DQT = 0xDB
DRI = 0xDD
RST0 = 0xD0
RST7 = 0xD7
TEM = 0x01
JPEG_APPn = frozenset(range(0xE0, 0xF0))

SOF_BASELINE = 0xC0
SOF_BASELINE_EXT = 0xC1
SOF_PROGRESSIVE = 0xC2
SOF_CODELESS = 0xC8
# A frame (SOF) marker carries the process code in its low nibble, so the
# encoding class is decoded, not guessed from a list of markers:
#   0 baseline sequential      8 reserved for JPEG subsets
#   1 extended sequential      9 extended sequential, arithmetic
#   2 progressive             10 progressive, arithmetic
#   3 lossless sequential     11 lossless sequential, arithmetic
#   5 differential sequential 13 differential sequential, arithmetic
#   6 differential progressive 14 differential progressive, arithmetic
#   7 differential lossless   15 differential lossless, arithmetic
# 0xC4 is DHT and 0xCC is DAC, so neither is a frame marker; 0xC8 is reserved.
SOF_MARKERS = frozenset(range(0xC0, 0xCF)) - {0xC4, 0xC8, 0xCC}
PROGRESSIVE_PROCESSES = frozenset({0x02, 0x06, 0x0A, 0x0E})
LOSSLESS_PROCESSES = frozenset({0x03, 0x07, 0x0B, 0x0F})
DIFFERENTIAL_PROCESSES = frozenset({0x05, 0x06, 0x0D, 0x0E, 0x0F})
PROCESS_NAMES = {
    0x00: "baseline sequential",
    0x01: "extended sequential",
    0x02: "progressive",
    0x03: "lossless sequential",
    0x05: "differential sequential",
    0x06: "differential progressive",
    0x07: "differential lossless",
    0x09: "extended sequential, arithmetic",
    0x0A: "progressive, arithmetic",
    0x0B: "lossless sequential, arithmetic",
    0x0D: "differential sequential, arithmetic",
    0x0E: "differential progressive, arithmetic",
    0x0F: "differential lossless, arithmetic",
}
DAC = 0xCC
COM = 0xFE


def _zigzag_order(size: int = 8) -> tuple[int, ...]:
    """Natural (row-major) index of each coefficient in transmission order.

    Computed rather than transcribed: a hand-copied table is exactly 62 entries
    long often enough to be a real hazard, and the diagonals alternate direction
    — even diagonals run up, odd diagonals run down.
    """
    order: list[int] = []
    for diagonal in range(2 * size - 1):
        low, high = max(0, diagonal - size + 1), min(diagonal, size - 1)
        rows = range(high, low - 1, -1) if diagonal % 2 == 0 else range(low, high + 1)
        order.extend(row * size + (diagonal - row) for row in rows)
    assert len(order) == size * size
    return tuple(order)


ZIGZAG = _zigzag_order()
"""Natural index of the k-th coefficient in transmission (zig-zag) order."""


class JpegStructureError(ValueError):
    """The codestream is truncated, malformed, or outside the supported set."""


@dataclass(frozen=True)
class ComponentSpec:
    component_id: int
    h_sampling: int
    v_sampling: int
    quant_tbl_no: int

    def as_spec(self) -> str:
        return f"h{self.h_sampling}v{self.v_sampling}"


@dataclass
class JpegCodestream:
    width: int
    height: int
    precision: int
    components: tuple[ComponentSpec, ...]
    sof_marker: int
    scans: int
    restart_interval: int
    restart_markers: int = 0
    quant_tables: dict[int, tuple[int, ...]] = field(default_factory=dict)
    huff_tables: tuple[tuple[int, int], ...] = ()  # (class, id)

    @property
    def process_code(self) -> int:
        return self.sof_marker & 0x0F

    @property
    def process_name(self) -> str:
        return PROCESS_NAMES.get(self.process_code, f"unknown (SOF 0x{self.sof_marker:02X})")

    @property
    def progressive(self) -> bool:
        return self.process_code in PROGRESSIVE_PROCESSES

    @property
    def arithmetic(self) -> bool:
        """Arithmetic entropy coding: process codes 8 and up."""
        return (self.sof_marker & 0x08) != 0

    @property
    def lossless(self) -> bool:
        return self.process_code in LOSSLESS_PROCESSES

    @property
    def differential(self) -> bool:
        return self.process_code in DIFFERENTIAL_PROCESSES

    @property
    def mcu_size(self) -> tuple[int, int]:
        h = max(c.h_sampling for c in self.components)
        v = max(c.v_sampling for c in self.components)
        return 8 * h, 8 * v

    def blocks(self, index: int) -> tuple[int, int]:
        """Blocks per row and block rows for component ``index``."""
        comp = self.components[index]
        mw, mh = self.mcu_size
        mcus_x = -(-self.width // mw)
        mcus_y = -(-self.height // mh)
        return mcus_x * comp.h_sampling, mcus_y * comp.v_sampling

    def sampling_label(self) -> str:
        return ",".join(f"{c.component_id}:{c.as_spec()}" for c in self.components)

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "precision": self.precision,
            "sof": f"0x{self.sof_marker:02X}",
            "process": self.process_name,
            "progressive": self.progressive,
            "arithmetic": self.arithmetic,
            "scans": self.scans,
            "restart_interval": self.restart_interval,
            "restart_markers": self.restart_markers,
            "mcu": list(self.mcu_size),
            "components": [
                {
                    "id": c.component_id,
                    "h": c.h_sampling,
                    "v": c.v_sampling,
                    "quant": c.quant_tbl_no,
                    "blocks": list(self.blocks(i)),
                }
                for i, c in enumerate(self.components)
            ],
            "quant_tables": sorted(self.quant_tables),
        }


def _skip_entropy_data(data: ReadBuffer, pos: int) -> int:
    """Advance past scan data to the next marker.

    Inside the entropy stream, 0xFF is only a marker when the following byte is
    neither 0x00 (stuffed) nor 0xFF (fill).  This is the one place where walking
    bytes is legitimate: it is entropy-coded data, not an APP payload.  The walk
    steps from one 0xFF to the next with ``bytes.find``, which runs in C: a
    byte-at-a-time loop over a 20 MB scan costs a second, this costs
    milliseconds (about one step per 256 bytes of scan).
    """
    n = len(data)
    while True:
        pos = data.find(b"\xff", pos)
        if pos < 0 or pos + 1 >= n:
            raise JpegStructureError("codestream ends inside scan data")
        following = data[pos + 1]
        if following not in (0x00, 0xFF):
            return pos
        pos += 2 if following == 0x00 else 1


def iter_markers(data: ReadBuffer) -> Iterator[tuple[int, int, bytes]]:
    """Yield ``(marker, offset, payload)`` for every marker segment.

    Yields entropy data segments as ``(SOS, offset, b'')`` and stops at EOI.
    """
    if len(data) < 2 or data[0] != 0xFF or data[1] != SOI:
        raise JpegStructureError("not a JPEG codestream: missing SOI")
    pos = 2
    while pos < len(data):
        if data[pos] != 0xFF:
            raise JpegStructureError(f"expected a marker at offset {pos}, found 0x{data[pos]:02X}")
        while data[pos] == 0xFF:
            pos += 1
        marker = data[pos]
        segment_start = pos - 1
        pos += 1
        if marker in (SOI, EOI):
            yield marker, segment_start, b""
            if marker == EOI:
                return
            continue
        if marker == TEM or RST0 <= marker <= RST7:
            yield marker, segment_start, b""
            if RST0 <= marker <= RST7:
                # A restart marker sits *inside* the scan, so entropy data
                # resumes immediately after it: skip forward again instead of
                # reading the scan bytes as a marker segment.
                pos = _skip_entropy_data(data, pos)
            continue
        if pos + 1 >= len(data):
            raise JpegStructureError(f"segment 0x{marker:02X} at {segment_start} is truncated")
        length = int.from_bytes(data[pos : pos + 2], "big")
        if length < 2:
            raise JpegStructureError(
                f"segment 0x{marker:02X} at {segment_start} has length {length}"
            )
        if pos + length > len(data):
            raise JpegStructureError(
                f"segment 0x{marker:02X} at {segment_start} claims {length} bytes, "
                f"only {len(data) - pos - 2} are left"
            )
        payload = data[pos + 2 : pos + length]
        pos += length
        yield marker, segment_start, payload
        if marker == SOS:
            pos = _skip_entropy_data(data, pos)


def parse_quantization(payload: bytes) -> Iterator[tuple[int, tuple[int, ...]]]:
    """Yield ``(table_id, values)`` from a DQT payload.

    Values come back in **natural** order, the way ``JQUANT_TBL.quantval`` holds
    them; the codestream carries them in zig-zag order, so the two views can be
    compared directly.
    """
    i = 0
    while i < len(payload):
        flag = payload[i]
        precision, table_id = flag >> 4, flag & 0x0F
        count = 2 if precision else 1
        if i + 1 + count * 64 > len(payload):
            raise JpegStructureError("DQT segment is truncated")
        values = [0] * 64
        for k in range(64):
            if precision:
                values[ZIGZAG[k]] = int.from_bytes(payload[i + 1 + 2 * k : i + 3 + 2 * k], "big")
            else:
                values[ZIGZAG[k]] = payload[i + 1 + k]
        yield table_id, tuple(values)
        i += 1 + count * 64


def parse(data: ReadBuffer) -> JpegCodestream:
    """Read the structure of the first (and only) frame of a codestream."""
    width = height = precision = 0
    sof_marker = -1
    components: tuple[ComponentSpec, ...] = ()
    quant: dict[int, tuple[int, ...]] = {}
    huff: list[tuple[int, int]] = []
    scans = 0
    restart_interval = 0
    restart_markers = 0
    seen_frame = False

    for marker, offset, payload in iter_markers(data):
        if marker == DQT:
            for table_id, values in parse_quantization(payload):
                quant[table_id] = values
        elif marker == DHT:
            i = 0
            while i < len(payload):
                huff.append((payload[i] >> 4, payload[i] & 0x0F))
                counts = payload[i + 1 : i + 17]
                i += 17 + sum(counts)
                if i > len(payload):
                    raise JpegStructureError("DHT segment is truncated")
        elif marker == DRI:
            restart_interval = int.from_bytes(payload[:2], "big")
        elif RST0 <= marker <= RST7:
            restart_markers += 1
        elif marker == SOS:
            if not seen_frame:
                raise JpegStructureError(f"SOS at {offset} appears before any frame (SOF)")
            scans += 1
        elif marker in SOF_MARKERS:
            if seen_frame:
                raise JpegStructureError(
                    "multiple frames in one codestream: only single-frame images are supported"
                )
            if len(payload) < 6:
                raise JpegStructureError(f"frame segment at {offset} is truncated")
            precision = payload[0]
            height = int.from_bytes(payload[1:3], "big")
            width = int.from_bytes(payload[3:5], "big")
            count = payload[5]
            if len(payload) < 6 + 3 * count:
                raise JpegStructureError(f"frame segment at {offset} is truncated")
            components = tuple(
                ComponentSpec(
                    payload[6 + 3 * i],
                    payload[7 + 3 * i] >> 4,
                    payload[7 + 3 * i] & 0x0F,
                    payload[8 + 3 * i],
                )
                for i in range(count)
            )
            for comp in components:
                if not 1 <= comp.h_sampling <= 4 or not 1 <= comp.v_sampling <= 4:
                    raise JpegStructureError(
                        f"component {comp.component_id} has sampling factors "
                        f"{comp.h_sampling}x{comp.v_sampling}, outside the 1..4 range"
                    )
            # A restart interval may be carried at the end of the frame header
            # instead of in a DRI segment: that is what cjpeg -restart emits.
            if len(payload) >= 6 + 3 * count + 2:
                restart_interval = int.from_bytes(payload[6 + 3 * count : 8 + 3 * count], "big")
            sof_marker = marker
            seen_frame = True
        # APPn, COM, DAC, DNL: opaque, never scanned for markers.

    if not seen_frame:
        raise JpegStructureError("no frame (SOF) marker found in the codestream")
    if scans == 0:
        raise JpegStructureError("frame has no scan")
    return JpegCodestream(
        width=width,
        height=height,
        precision=precision,
        components=components,
        sof_marker=sof_marker,
        scans=scans,
        restart_interval=restart_interval,
        restart_markers=restart_markers,
        quant_tables=quant,
        huff_tables=tuple(huff),
    )
