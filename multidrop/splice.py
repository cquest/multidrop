"""Join canvas bands into one codestream, by byte surgery only.

Each band is a complete codestream that the encoder produced for its own slice
of the canvas, with a restart interval that divides its MCU count.  Because a
baseline scan may be reset only by a restart marker, the bands are joined by
writing the marker at each boundary and renumbering the whole run as one
counter — no re-encode, no coefficient touched.

What makes this legal is arithmetic the caller has already settled
(:func:`multidrop.grid.pick_restart_interval`): one interval shared by every
band, whole iMCU rows at every boundary, identical quantization and Huffman
tables.  What this module checks instead of trusting: the band heads agree
everywhere but in the ``SOF0`` height, there is exactly one scan, and the joined
scan carries as many markers as its MCU count requires.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .jpeg import headers


class SpliceError(ValueError):
    """The bands cannot be joined into one codestream; nothing was produced."""


@dataclass(frozen=True)
class BandParts:
    """The two halves of a band codestream: its header and its entropy payload."""

    head: bytes
    payload: bytes
    sof_height_at: int
    sos_at: int
    dri_at: int | None
    height: int
    width: int
    scans: int
    restart_interval: int


def band_parts(data: bytes) -> BandParts:
    """Split one band codestream into header and payload, with its offsets."""
    try:
        image = headers.parse(data)
    except headers.JpegStructureError as exc:
        raise SpliceError(f"band is not a readable codestream: {exc}") from exc
    if image.progressive:
        raise SpliceError(
            "bands must be baseline sequential; a progressive scan has no restart markers"
        )
    if image.scans != 1:
        raise SpliceError(f"a band must carry one scan, this one carries {image.scans}")

    head_end = eoi_at = None
    sof_height_at: int | None = None
    sos_at: int | None = None
    dri_at: int | None = None
    for marker, offset, payload in headers.iter_markers(data):
        if marker in headers.SOF_MARKERS:
            sof_height_at = offset + 4 + 1
        elif marker == headers.DRI:
            dri_at = offset
        elif marker == headers.SOS:
            head_end = offset + 4 + len(payload)
            sos_at = offset
        elif marker == headers.EOI:
            eoi_at = offset
            break
    if head_end is None or sof_height_at is None or eoi_at is None or sos_at is None:
        raise SpliceError("band has no SOS, no SOF or no EOI to splice on")
    if eoi_at < head_end:
        raise SpliceError("band ends before its scan starts")

    return BandParts(
        head=data[:head_end],
        payload=data[head_end:eoi_at],
        sof_height_at=sof_height_at,
        sos_at=sos_at,
        dri_at=dri_at,
        height=image.height,
        width=image.width,
        scans=image.scans,
        restart_interval=image.restart_interval,
    )


def _heads_agree(base: BandParts, other: BandParts, base_head: bytes) -> str | None:
    """Why two band heads differ, or ``None`` when they carry the same tables.

    The height field is allowed to differ: each band declares its own slice.
    Anything else — a different DQT, DHT, component count, sampling or restart
    interval — means the joined scan would be decoded through tables that are
    not the ones the coefficients were written with.
    """
    if len(base.head) != len(other.head):
        return f"headers are {len(base.head)} and {len(other.head)} bytes"
    other_head = bytearray(other.head)
    start = base.sof_height_at  # heads start at SOI, so the band offset is the index
    other_head[start : start + 2] = base_head[start : start + 2]
    if bytes(other_head) != base_head:
        for index, (mine, theirs) in enumerate(zip(base_head, other_head, strict=True)):
            if mine != theirs:
                return f"headers differ at byte {index}: {mine:#04x} against {theirs:#04x}"
    return None


def splice(
    bands: Sequence[bytes],
    *,
    canvas_height: int,
    restart_interval: int,
    total_mcus: int,
) -> bytes:
    """Join band codestreams into one stream of ``canvas_height`` rows.

    ``total_mcus`` is the MCU count of the joined canvas; the marker count of
    the result is checked against it, because a decoder that runs out of
    restart markers mid-scan reports a corrupt stream rather than wrong pixels.
    """
    if len(bands) < 2:
        raise SpliceError("splicing needs at least two bands")
    if restart_interval <= 0:
        raise SpliceError(
            "splicing needs a restart interval: a scan without reset cannot be joined"
        )

    parts = [band_parts(data) for data in bands]
    base = parts[0]
    if base.height + sum(part.height for part in parts[1:]) != canvas_height:
        raise SpliceError(
            f"bands add up to {base.height + sum(p.height for p in parts[1:])} rows, "
            f"the canvas is {canvas_height} tall"
        )
    for index, part in enumerate(parts, start=1):
        if part.restart_interval != restart_interval:
            raise SpliceError(
                f"band {index} was written with restart interval {part.restart_interval}, "
                f"the join needs {restart_interval}"
            )
        why = _heads_agree(base, part, base.head)
        if why is not None:
            raise SpliceError(f"band {index} does not match band 0: {why}")

    head = bytearray(base.head)
    at = base.sof_height_at
    head[at : at + 2] = canvas_height.to_bytes(2)
    if base.dri_at is None:
        dri = bytes([0xFF, headers.DRI, 0x00, 0x04]) + restart_interval.to_bytes(2)
        head[base.sos_at : base.sos_at] = dri

    joined = bytearray(head)
    for index, part in enumerate(parts):
        if index:
            joined += bytes([0xFF, headers.RST0])
        joined += part.payload
    joined += bytes([0xFF, headers.EOI])

    expected = total_mcus // restart_interval - 1
    counter = _renumber_markers(joined, start=base.sos_at)
    if counter != expected:
        raise SpliceError(
            f"the joined scan carries {counter} restart markers, a canvas of "
            f"{total_mcus} MCUs at interval {restart_interval} needs {expected}"
        )
    return bytes(joined)


def _renumber_markers(data: bytearray, *, start: int) -> int:
    """Rewrite every ``RSTn`` after ``start`` from one counter; return the count.

    Each band restarted its own counter at ``RST0``, and one scan has one
    counter cycling 0..7.  Stuffed ``FF00`` bytes and the ``FF`` fill of a
    padded byte are not markers and are left alone: the walker knows the
    difference because it walks the entropy data, not the bytes.
    """
    count = 0
    for marker, offset, _payload in headers.iter_markers(bytes(data)):
        if offset <= start:
            continue
        if headers.RST0 <= marker <= headers.RST7:
            data[offset + 1] = headers.RST0 + count % 8
            count += 1
    return count
