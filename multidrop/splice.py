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

Two output shapes: :func:`splice` returns the joined codestream, :func:`splice_to`
writes it into an open descriptor as it goes, which keeps the joined copy out of
memory.  Both run the same checks and write the same bytes.
"""

from __future__ import annotations

import os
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
    #: Offset of `payload` inside the band codestream it was cut out of, so the
    #: streaming join can walk the band it already has instead of the payload.
    payload_at: int = 0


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
        payload_at=head_end,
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
    head, parts = _join_head(bands, canvas_height=canvas_height, restart_interval=restart_interval)

    joined = bytearray(head)
    for index, part in enumerate(parts):
        if index:
            joined += bytes([0xFF, headers.RST0])
        joined += part.payload
    joined += bytes([0xFF, headers.EOI])

    _check_markers(_renumber_markers(joined, start=parts[0].sos_at), total_mcus, restart_interval)
    return bytes(joined)


def splice_to(
    fd: int,
    bands: Sequence[bytes],
    *,
    canvas_height: int,
    restart_interval: int,
    total_mcus: int,
    inject: bytes = b"",
) -> int:
    """Join band codestreams into an open descriptor; return the byte count.

    The bytes written are the bytes :func:`splice` returns, they only never
    gather in one buffer: what is resident is one band payload at a time, not
    the joined codestream beside the parts it was made of.

    ``inject`` is carried bytes to place right after ``SOI`` — the APP and COM
    segments of the first tile.  It is what ``meta.insert`` adds at the end of
    the memory path, written here as the head goes out.
    """
    head, parts = _join_head(bands, canvas_height=canvas_height, restart_interval=restart_interval)
    if inject:
        head = head[:2] + inject + head[2:]

    written = _write_all(fd, head)
    counter = 0
    for index, (band, part) in enumerate(zip(bands, parts, strict=True)):
        if index:
            written += _write_all(fd, bytes([0xFF, headers.RST0 + counter % 8]))
            counter += 1
        # Renumbering rewrites marker codes, never lengths: the payload goes out
        # in full, so its size is known without counting the runs on the way.
        counter += _write_renumbered(fd, band, part, counter)
        written += len(part.payload)
    written += _write_all(fd, bytes([0xFF, headers.EOI]))

    _check_markers(counter, total_mcus, restart_interval)
    return written


def _join_head(
    bands: Sequence[bytes], *, canvas_height: int, restart_interval: int
) -> tuple[bytes, list[BandParts]]:
    """Run every check a join must pass, and return the patched head with the parts.

    Both joins start here so the two paths cannot drift: these checks and the
    ``SOF0`` height patch are the whole contract of a legal join.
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
    return bytes(head), parts


def _check_markers(counter: int, total_mcus: int, restart_interval: int) -> None:
    """Refuse a join whose marker count does not match the canvas it claims."""
    expected = total_mcus // restart_interval - 1
    if counter != expected:
        raise SpliceError(
            f"the joined scan carries {counter} restart markers, a canvas of "
            f"{total_mcus} MCUs at interval {restart_interval} needs {expected}"
        )


def _write_all(fd: int, data: bytes) -> int:
    """Write every byte of ``data`` to ``fd``; return how many were written."""
    view = memoryview(data)
    written = 0
    while view:
        count = os.write(fd, view)
        view = view[count:]
        written += count
    return written


def _write_renumbered(fd: int, band: bytes, part: BandParts, start: int) -> int:
    """Write one band payload with its ``RSTn`` markers renumbered from ``start``.

    The walk is over the band codestream, because that is what the marker walker
    reads - a payload on its own has no ``SOI`` to start from - and only the
    markers inside the payload range are rewritten.  The payload goes out in runs
    between markers, so renumbering costs a transient slice rather than a copy of
    the whole band.  ``offset`` is the ``FF`` that opens the marker and the code
    follows it: the run up to and including that ``FF`` goes out as it is, and the
    two bytes of the marker are re-issued with the new number.
    Returns how many markers were rewritten.
    """
    counter = start
    low = part.payload_at
    high = part.payload_at + len(part.payload)
    position = low
    for marker, offset, _payload in headers.iter_markers(band):
        if offset < low:
            continue
        if offset >= high:
            break
        if not headers.RST0 <= marker <= headers.RST7:
            continue
        _write_all(fd, band[position : offset + 1])
        _write_all(fd, bytes([headers.RST0 + counter % 8]))
        counter += 1
        position = offset + 2
    _write_all(fd, band[position:high])
    return counter - start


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
