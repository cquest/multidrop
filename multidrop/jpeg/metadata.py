"""The APPn and COM segments of a codestream: read them from a tile, put them back.

libjpeg's coefficient write path emits the tables, the frame header, the scan and
nothing else - no `APP0`, no Exif, no XMP.  The copy path is coefficient-exact and
that is the point, but it silently drops metadata the user owns: the Exif block of a
panorama is where the capture date, the Make, the lens and the stitcher live.

So the segments are handled here, in pure Python, on the byte level: they are read
from the first tile and inserted on the assembled codestream.  Two rules keep this
safe:

* payloads are **opaque blobs**.  Nothing here is parsed except for the small TIFF
  walk in `declared_raster`, which only reads two numbers to cross-check the canvas;
  the Exif thumbnail of a GoPro file carries its own SOF0 and DHT, and anything that
  scans those bytes as frame data finds a second, wrong frame;
* the segments come from **one tile**, the first in painter order.  Every tile of a
  real multi-crop carries a copy of the same metadata; merging N copies of it is a
  merge conflict, not a concatenation, so the first tile's copy wins and the others
  are dropped.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from . import headers
from .headers import ReadBuffer

# Payload signatures, as they appear right after the segment length.
JFIF_SIGNATURE = b"JFIF\x00"
EXIF_SIGNATURE = b"Exif\x00\x00"
XMP_SIGNATURE = b"http://ns.adobe.com/xap/1.0/\x00"
XMP_EXTENDED_SIGNATURE = b"http://ns.adobe.com/xmp/extension/\x00"
ICC_SIGNATURE = b"ICC_PROFILE\x00"
ADOBE_SIGNATURE = b"Adobe\x00"

# Segment kinds, the vocabulary the policies are written in.
KIND_JFIF = "jfif"
KIND_EXIF = "exif"
KIND_XMP = "xmp"
KIND_XMP_EXTENDED = "xmp-extended"
KIND_ICC = "icc"
KIND_ADOBE = "adobe"
KIND_COMMENT = "comment"

# The metadata a camera or an editor reports as "the EXIF" is the Exif sub-IFD
# dimensions when it has them, and the TIFF dimensions otherwise.
TAG_IMAGE_WIDTH = 0x0100
TAG_IMAGE_HEIGHT = 0x0101
TAG_EXIF_SUBIFD = 0x8769
TAG_PIXEL_X_DIMENSION = 0xA002
TAG_PIXEL_Y_DIMENSION = 0xA003

TIFF_SHORT = 3
TIFF_LONG = 4
TIFF_SLONG = 9

#: Metadata policies, in the order they are offered on the command line.
POLICIES = ("exif-xmp", "all", "none")
DEFAULT_POLICY = "exif-xmp"

#: Which kinds each policy carries onto the output.  `"all"` means every APP and COM
#: segment of the source tile except the JFIF `APP0`: the coefficient encoder writes its
#: own `APP0` from the tile's densities (and its own `APP14` when the tile carries the
#: Adobe transform), so copying the source's would put two of them in the file.
CARRIED: dict[str, tuple[str, ...]] = {
    "exif-xmp": (KIND_EXIF, KIND_XMP, KIND_XMP_EXTENDED),
    "all": (
        KIND_EXIF,
        KIND_XMP,
        KIND_XMP_EXTENDED,
        KIND_ICC,
        KIND_ADOBE,
        KIND_COMMENT,
        "app0",
        "app1",
        "app2",
        "app3",
        "app4",
        "app5",
        "app6",
        "app7",
        "app8",
        "app9",
        "app10",
        "app11",
        "app12",
        "app13",
        "app15",
    ),
    "none": (),
}


class MetadataError(ValueError):
    """A metadata policy or segment is not usable."""


@dataclass(frozen=True)
class Segment:
    """One APPn or COM segment: its kind, its marker and its opaque payload."""

    kind: str
    marker: int
    payload: bytes

    @property
    def size(self) -> int:
        """Bytes this segment takes once written back, marker and length included."""
        return len(self.payload) + 4

    def __repr__(self) -> str:
        return f"Segment(kind={self.kind!r}, marker=0x{self.marker:02X}, bytes={len(self.payload)})"


def kind_of(marker: int, payload: bytes) -> str:
    """Name a segment by its marker and payload signature."""
    if marker == headers.COM:
        return KIND_COMMENT
    if marker == 0xE0 and payload.startswith(JFIF_SIGNATURE):
        return KIND_JFIF
    if marker == 0xE1 and payload.startswith(EXIF_SIGNATURE):
        return KIND_EXIF
    if marker == 0xE1 and payload.startswith(XMP_SIGNATURE):
        return KIND_XMP
    if marker == 0xE1 and payload.startswith(XMP_EXTENDED_SIGNATURE):
        return KIND_XMP_EXTENDED
    if marker == 0xE2 and payload.startswith(ICC_SIGNATURE):
        return KIND_ICC
    if marker == 0xEE and payload.startswith(ADOBE_SIGNATURE):
        return KIND_ADOBE
    return f"app{marker - 0xE0}"


def check_policy(name: str) -> str:
    """Validate a policy name, naming the allowed ones when it is not one of them."""
    if name not in POLICIES:
        raise MetadataError(
            f"unknown metadata policy {name!r}: expected one of {' '.join(POLICIES)}"
        )
    return name


def read(data: ReadBuffer) -> tuple[Segment, ...]:
    """Every APPn and COM segment of a codestream, in source order.

    Payloads stay opaque; only the marker is looked at.  `headers.iter_markers` stops
    at the first EOI, so anything a tool appended after it is not read - which is
    also what every decoder sees.

    A payload read out of a file mapping is a copy, as every slice of a mapping is:
    carrying the segments therefore never keeps the tile's pages alive.
    """
    segments: list[Segment] = []
    for marker, _offset, payload in headers.iter_markers(data):
        if marker == headers.COM or marker in headers.JPEG_APPn:
            segments.append(Segment(kind_of(marker, payload), marker, payload))
    return tuple(segments)


def select(segments: Iterable[Segment], policy: str) -> tuple[Segment, ...]:
    """The segments a policy carries, in source order."""
    check_policy(policy)
    if policy == "none":
        return ()
    carried = set(CARRIED[policy])
    return tuple(segment for segment in segments if segment.kind in carried)


def encode(segments: Sequence[Segment]) -> bytes:
    """Write segments back as `FF <marker> <length> <payload>`, in the given order."""
    out = bytearray()
    for segment in segments:
        length = len(segment.payload) + 2
        out += bytes((0xFF, segment.marker, length >> 8, length & 0xFF))
        out += segment.payload
    return bytes(out)


def insert(codestream: bytes, segments: Sequence[Segment]) -> bytes:
    """Put the segments right after `SOI`, keeping their order.

    That is where they were in the tile, and it is the only place they can go: a
    `DHT` or `SOS` before them would make the metadata unreachable, and libjpeg
    itself writes every APPn it is given at that same spot.
    """
    if not segments:
        return codestream
    return codestream[:2] + encode(segments) + codestream[2:]


def describe(segments: Sequence[Segment]) -> str:
    """One human-readable line: `exif 1733 B, xmp 61027 B`, or `none`."""
    if not segments:
        return "none"
    return ", ".join(f"{segment.kind} {len(segment.payload)} B" for segment in segments)


# ------------------------------------------------------- the Exif raster cross-check


def _tiff_reader(payload: bytes) -> tuple[bytes, str] | None:
    """Strip the `Exif\\0\\0` header and report the byte order of the TIFF block."""
    if not payload.startswith(EXIF_SIGNATURE):
        return None
    tiff = payload[len(EXIF_SIGNATURE) :]
    if len(tiff) < 8:
        return None
    order = tiff[:2]
    if order == b"II":
        return tiff, "little"
    if order == b"MM":
        return tiff, "big"
    return None


def _scalar(tiff: bytes, order: str, entry: bytes) -> int | None:
    """The single value of a TIFF entry, inline or behind an offset."""
    kind = int.from_bytes(entry[2:4], order)
    count = int.from_bytes(entry[4:8], order)
    if count != 1:
        return None
    if kind == TIFF_SHORT:
        return int.from_bytes(entry[8:10], order)
    if kind == TIFF_LONG:
        return int.from_bytes(entry[8:12], order)
    if kind == TIFF_SLONG:
        # qoocam3u.jpg writes its ImageWidth as a signed long, so accept it.
        return int.from_bytes(entry[8:12], order, signed=True)
    return None


def _entries(tiff: bytes, order: str, offset: int) -> dict[int, bytes] | None:
    """Read one IFD as `tag -> entry`, or None when it does not fit in the block."""
    if offset + 2 > len(tiff):
        return None
    count = int.from_bytes(tiff[offset : offset + 2], order)
    if count > 0x1000 or offset + 2 + 12 * count > len(tiff):
        return None
    return {
        int.from_bytes(tiff[offset + 2 + 12 * i : offset + 4 + 12 * i], order): tiff[
            offset + 2 + 12 * i : offset + 14 + 12 * i
        ]
        for i in range(count)
    }


def _dimension(tiff: bytes, order: str, entries: dict[int, bytes], tag: int) -> int | None:
    """One SHORT or LONG dimension, or None when the entry is absent or odd."""
    return _scalar(tiff, order, entries[tag]) if tag in entries else None


def declared_raster(payload: bytes) -> tuple[int, int] | None:
    """The raster an Exif block declares, as `(width, height)`, or None.

    Defensive by construction: a malformed block returns None instead of raising,
    because the caller only uses the number to warn about a resized export, and a
    wrong warning is worse than no warning.
    """
    read_tiff = _tiff_reader(payload)
    if read_tiff is None:
        return None
    tiff, order = read_tiff
    ifd0 = _entries(tiff, order, int.from_bytes(tiff[4:8], order))
    if ifd0 is None:
        return None
    width = height = None
    sub = ifd0.get(TAG_EXIF_SUBIFD)
    if sub is not None:
        inner = _entries(tiff, order, int.from_bytes(sub[8:12], order))
        if inner is not None:
            width = _dimension(tiff, order, inner, TAG_PIXEL_X_DIMENSION)
            height = _dimension(tiff, order, inner, TAG_PIXEL_Y_DIMENSION)
    if width is None or height is None:
        width = _dimension(tiff, order, ifd0, TAG_IMAGE_WIDTH)
        height = _dimension(tiff, order, ifd0, TAG_IMAGE_HEIGHT)
    if width is None or height is None or width <= 0 or height <= 0:
        return None
    return width, height
