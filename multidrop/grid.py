"""Placement arithmetic: pixel rectangles to coefficient-block windows.

Kept free of libjpeg so the grid rules can be tested on their own.  The one
thing that cannot be negotiated is alignment: a tile may only start on an iMCU
boundary, because that is the only offset at which its blocks land on the
destination's blocks.  A tile that does not start there is refused: moving it
would change what the assembled image shows, so the caller has to decide.
"""

from __future__ import annotations

from dataclasses import dataclass


class PlacementError(ValueError):
    """A tile cannot be placed as asked, and nothing was written."""


@dataclass(frozen=True)
class Rect:
    """A pixel rectangle: origin and size, in source pixel units."""

    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def overlaps(self, other: Rect) -> bool:
        return (
            self.x < other.right
            and other.x < self.right
            and self.y < other.bottom
            and other.y < self.bottom
        )

    def intersection(self, other: Rect) -> Rect | None:
        x, y = max(self.x, other.x), max(self.y, other.y)
        right, bottom = min(self.right, other.right), min(self.bottom, other.bottom)
        if right <= x or bottom <= y:
            return None
        return Rect(x, y, right - x, bottom - y)


@dataclass(frozen=True)
class ComponentGeometry:
    """Sampling factors and block grid of one component of a tile or canvas."""

    h_sampling: int
    v_sampling: int
    width_in_blocks: int
    height_in_blocks: int

    @property
    def as_spec(self) -> str:
        return f"h{self.h_sampling}v{self.v_sampling}"


@dataclass(frozen=True)
class Paste:
    """One block-window copy: ``src`` window of a tile onto ``dst`` of the canvas."""

    component: int
    dst_row: int
    src_row: int
    nrows: int
    dst_col: int
    src_col: int
    ncols: int


def blocks_for(pixels: int, sampling: int, max_sampling: int) -> int:
    """Blocks on one axis, the formula of jcmaster.c initial_setup()."""
    return -(-pixels * sampling // (max_sampling * 8))


def is_aligned(offset: int, mcu: int) -> bool:
    return offset % mcu == 0


def nearest_aligned(offset: int, mcu: int) -> tuple[int, int]:
    """The two iMCU multiples around ``offset``, lowest first."""
    low = offset - (offset % mcu)
    return (low, low if offset % mcu == 0 else low + mcu)


def unaligned_message(rect: Rect, tile: Rect, mcu: tuple[int, int]) -> str:
    """Refusal text naming the constraint and the two nearest placements."""
    x_low, x_high = nearest_aligned(rect.x, mcu[0])
    y_low, y_high = nearest_aligned(rect.y, mcu[1])
    return (
        f"tile {tile.w}x{tile.h} at ({rect.x}, {rect.y}) is not on the iMCU grid "
        f"{mcu[0]}x{mcu[1]}; nearest placements are ({x_low}, {y_low}) and "
        f"({x_high}, {y_high}), and only those two can land block on block"
    )


def fit_inside(rect: Rect, tile: Rect, canvas: Rect) -> None:
    """Refuse a tile that would hang off the canvas, naming the delta needed."""
    if rect.x < 0 or rect.y < 0:
        raise PlacementError(f"tile origin ({rect.x}, {rect.y}) is outside the canvas")
    over_right = rect.right - canvas.w
    over_bottom = rect.bottom - canvas.h
    if over_right > 0 or over_bottom > 0:
        raise PlacementError(
            f"tile {tile.w}x{tile.h} at ({rect.x}, {rect.y}) runs {over_right} px past "
            f"the canvas width {canvas.w} and {over_bottom} px past its height "
            f"{canvas.h}; the canvas must be at least "
            f"{max(canvas.w, rect.right)}x{max(canvas.h, rect.bottom)}"
        )


def plan_paste(
    rect: Rect,
    tile: Rect,
    canvas: Rect,
    geometry: ComponentGeometry,
    canvas_geometry: ComponentGeometry,
    component: int,
    mcu: tuple[int, int],
) -> list[Paste]:
    """Block windows that copy one tile component onto the canvas.

    The tile is read one iMCU row group at a time, in increasing row order: a
    virtual coefficient array is a sliding window, and jumping backwards makes
    the memory manager page the array back from its temporary file.
    """
    if geometry.h_sampling != canvas_geometry.h_sampling or (
        geometry.v_sampling != canvas_geometry.v_sampling
    ):
        raise PlacementError(
            f"component {component} of the tile is {geometry.as_spec} but the canvas "
            f"is {canvas_geometry.as_spec}"
        )
    if not (is_aligned(rect.x, mcu[0]) and is_aligned(rect.y, mcu[1])):
        raise PlacementError(unaligned_message(rect, tile, mcu))
    fit_inside(rect, tile, canvas)

    h_samp, v_samp = geometry.h_sampling, geometry.v_sampling
    dst_col = rect.x // mcu[0] * h_samp
    dst_row = rect.y // mcu[1] * v_samp
    # Round the tile raster up to its own block grid, exactly as the encoder does.
    ncols = blocks_for(tile.w, h_samp, mcu[0] // 8)
    nrows = blocks_for(tile.h, v_samp, mcu[1] // 8)
    if ncols > geometry.width_in_blocks or nrows > geometry.height_in_blocks:
        raise PlacementError(
            f"component {component}: a {tile.w}x{tile.h} tile needs "
            f"{ncols}x{nrows} blocks but its codestream holds "
            f"{geometry.width_in_blocks}x{geometry.height_in_blocks}"
        )
    if dst_col + ncols > canvas_geometry.width_in_blocks or (
        dst_row + nrows > canvas_geometry.height_in_blocks
    ):
        raise PlacementError(
            f"component {component}: the tile would need blocks up to "
            f"{dst_col + ncols}x{dst_row + nrows}, the canvas holds "
            f"{canvas_geometry.width_in_blocks}x{canvas_geometry.height_in_blocks}"
        )

    group = v_samp
    return [
        Paste(
            component=component,
            dst_row=dst_row + start,
            src_row=start,
            nrows=min(group, nrows - start),
            dst_col=dst_col,
            src_col=0,
            ncols=ncols,
        )
        for start in range(0, nrows, group)
    ]


def uncovered(canvas: Rect, placed: list[Rect]) -> list[Rect]:
    """Bands of the canvas no tile covers, as pixel rectangles.

    Only used for reporting and for the explicit zero-fill path; a canvas opened
    with ``pre_zero`` already holds zeros there.
    """
    if not placed:
        return [canvas]
    rows: list[Rect] = []
    for y in range(canvas.y, canvas.bottom):
        gaps: list[tuple[int, int]] = []
        covered: list[tuple[int, int]] = sorted(
            (r.x, r.right) for r in placed if r.y <= y < r.bottom
        )
        cursor = canvas.x
        for left, right in covered:
            if left > cursor:
                gaps.append((cursor, left))
            cursor = max(cursor, right)
        if cursor < canvas.right:
            gaps.append((cursor, canvas.right))
        for left, right in gaps:
            if right > left:
                rows.append(Rect(left, y, right - left, 1))
    merged: list[Rect] = []
    for gap in rows:
        for slot, band in enumerate(merged):
            if band.x == gap.x and band.w == gap.w and band.bottom == gap.y:
                merged[slot] = Rect(band.x, band.y, band.w, band.h + 1)
                break
        else:
            merged.append(gap)
    return merged
