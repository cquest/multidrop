"""Tile names that carry their position on the grid: ``C_L.jpg``.

``C`` is the column and ``L`` the row, so ``2_3.jpg`` is the tile of column 2,
row 3.  The numbers are read as integers, which makes ``02_3.jpg`` the same cell
as ``2_3.jpg``.  The order this module produces is row first, then column: the
painter order of a regular grid, which is the order `assemble()` expects for
tiles that must not overwrite one another.

Pure Python on purpose: it only reads file names, never a codestream, so the
detection and the ordering are testable with no shim built and no tile decoded.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

TILE_SUFFIXES = frozenset({".jpg", ".jpeg"})

_PLACED = re.compile(r"\A(?P<column>\d+)_(?P<row>\d+)\Z")


class NamingError(ValueError):
    """Two tile names claim the same cell of the grid."""


@dataclass(frozen=True)
class Placed:
    """One tile file and the cell of the grid its name declares."""

    path: Path
    column: int
    row: int

    @property
    def cell(self) -> tuple[int, int]:
        return (self.column, self.row)

    @property
    def painter_key(self) -> tuple[int, int]:
        """Sort key: row first, then column."""
        return (self.row, self.column)


def is_tile(path: Path) -> bool:
    """Whether this file is a tile by extension, the rule `--dir` already uses."""
    return path.suffix.lower() in TILE_SUFFIXES


def position_of(path: Path) -> tuple[int, int] | None:
    """(column, row) when the name has the ``C_L.jpg`` shape, else None."""
    if not is_tile(path):
        return None
    match = _PLACED.match(path.stem)
    if match is None:
        return None
    return int(match["column"]), int(match["row"])


def placed_tiles(paths: Iterable[Path]) -> list[Placed] | None:
    """The tiles in painter order when every name declares its cell.

    Returns None when no name has the ``C_L.jpg`` shape, the case of a directory
    named by its sort order.  A directory where only some names carry a cell is a
    hard error: the two rules disagree about where a tile goes, and the disagreement
    would show up as an image with tiles in the wrong place.  Two names on one cell
    are refused for the same reason, one of them would win by sort order.
    """
    placed: list[Placed] = []
    plain: list[Path] = []
    for path in paths:
        cell = position_of(path)
        if cell is None:
            plain.append(path)
        else:
            placed.append(Placed(path, cell[0], cell[1]))
    if plain and placed:
        raise NamingError(
            f"{len(placed)} name(s) give a column and a row, {len(plain)} do not, for example "
            f"{plain[0].name}: name every tile C_L.jpg, or none of them"
        )
    if plain:
        return None
    _refuse_duplicate_cells(placed)
    placed.sort(key=lambda item: item.painter_key)
    return placed


def outside_grid(
    cells: Iterable[tuple[int, int]], columns: int, rows: int
) -> list[tuple[int, int]]:
    """The cells that do not fit a grid of `columns` by `rows`, in painter order."""
    loose = [cell for cell in cells if cell[0] >= columns or cell[1] >= rows]
    return sorted(loose, key=lambda cell: (cell[1], cell[0]))


def _refuse_duplicate_cells(placed: list[Placed]) -> None:
    by_cell: dict[tuple[int, int], list[str]] = {}
    for item in placed:
        by_cell.setdefault(item.cell, []).append(item.path.name)
    for cell, names in sorted(by_cell.items(), key=lambda entry: (entry[0][1], entry[0][0])):
        if len(names) > 1:
            raise NamingError(
                f"column {cell[0]}, row {cell[1]} is claimed by "
                f"{', '.join(sorted(names))}: two tiles cannot land on one cell"
            )
