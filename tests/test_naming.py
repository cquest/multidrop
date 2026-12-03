"""Tile names of the shape ``C_L.jpg``: column ``C``, row ``L``.

Pure Python: nothing here needs the shim or the libjpeg command-line tools, the
subject is the file name and the order it implies.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from multidrop.naming import NamingError, is_tile, outside_grid, placed_tiles, position_of


def test_the_column_and_the_row_come_from_the_name():
    assert position_of(Path("2_3.jpg")) == (2, 3)
    assert position_of(Path("0_0.jpeg")) == (0, 0)
    assert position_of(Path("10_12.JPG")) == (10, 12)


def test_a_name_that_is_not_a_cell_is_not_guessed_at():
    for name in (
        "tile7.jpg",
        "r0c1.jpg",
        "1.jpg",
        "_2.jpg",
        "2_.jpg",
        "1_2_3.jpg",
        "-1_2.jpg",
        "a_2.jpg",
        "1_2.png",
        "1_2.jpg.bak",
        "1_2",
    ):
        assert position_of(Path(name)) is None, name


def test_the_extension_rule_is_the_one_the_directories_use():
    assert is_tile(Path("a.JPG"))
    assert is_tile(Path("a.jpeg"))
    assert not is_tile(Path("a.png"))


def test_zero_padding_makes_a_number_not_a_sort_key():
    assert position_of(Path("02_03.jpg")) == (2, 3)
    order = placed_tiles([Path(name) for name in ("02_03.jpg", "2_10.jpg", "10_2.jpg")])
    assert [(item.column, item.row) for item in order] == [(10, 2), (2, 3), (2, 10)]


def test_the_order_is_row_first_then_column():
    names = ("2_1.jpg", "0_0.jpg", "10_0.jpg", "1_1.jpg", "0_1.jpg")
    order = placed_tiles([Path(name) for name in names])
    assert [item.path.name for item in order] == [
        "0_0.jpg",
        "10_0.jpg",
        "0_1.jpg",
        "1_1.jpg",
        "2_1.jpg",
    ]


def test_a_directory_of_plain_names_has_no_cells_at_all():
    assert placed_tiles([Path("r0c0.jpg"), Path("r0c1.jpg")]) is None
    assert placed_tiles([]) == []


def test_a_directory_that_mixes_the_two_names_is_refused():
    with pytest.raises(NamingError) as raised:
        placed_tiles([Path("0_0.jpg"), Path("r0c1.jpg")])
    message = str(raised.value)
    assert "name every tile C_L.jpg, or none of them" in message
    assert "r0c1.jpg" in message


def test_two_names_on_one_cell_are_refused():
    with pytest.raises(NamingError) as raised:
        placed_tiles([Path("2_3.jpg"), Path("02_3.jpg")])
    message = str(raised.value)
    assert "column 2, row 3" in message
    assert "2_3.jpg" in message and "02_3.jpg" in message


def test_the_grid_fit_lists_the_loose_cells_in_painter_order():
    cells = [(0, 0), (2, 0), (0, 3), (5, 1)]
    assert outside_grid(cells, columns=2, rows=3) == [(2, 0), (5, 1), (0, 3)]
    assert outside_grid([(0, 0), (1, 2)], columns=2, rows=3) == []
