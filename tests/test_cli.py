"""Tests for the command line front end.

``info`` and the argument guards are pure Python.  The runs that place tiles
need the compiled shim, and the fixtures need the libjpeg command line tools, so
those tests skip with a message when either is missing.
"""

from __future__ import annotations

import json

import pytest
from conftest import PROJECT_ROOT, have_tools

import multidrop
from multidrop import cli
from multidrop.jpeg import headers
from multidrop.jpeg import metadata as meta

try:
    from multidrop.jpeg import libjpeg

    _SHIM_REASON = ""
except Exception as exc:  # pragma: no cover - the shim is optional at build time
    libjpeg = None
    _SHIM_REASON = f"the libjpeg shim is not built: {exc}"

pytestmark_shim = pytest.mark.skipif(libjpeg is None, reason=_SHIM_REASON)

import jpegbuild  # noqa: E402  (after the path setup in conftest)

needs_tools = pytest.mark.skipif(
    not have_tools("cjpeg", "djpeg", "jpegtran"), reason="libjpeg tools are missing"
)


def tiny_codestream() -> bytes:
    """A 16x16 single component frame: enough structure for the parser."""
    return jpegbuild.codestream(
        jpegbuild.quant_table([1] * 64),
        jpegbuild.frame(0xC0, width=16, height=16, specs=[(1, 1, 1, 0)]),
        jpegbuild.huff_table(),
        jpegbuild.scan_start([1]),
    )


def tagged_tiny_codestream() -> bytes:
    """The same 16x16 frame with the segments a camera puts in front of the tables."""
    return jpegbuild.codestream(
        jpegbuild.segment(0xE0, b"JFIF\x00\x01\x02\x01\x00H\x00H\x00\x00"),
        jpegbuild.exif_app1(16, 16),
        jpegbuild.xmp_app1(),
        jpegbuild.quant_table([1] * 64),
        jpegbuild.frame(0xC0, width=16, height=16, specs=[(1, 1, 1, 0)]),
        jpegbuild.huff_table(),
        jpegbuild.scan_start([1]),
    )


def without_jfif(data: bytes) -> list[tuple[str, bytes]]:
    """The carried segments of a codestream, its own JFIF boilerplate left out."""
    return [(s.kind, s.payload) for s in meta.read(data) if s.kind != meta.KIND_JFIF]


@pytest.fixture
def tiny(tmp_path):
    path = tmp_path / "tiny.jpg"
    path.write_bytes(tiny_codestream())
    return path


def test_info_reports_the_structure(tmp_path, capsys):
    path = tmp_path / "tiny.jpg"
    path.write_bytes(tiny_codestream())

    assert cli.main(["info", str(path)]) == 0

    printed = capsys.readouterr().out
    assert "16x16" in printed
    assert "baseline sequential" in printed
    assert "iMCU 8x8" in printed
    assert "one canvas of coefficients" in printed


def test_info_answers_in_json_when_asked(tmp_path, capsys):
    path = tmp_path / "tiny.jpg"
    path.write_bytes(tiny_codestream())

    assert cli.main(["info", "--json", "--grid", "2x2", str(path)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert (payload["width"], payload["height"]) == (16, 16)
    assert payload["mcu"] == [8, 8]
    assert payload["sampling"] == "1:h1v1"
    assert payload["tile"] == [8, 8]
    assert payload["coefficient_bytes"] == 16 * 16 * 2


def test_a_broken_codestream_is_reported_as_one_error(tmp_path, capsys):
    path = tmp_path / "junk.jpg"
    path.write_bytes(b"PNG\r\n\x1a\n not a jpeg")

    assert cli.main(["info", str(path)]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error:")
    assert path.name in captured.err


def test_the_tiles_must_come_from_exactly_one_source(tmp_path, capsys, tiny):
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"0,0,{tiny}\n")

    assert cli.main(["assemble", str(tmp_path / "out.jpg")]) == 1
    assert "give tiles with --manifest" in capsys.readouterr().err

    assert (
        cli.main(
            [
                "assemble",
                str(tmp_path / "out.jpg"),
                "--manifest",
                str(manifest),
                "--dir",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert "alternatives" in capsys.readouterr().err


def test_a_manifest_line_is_blamed_by_number(tmp_path, capsys, tiny):
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"# the grid\n0,0,{tiny}\n0 0 {tiny}\n")

    assert cli.main(["assemble", str(tmp_path / "out.jpg"), "--manifest", str(manifest)]) == 1

    error = capsys.readouterr().err
    assert f"{manifest.name}:3:" in error
    assert "expected 'x,y,path'" in error
    assert not (tmp_path / "out.jpg").exists()


def test_an_existing_output_is_protected_until_replace(tmp_path, capsys, tiny):
    out = tmp_path / "out.jpg"
    out.write_bytes(b"keep me")
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"0,0,{tiny}\n")

    assert cli.main(["assemble", str(out), "--manifest", str(manifest)]) == 1
    assert "--replace" in capsys.readouterr().err
    assert out.read_bytes() == b"keep me"


def test_a_bad_extent_is_named(tmp_path, capsys, tiny):
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"0,0,{tiny}\n")

    # argparse owns a usage error: it exits 2 rather than returning a code.
    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "assemble",
                str(tmp_path / "out.jpg"),
                "--manifest",
                str(manifest),
                "--canvas",
                "wide",
            ]
        )
    assert caught.value.code == 2
    assert "WIDTHxHEIGHT" in capsys.readouterr().err


@needs_tools
def test_one_tile_round_trips_through_the_cli(tmp_path, capsys, fixtures):
    """The CLI must produce exactly what the library produces, no re-encode."""
    source = fixtures["gray.jpg"]
    data = source.read_bytes()
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"0,0,{source}\n")
    out = tmp_path / "out.jpg"
    report = tmp_path / "report.json"

    code = cli.main(["assemble", str(out), "--manifest", str(manifest), "--report", str(report)])
    assert code == 0, capsys.readouterr().err

    written = out.read_bytes()
    assert written == multidrop.copy_codestream(data)

    payload = json.loads(report.read_text())
    image = headers.parse(data)
    assert payload["canvas"] == [image.width, image.height]
    assert payload["mcu"] == list(image.mcu_size)
    assert payload["tiles"] == 1
    assert payload["output_bytes"] == len(written)
    assert payload["overlaps"] == []
    # The CLI writes through a descriptor, so the count it reports is the count
    # that reached the file, and the equality above is what proves the streamed
    # path and the in-memory path agree byte for byte.
    assert payload["streamed"] is True


@needs_tools
def test_a_regular_grid_of_tiles_is_placed_row_by_row(tmp_path, capsys, fixtures):
    source = fixtures["gray.jpg"]
    image = headers.parse(source.read_bytes())
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    for name in ("r0c0.jpg", "r0c1.jpg"):
        (tiles / name).write_bytes(source.read_bytes())

    out = tmp_path / "out.jpg"
    code = cli.main(["assemble", str(out), "--dir", str(tiles), "--grid", "2x1", "--json"])
    assert code == 0, capsys.readouterr().err

    payload = json.loads(capsys.readouterr().out)
    assert payload["canvas"] == [2 * image.width, image.height]
    assert payload["placements"] == [
        [0, 0, image.width, image.height],
        [image.width, 0, image.width, image.height],
    ]


@pytestmark_shim
def test_named_tiles_are_placed_by_their_name(tmp_path, capsys, tiny):
    """``C_L.jpg`` names carry their own cell: column 1 is x=16, row 1 is y=16."""
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    for name in ("1_0.jpg", "0_1.jpg", "0_0.jpg", "1_1.jpg"):
        (tiles / name).write_bytes(tiny.read_bytes())

    out = tmp_path / "out.jpg"
    code = cli.main(["assemble", str(out), "--dir", str(tiles), "--grid", "2x2", "--json"])
    assert code == 0, capsys.readouterr().err

    payload = json.loads(capsys.readouterr().out)
    assert payload["canvas"] == [32, 32]
    assert payload["placements"] == [
        [0, 0, 16, 16],
        [16, 0, 16, 16],
        [0, 16, 16, 16],
        [16, 16, 16, 16],
    ]
    assert payload["overlaps"] == []


@pytestmark_shim
def test_two_names_claiming_one_cell_exit_1(tmp_path, capsys, tiny):
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    for name in ("2_3.jpg", "02_3.jpg"):
        (tiles / name).write_bytes(tiny.read_bytes())

    out = tmp_path / "out.jpg"
    assert cli.main(["assemble", str(out), "--dir", str(tiles), "--grid", "4x4"]) == 1

    assert "is claimed by" in capsys.readouterr().err
    assert not out.exists()


@pytestmark_shim
def test_a_named_cell_outside_the_grid_exit_1(tmp_path, capsys, tiny):
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    for name in ("0_0.jpg", "3_0.jpg"):
        (tiles / name).write_bytes(tiny.read_bytes())

    out = tmp_path / "out.jpg"
    assert cli.main(["assemble", str(out), "--dir", str(tiles), "--grid", "2x2"]) == 1

    error = capsys.readouterr().err
    assert "fall outside a 2x2 grid" in error
    assert "column 3, row 0" in error
    assert not out.exists()


@pytestmark_shim
def test_a_missing_cell_stays_a_hole_instead_of_shifting_the_rest(tmp_path, capsys, tiny):
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    for name in ("1_0.jpg", "0_0.jpg", "0_1.jpg"):
        (tiles / name).write_bytes(tiny.read_bytes())

    out = tmp_path / "out.jpg"
    code = cli.main(["assemble", str(out), "--dir", str(tiles), "--grid", "2x2", "--json"])
    assert code == 0, capsys.readouterr().err

    payload = json.loads(capsys.readouterr().out)
    assert payload["tiles"] == 3
    assert payload["canvas"] == [32, 32]
    assert payload["placements"] == [[0, 0, 16, 16], [16, 0, 16, 16], [0, 16, 16, 16]]


@pytestmark_shim
def test_names_that_mix_both_rules_exit_1(tmp_path, capsys, tiny):
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    for name in ("0_0.jpg", "r0c1.jpg"):
        (tiles / name).write_bytes(tiny.read_bytes())

    out = tmp_path / "out.jpg"
    assert cli.main(["assemble", str(out), "--dir", str(tiles), "--grid", "2x1"]) == 1

    assert "name every tile C_L.jpg, or none of them" in capsys.readouterr().err
    assert not out.exists()


@needs_tools
def test_an_off_grid_tile_exits_1_and_writes_nothing(tmp_path, capsys, fixtures):
    source = fixtures["gray.jpg"]
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"1,0,{source}\n")
    out = tmp_path / "out.jpg"

    assert cli.main(["assemble", str(out), "--manifest", str(manifest)]) == 1

    error = capsys.readouterr().err
    assert "not on the iMCU grid" in error
    assert "block on block" in error
    assert not out.exists()
    # The codestream is staged under a sibling name and moved into place only when
    # it is whole, so a refusal leaves no half file either.
    assert not (tmp_path / "out.jpg.multidrop.part").exists()


@needs_tools
def test_optimize_with_several_jobs_exits_1_and_writes_nothing(tmp_path, capsys, fixtures):
    source = fixtures["gray.jpg"]
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"0,0,{source}\n0,1440,{source}\n")
    out = tmp_path / "out.jpg"

    code = cli.main(
        [
            "assemble",
            str(out),
            "--manifest",
            str(manifest),
            "--canvas",
            "5760x2880",
            "--jobs",
            "2",
            "--optimize",
        ]
    )

    assert code == 1
    error = capsys.readouterr().err
    assert "--optimize optimizes Huffman tables per band" in error
    assert not out.exists()


@needs_tools
def test_a_multi_job_run_reports_its_bands(tmp_path, capsys, fixtures):
    source = fixtures["gray.jpg"]
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"0,0,{source}\n0,1440,{source}\n")
    out = tmp_path / "out.jpg"

    code = cli.main(
        [
            "assemble",
            str(out),
            "--manifest",
            str(manifest),
            "--canvas",
            "5760x2880",
            "--jobs",
            "2",
            "--json",
        ]
    )
    assert code == 0, capsys.readouterr().err

    payload = json.loads(capsys.readouterr().out)
    assert payload["jobs"] == 2
    assert payload["canvas"] == [5760, 2880]
    assert payload["restart_interval"] > 0
    assert payload["metadata"] == {"policy": "exif-xmp", "bytes": 0, "kinds": []}, (
        "the joined stream reports its metadata even when the tiles carry none"
    )
    assert payload["markers"] == payload["mcus"] // payload["restart_interval"] - 1 > 0
    assert [band["rows"] for band in payload["bands"]] == [[0, 1440], [1440, 2880]]
    assert [band["tiles"] for band in payload["bands"]] == [1, 2]
    assert out.read_bytes()[:2] == b"\xff\xd8"


def test_info_lists_the_metadata_segments(tmp_path, capsys):
    """``info`` shows what a conversion would carry, before converting anything."""
    path = tmp_path / "tagged.jpg"
    path.write_bytes(tagged_tiny_codestream())

    assert cli.main(["info", str(path)]) == 0
    printed = capsys.readouterr().out
    assert "metadata: jfif" in printed
    assert "exif" in printed and "xmp" in printed

    assert cli.main(["info", "--json", str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["kind"] for item in payload["metadata"]] == ["jfif", "exif", "xmp"]
    assert [item["marker"] for item in payload["metadata"]] == ["0xE0", "0xE1", "0xE1"]
    assert payload["metadata_bytes"] == sum(item["bytes"] + 4 for item in payload["metadata"])

    plain = tmp_path / "plain.jpg"
    plain.write_bytes(tiny_codestream())
    assert cli.main(["info", str(plain)]) == 0
    assert "metadata: none, 0 B" in capsys.readouterr().out


@pytestmark_shim
def test_the_default_run_carries_the_first_tile_s_metadata(tmp_path, capsys):
    """Only the first tile speaks, and the tags are not merged with anything."""
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    (tiles / "0_0.jpg").write_bytes(tagged_tiny_codestream())
    (tiles / "1_0.jpg").write_bytes(tiny_codestream())
    out = tmp_path / "out.jpg"
    report = tmp_path / "report.json"

    code = cli.main(
        [
            "assemble",
            str(out),
            "--dir",
            str(tiles),
            "--grid",
            "2x1",
            "--report",
            str(report),
        ]
    )
    assert code == 0, capsys.readouterr().err
    assert "metadata exif-xmp: exif+xmp" in capsys.readouterr().out

    want = without_jfif(tagged_tiny_codestream())
    assert want[0][0] == "exif" and want[1][0] == "xmp"
    payload = json.loads(report.read_text())
    assert payload["metadata"] == {
        "policy": "exif-xmp",
        "bytes": sum(len(payload_bytes) + 4 for _, payload_bytes in want),
        "kinds": ["exif", "xmp"],
    }
    assert without_jfif(out.read_bytes()) == want


@pytestmark_shim
def test_the_none_policy_writes_a_codestream_without_them(tmp_path, capsys):
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    (tiles / "0_0.jpg").write_bytes(tagged_tiny_codestream())
    (tiles / "1_0.jpg").write_bytes(tiny_codestream())
    out = tmp_path / "out.jpg"

    code = cli.main(
        [
            "assemble",
            str(out),
            "--dir",
            str(tiles),
            "--grid",
            "2x1",
            "--metadata",
            "none",
            "--json",
        ]
    )
    assert code == 0, capsys.readouterr().err

    payload = json.loads(capsys.readouterr().out)
    assert payload["metadata"] == {"policy": "none", "bytes": 0, "kinds": []}
    kinds = [s.kind for s in meta.read(out.read_bytes())]
    assert kinds == [meta.KIND_JFIF], "the encoder's own boilerplate, and nothing else"


def test_a_metadata_policy_outside_the_list_is_a_usage_error(tmp_path, capsys, tiny):
    manifest = tmp_path / "tiles.csv"
    manifest.write_text(f"0,0,{tiny}\n")

    with pytest.raises(SystemExit) as caught:
        cli.main(
            [
                "assemble",
                str(tmp_path / "out.jpg"),
                "--manifest",
                str(manifest),
                "--metadata",
                "everything",
            ]
        )
    assert caught.value.code == 2

    error = capsys.readouterr().err
    assert "invalid choice: 'everything'" in error
    assert "exif-xmp" in error


def test_the_console_script_is_declared():
    """The package must be usable as ``multidrop`` once installed."""
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text()
    assert "[project.scripts]" in pyproject
    assert 'multidrop = "multidrop.cli:main"' in pyproject
