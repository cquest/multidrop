"""Milestone F: band-parallel assembly and the splice that joins the bands.

The geometry tests need neither libjpeg nor the corpus: they are the arithmetic
that keeps every band boundary on an iMCU row and the restart interval inside a
16-bit field.

The exactness contract is the one the single pass has always had — identical
coefficients and an identical decoded frame.  It is *not* byte equality with the
single pass: a restart marker resets the DC predictor, so the first difference of
a band is encoded absolutely and a few bytes near every join differ.  What the
spliced stream must be is one conform baseline scan: one SOF at the full height,
one SOS, one DRI, and restart markers counted exactly as the scan is walked.
"""

from __future__ import annotations

import os
import subprocess

import jpegbuild
import numpy
import pytest
from conftest import have_tools

from multidrop import PlacementError, Tile, assemble
from multidrop.grid import (
    MAX_RESTART_INTERVAL,
    band_markers,
    mcus_per_row,
    pick_restart_interval,
    split_bands,
)
from multidrop.jpeg import headers, libjpeg
from multidrop.jpeg import metadata as meta
from multidrop.parallel import (
    _assemble_band,
    _Job,
    assemble_parallel,
    assemble_parallel_to,
)
from multidrop.splice import SpliceError, band_parts, splice, splice_to

needs_tools = pytest.mark.skipif(
    not have_tools("jpegtran", "djpeg", "cjpeg"), reason="libjpeg CLI tools are missing"
)

# Canvas raster and iMCU size of the four corpus panoramas: the cut arithmetic is
# pure Python, so these numbers are enough to test it without the corpus.
CORPUS_CUTS = [
    pytest.param(5760, 2880, 16, 8, id="gopromax1"),
    pytest.param(11264, 5632, 16, 16, id="instax4"),
    pytest.param(13888, 6944, 16, 16, id="qoocam3u"),
    pytest.param(13000, 6500, 8, 8, id="v6m"),
]


def ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def round_up(value: int, quantum: int) -> int:
    return ceil_div(value, quantum) * quantum


def crop(path, width: int, height: int, x: int, y: int, *, keep_metadata: bool = False) -> bytes:
    """An aligned crop: the block copy the assembler must undo.

    ``keep_metadata`` switches to ``jpegtran -copy all``, which keeps the source's Exif
    and XMP segments on that window; the band splicer must never see them (its heads have
    to stay byte-identical), so only the parent adds metadata, once.
    """
    done = subprocess.run(
        [
            "jpegtran",
            "-crop",
            f"{width}x{height}+{x}+{y}",
            "-copy",
            "all" if keep_metadata else "none",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    return done.stdout


def planes(source) -> tuple[numpy.ndarray, ...]:
    return tuple(source.all_coefficients(index) for index in range(source.num_components))


def pixel_digest(data: bytes) -> bytes:
    """md5 of the raw decoded pixels, the corpus-wide equality oracle."""
    done = subprocess.run(
        ["djpeg", "-bmp", "-nosmooth"], input=data, capture_output=True, check=True
    )
    return subprocess.run(["md5sum"], input=done.stdout, capture_output=True, check=True).stdout


def restart_markers(data: bytes) -> list[int]:
    """The RST numbers of a codestream, in the order a decoder walks them."""
    numbers = [
        marker - headers.RST0
        for marker, _, _ in headers.iter_markers(data)
        if headers.RST0 <= marker <= headers.RST7
    ]
    return numbers


# --------------------------------------------------------------------------- geometry


@pytest.mark.parametrize("width,height,mcu_w,mcu_h", CORPUS_CUTS)
@pytest.mark.parametrize("jobs", [2, 4])
def test_band_boundaries_land_on_i_mcu_rows(
    width: int, height: int, mcu_w: int, mcu_h: int, jobs: int
) -> None:
    bands = split_bands(height, mcu_h, jobs)
    assert len(bands) == jobs
    assert bands[0].y0 == 0
    assert bands[-1].bottom == height
    assert sum(band.height for band in bands) == height
    for band in bands:
        assert band.mcu_rows == ceil_div(band.height, mcu_h)
    for earlier, later in zip(bands, bands[1:], strict=False):
        assert later.y0 == earlier.bottom
        assert later.y0 % mcu_h == 0, "a boundary may not split a DCT block"


@pytest.mark.parametrize("width,height,mcu_w,mcu_h", CORPUS_CUTS)
@pytest.mark.parametrize("jobs", [2, 4])
def test_band_row_counts_are_as_equal_as_they_can_be(
    width: int, height: int, mcu_w: int, mcu_h: int, jobs: int
) -> None:
    rows = [band.mcu_rows for band in split_bands(height, mcu_h, jobs)]
    assert sum(rows) == ceil_div(height, mcu_h)
    assert max(rows) - min(rows) <= 1


def test_only_the_last_band_keeps_the_canvas_partial_i_mcu_row() -> None:
    # v6m: 6500 rows of 8 px is 813 iMCU rows, and 813 is not a multiple of 4.
    bands = split_bands(6500, 8, 4)
    assert [band.mcu_rows for band in bands] == [204, 203, 203, 203]
    assert [band.y0 for band in bands] == [0, 1632, 3256, 4880]
    assert [band.height for band in bands] == [1632, 1624, 1624, 1620]


def test_a_band_count_that_is_not_offered_is_refused() -> None:
    with pytest.raises(PlacementError, match=r"jobs must be one of \(1, 2, 4\), got 3"):
        split_bands(2880, 8, 3)


def test_a_canvas_shorter_than_the_bands_is_refused() -> None:
    with pytest.raises(PlacementError, match="fewer than 4 bands"):
        split_bands(40, 16, 4)


@pytest.mark.parametrize(
    ("width", "mcu_w", "want"),
    [
        pytest.param(5760, 16, 360, id="gopromax1"),
        pytest.param(11264, 16, 704, id="instax4"),
        pytest.param(13888, 16, 868, id="qoocam3u"),
        pytest.param(13000, 8, 1625, id="v6m"),
        pytest.param(13001, 8, 1626, id="a-partial-mcu-column-is-encoded"),
    ],
)
def test_the_mcu_row_count_matches_libjpeg(width: int, mcu_w: int, want: int) -> None:
    assert mcus_per_row(width, mcu_w) == want


@pytest.mark.parametrize("width,height,mcu_w,mcu_h", CORPUS_CUTS)
@pytest.mark.parametrize("jobs", [2, 4])
def test_the_restart_interval_divides_every_band(
    width: int, height: int, mcu_w: int, mcu_h: int, jobs: int
) -> None:
    bands = split_bands(height, mcu_h, jobs)
    interval = pick_restart_interval(width, mcu_w, bands)
    per_row = mcus_per_row(width, mcu_w)
    assert 0 < interval <= MAX_RESTART_INTERVAL
    assert interval % per_row == 0
    for band in bands:
        assert (band.mcu_rows * per_row) % interval == 0, band
    # Each band emits its own markers minus one, and every seam adds one marker.
    total = per_row * sum(band.mcu_rows for band in bands)
    own = sum(band_markers(band.mcu_rows * per_row, interval) for band in bands)
    assert own + jobs - 1 == band_markers(total, interval)


def test_a_canvas_too_wide_for_one_restart_interval_is_refused() -> None:
    width = 8 * (MAX_RESTART_INTERVAL + 1)
    with pytest.raises(PlacementError, match="past the 65535 a restart interval can count"):
        pick_restart_interval(width, 8, split_bands(256, 8, 2))


# ------------------------------------------------------------------- splice, pure Python


@needs_tools
def test_a_band_codestream_splits_into_a_head_and_a_payload(fixtures) -> None:
    path = fixtures["gray.jpg"]
    band = assemble(
        [Tile(0, 0, crop(path, 5760, 1440, 0, 0), "half")],
        canvas=(5760, 1440),
        restart_interval=64800,
    )[0]
    parts = band_parts(band)

    assert (parts.width, parts.height) == (5760, 1440)
    assert parts.scans == 1 and parts.restart_interval == 64800
    assert parts.head[:2] == b"\xff\xd8"
    assert parts.sos_at is not None and parts.dri_at is not None
    assert parts.dri_at < parts.sos_at
    assert parts.head[parts.dri_at : parts.dri_at + 2] == b"\xff\xdd"
    assert parts.payload and not parts.payload.endswith(b"\xff\xd9")


@needs_tools
def test_the_splicer_refuses_a_band_it_cannot_join(fixtures) -> None:
    path = fixtures["gray.jpg"]
    band = assemble(
        [Tile(0, 0, crop(path, 5760, 1440, 0, 0), "half")],
        canvas=(5760, 1440),
        restart_interval=64800,
    )[0]
    with pytest.raises(Exception, match="restart interval"):
        splice([band, band], canvas_height=2880, restart_interval=64801, total_mcus=259200)
    with pytest.raises(Exception, match="needs a restart interval"):
        splice([band, band], canvas_height=2880, restart_interval=0, total_mcus=259200)


@needs_tools
def test_the_streamed_join_writes_the_same_bytes(tmp_path, fixtures) -> None:
    """``splice_to`` hands the join to a descriptor piece by piece, byte for byte.

    The point of the streaming join is that the parent never holds the joined
    codestream beside the bands it came from, so the test fixes what it must not
    change: the bytes, the injected segments, and the reported count.
    """
    path = fixtures["gray.jpg"]
    bands = [
        assemble(
            [Tile(0, 0, crop(path, 5760, 1440, 0, y), f"half{index}")],
            canvas=(5760, 1440),
            restart_interval=64800,
        )[0]
        for index, y in enumerate((0, 1440))
    ]
    tags = (
        meta.Segment(meta.KIND_EXIF, 0xE1, jpegbuild.exif_app1(5760, 1440)[4:]),
        meta.Segment(meta.KIND_XMP, 0xE1, jpegbuild.xmp_app1()[4:]),
    )
    want = meta.insert(
        splice(bands, canvas_height=2880, restart_interval=64800, total_mcus=259200),
        tags,
    )

    target = tmp_path / "joined.jpg"
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        written = splice_to(
            fd,
            bands,
            canvas_height=2880,
            restart_interval=64800,
            total_mcus=259200,
            inject=meta.encode(tags),
        )
    finally:
        os.close(fd)

    assert written == len(want) == target.stat().st_size
    assert target.read_bytes() == want


@needs_tools
def test_the_streamed_join_refuses_before_writing_a_byte(tmp_path, fixtures) -> None:
    """Every check runs before the first write: a refusal leaves nothing behind."""
    path = fixtures["gray.jpg"]
    band = assemble(
        [Tile(0, 0, crop(path, 5760, 1440, 0, 0), "half")],
        canvas=(5760, 1440),
        restart_interval=64800,
    )[0]
    target = tmp_path / "refused.jpg"
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        with pytest.raises(SpliceError, match="restart interval"):
            splice_to(
                fd,
                [band, band],
                canvas_height=2880,
                restart_interval=64801,
                total_mcus=259200,
            )
    finally:
        os.close(fd)
    assert target.stat().st_size == 0


# --------------------------------------------------------------------------- end to end


def band_tiles(path, jobs: int, image) -> list[Tile]:
    """Full-width tiles cut exactly on the band boundaries of this canvas."""
    return [
        Tile(
            0,
            band.y0,
            crop(path, image.width, band.height, 0, band.y0),
            f"band{band.index}",
        )
        for band in split_bands(image.height, image.mcu_size[1], jobs)
    ]


def assert_exact(source: bytes, joined: bytes) -> None:
    """The single-pass invariant, unchanged: identical coefficients and pixels."""
    with (
        libjpeg.CoefficientSource(source, "source") as want,
        libjpeg.CoefficientSource(joined, "joined") as got,
    ):
        for index, (mine, theirs) in enumerate(zip(planes(got), planes(want), strict=True)):
            assert mine.shape == theirs.shape, index
            assert numpy.array_equal(mine, theirs), (index, int((mine != theirs).sum()))
    assert pixel_digest(joined) == pixel_digest(source)


def assert_one_conform_scan(joined: bytes, report, width: int, height: int) -> None:
    image = headers.parse(joined)
    assert (image.width, image.height) == (width, height)
    assert image.scans == 1, "a spliced stream stays one scan"
    assert not image.progressive
    assert image.restart_interval == report.restart_interval > 0
    markers = restart_markers(joined)
    assert len(markers) == report.markers == band_markers(report.mcus, report.restart_interval)
    assert markers == [count % 8 for count in range(len(markers))], "one restart counter"


@pytest.mark.parametrize("name", ["gray.jpg", "444.jpg", "420.jpg", "restart.jpg"])
@needs_tools
def test_two_bands_rebuild_the_source_exactly(fixtures, name: str) -> None:
    path = fixtures[name]
    source = path.read_bytes()
    image = headers.parse(source)
    tiles = band_tiles(path, 2, image)

    out, report = assemble_parallel(tiles, jobs=2)

    assert report.jobs == 2 and len(report.bands) == 2
    assert report.canvas == (image.width, image.height)
    assert_exact(source, out)
    assert_one_conform_scan(out, report, image.width, image.height)


@pytest.mark.parametrize("name", ["gray.jpg", "444.jpg", "420.jpg", "restart.jpg"])
@needs_tools
def test_the_streamed_join_rebuilds_the_source_exactly(tmp_path, fixtures, name: str) -> None:
    """The same join written onto a file keeps the exactness contract."""
    path = fixtures[name]
    source = path.read_bytes()
    image = headers.parse(source)
    tiles = band_tiles(path, 2, image)
    target = tmp_path / "joined.jpg"

    report = assemble_parallel_to(target, tiles, jobs=2)
    joined = target.read_bytes()

    assert report.jobs == 2 and len(report.bands) == 2
    assert report.output_bytes == len(joined)
    assert_exact(source, joined)
    assert_one_conform_scan(joined, report, image.width, image.height)


@needs_tools
def test_the_joined_output_carries_the_first_tile_s_metadata_once(fixtures) -> None:
    """The bands never see the segments, the parent tags the joined stream once.

    ``splice`` keeps band 0's head and requires the other heads to be byte-identical,
    so a band carrying Exif would make the join impossible: the metadata is read from
    the first tile by the parent and inserted after the splice.
    """
    path = fixtures["444.jpg"]
    source = path.read_bytes()
    image = headers.parse(source)
    tiles = band_tiles(path, 2, image)
    tags = (
        meta.Segment(meta.KIND_EXIF, 0xE1, jpegbuild.exif_app1(image.width, image.height)[4:]),
        meta.Segment(meta.KIND_XMP, 0xE1, jpegbuild.xmp_app1()[4:]),
    )
    first = tiles[0]
    tiles[0] = Tile(first.x, first.y, meta.insert(first.data, tags), first.name)

    out, report = assemble_parallel(tiles, jobs=2)

    assert report.metadata_policy == "exif-xmp"
    assert report.metadata_kinds == ("exif", "xmp")
    assert report.metadata_bytes == sum(segment.size for segment in tags)
    carried = [(s.kind, s.payload) for s in meta.read(out) if s.kind != meta.KIND_JFIF]
    assert carried == [(s.kind, s.payload) for s in tags], "one copy, in the source order"
    assert_exact(source, out)
    assert_one_conform_scan(out, report, image.width, image.height)

    bare, bare_report = assemble_parallel(tiles, jobs=2, metadata="none")
    assert bare_report.metadata_bytes == 0 and bare_report.metadata_kinds == ()
    assert meta.KIND_EXIF not in {s.kind for s in meta.read(bare)}


def test_an_unknown_metadata_policy_is_refused_before_the_workers_start(fixtures) -> None:
    """Same guard as ``--optimize``: nothing is spawned, nothing is parsed."""
    with pytest.raises(PlacementError, match="exif-xmp all none"):
        assemble_parallel([Tile(0, 0, b"not a jpeg", "t")], jobs=2, metadata="everything")


@pytest.mark.parametrize("backing", ["library", "file"])
@needs_tools
def test_the_worker_body_is_measurable_on_its_own(fixtures, backing: str) -> None:
    """The pool hides the worker behind a fork, which coverage.py cannot follow, so the
    same call runs here: one band, its own figures, and its bytes equal to the source's."""
    path = fixtures["gray.jpg"]
    source = path.read_bytes()
    image = headers.parse(source)
    bands = split_bands(image.height, image.mcu_size[1], 2)
    band = bands[0]
    tile = crop(path, image.width, band.height, 0, band.y0)
    job = _Job(
        tiles=(Tile(0, 0, tile, "band0"),),
        band=band,
        canvas_width=image.width,
        restart_interval=pick_restart_interval(image.width, image.mcu_size[0], bands),
        backing=backing,
        memory_window=8 << 20,
        max_mem=None,
    )

    out, report = _assemble_band(job)

    cut = headers.parse(out)
    assert (cut.width, cut.height) == (image.width, band.height)
    assert (report.index, report.y0, report.height, report.mcu_rows) == (
        band.index,
        band.y0,
        band.height,
        band.mcu_rows,
    )
    assert report.tiles == 1 and report.crossed == 0
    assert report.seconds > 0.0 and report.peak_kib > 0
    assert report.output_bytes == len(out)
    # The counters report mapped coefficient bytes, which only the file backing produces:
    # the library backing keeps its planes inside the libjpeg memory pool.
    if backing == "file":
        assert report.mapped_bytes > 0 and report.released_bytes > 0
    else:
        assert report.mapped_bytes == 0 and report.released_bytes == 0
    assert pixel_digest(out) == pixel_digest(tile), "the band is the source's rows"


@needs_tools
def test_four_bands_rebuild_the_source_exactly(fixtures) -> None:
    path = fixtures["gray.jpg"]
    source = path.read_bytes()
    image = headers.parse(source)
    tiles = band_tiles(path, 4, image)

    out, report = assemble_parallel(tiles, jobs=4)

    assert [band.tiles for band in report.bands] == [1, 1, 1, 1]
    assert_exact(source, out)
    assert_one_conform_scan(out, report, image.width, image.height)


@needs_tools
def test_a_tile_crossing_a_band_edge_is_cut_not_duplicated(fixtures) -> None:
    """Two 1440 px tiles across four 720 px bands: every band sees half a tile."""
    path = fixtures["gray.jpg"]
    source = path.read_bytes()
    image = headers.parse(source)
    tiles = [
        Tile(0, y, crop(path, image.width, 1440, 0, y), f"tile{index}")
        for index, y in enumerate((0, 1440))
    ]

    out, report = assemble_parallel(tiles, jobs=4)

    assert [band.crossed for band in report.bands] == [1, 1, 1, 1]
    assert [band.tiles for band in report.bands] == [1, 1, 1, 1]
    assert_exact(source, out)
    assert_one_conform_scan(out, report, image.width, image.height)


@needs_tools
def test_a_band_without_a_tile_is_refused(fixtures) -> None:
    """A band needs its own tables: an empty slice cannot be encoded at all."""
    path = fixtures["gray.jpg"]
    lower = crop(path, 5760, 1440, 0, 1440)

    with pytest.raises(PlacementError, match="holds no tile"):
        assemble_parallel([Tile(0, 1440, lower, "low")], jobs=2, canvas=(5760, 2880))


@needs_tools
def test_optimize_coding_is_refused_before_the_workers_start(fixtures) -> None:
    path = fixtures["gray.jpg"]
    tile = Tile(0, 0, crop(path, 5760, 1440, 0, 0), "half")

    with pytest.raises(PlacementError, match="one table set"):
        assemble_parallel([tile], jobs=2, optimize_coding=True, canvas=(5760, 1440))


@needs_tools
def test_the_corpus_grid_of_v6m_assembles_in_four_bands(corpus) -> None:
    """The 8x4 tile grid of the pixel-exact panorama, rebuilt in four bands.

    Its tile rows (1632 px) and band rows (1632, 1624, 1624, 1620) do not
    coincide, so tiles cross band edges and are cut at them: the crossing count
    is what proves the clip path, and exactness is what proves it cut nothing.
    """
    path = next(p for p in corpus if p.name == "v6m.jpg")
    source = path.read_bytes()
    image = headers.parse(source)
    mcu_w, mcu_h = image.mcu_size
    tile_w = round_up(ceil_div(image.width, 8), mcu_w)
    tile_h = round_up(ceil_div(image.height, 4), mcu_h)
    tiles = [
        Tile(
            x * tile_w,
            y * tile_h,
            crop(
                path,
                min(tile_w, image.width - x * tile_w),
                min(tile_h, image.height - y * tile_h),
                x * tile_w,
                y * tile_h,
            ),
            f"r{y}c{x}",
        )
        for y in range(4)
        for x in range(8)
    ]

    out, report = assemble_parallel(tiles, jobs=4)

    assert report.canvas == (image.width, image.height)
    assert sum(band.crossed for band in report.bands) > 0, "the cut must cross tile rows"
    assert_exact(source, out)
    assert_one_conform_scan(out, report, image.width, image.height)


@needs_tools
def test_band_workers_read_their_tiles_from_disk(fixtures, tmp_path) -> None:
    """A band travels to its worker as placements and file names, not as tile bytes.

    The job that crosses the process boundary is a list of ``Tile`` objects, so with
    paths in it the parent never holds the tiles and each worker maps what it pastes,
    one at a time.  The joined codestream is the same bytes either way, which is what
    makes the memory claim safe to make: the copy does not depend on where the
    coefficients came from.
    """
    path = fixtures["444.jpg"]
    image = headers.parse(path.read_bytes())
    tiles = band_tiles(path, 2, image)

    on_disk = []
    for index, tile in enumerate(tiles):
        tile_path = tmp_path / f"band{index}.jpg"
        tile_path.write_bytes(tile.data)
        on_disk.append(Tile(tile.x, tile.y, tile_path, tile_path.name))

    from_bytes, first = assemble_parallel(tiles, jobs=2)
    from_paths, second = assemble_parallel(on_disk, jobs=2)

    assert from_paths == from_bytes, "a path is the same codestream as its bytes"
    assert second.input_tile_bytes == max(len(tile.data) for tile in tiles)
    assert second.source_bytes == first.source_bytes == sum(len(tile.data) for tile in tiles)
    assert_exact(path.read_bytes(), from_paths)
    assert_one_conform_scan(from_paths, second, image.width, image.height)
