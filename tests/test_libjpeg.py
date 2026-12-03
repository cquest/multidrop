"""Round-trip tests through libjpeg.

These need the compiled shim (``python -m multidrop.jpeg._build``) and, for the
corpus rows, the maintainer's panoramas. Without either they skip with a
message rather than fail: the pure-Python tests are the portability floor.
"""

from __future__ import annotations

import pytest

from multidrop.jpeg import headers

try:
    from multidrop.jpeg import libjpeg

    _SHIM_REASON = ""
except Exception as exc:  # pragma: no cover - the shim is optional at build time
    libjpeg = None
    _SHIM_REASON = f"the libjpeg shim is not built: {exc}"

from conftest import corpus_files, have_tools

import multidrop
import spike_a

pytestmark = pytest.mark.skipif(libjpeg is None, reason=_SHIM_REASON)

REAL_FILES = corpus_files()
needs_corpus = pytest.mark.skipif(not REAL_FILES, reason="no test corpus to read")
needs_cjpeg = pytest.mark.skipif(
    not have_tools("cjpeg", "djpeg", "jpegtran"), reason="cjpeg, djpeg and jpegtran are missing"
)


@pytest.fixture
def round_trip():
    """Encode a canvas holding a copy of the source, then compare both views.

    Both objects stay open for the comparison: a closed source is a freed
    libjpeg context, and reading it again is memory corruption, not an error.
    """

    def run(path):
        data = path.read_bytes()
        with libjpeg.CoefficientSource(data, path.name) as source:
            encoded = multidrop.copy_codestream(data)
            problems = spike_a.cross_check(path, source, headers.parse(data))
            source_plan = [
                (comp.width_in_blocks, comp.height_in_blocks) for comp in source.components
            ]
            with libjpeg.CoefficientSource(encoded, f"{path.name} (re-read)") as back:
                mismatches, detail = spike_a.compare_coefficients(back, source)
                plan = [(comp.width_in_blocks, comp.height_in_blocks) for comp in back.components]
        return {
            "encoded": encoded,
            "problems": problems,
            "mismatches": mismatches,
            "detail": detail,
            "plan": plan,
            "source_plan": source_plan,
        }

    return run


@needs_corpus
@pytest.mark.parametrize("path", REAL_FILES, ids=lambda path: path.name)
def test_the_two_views_of_a_codestream_agree(path):
    """Marker parsing and libjpeg must not disagree on one byte of structure."""
    with libjpeg.CoefficientSource(path.read_bytes(), path.name) as source:
        problems = spike_a.cross_check(path, source, headers.parse(path.read_bytes()))
    assert problems == []


@needs_corpus
@pytest.mark.parametrize("path", REAL_FILES, ids=lambda path: path.name)
def test_the_coefficient_round_trip_is_exact(path, round_trip):
    result = round_trip(path)
    assert result["problems"] == []
    assert result["mismatches"] == 0, result["detail"]
    assert result["plan"] == result["source_plan"]


@needs_corpus
def test_the_written_codestream_parses_without_libjpeg(corpus):
    """The canvas output must be a codestream our own parser agrees with."""
    path = corpus[0]
    with libjpeg.CoefficientSource(path.read_bytes(), path.name) as source:
        encoded = multidrop.copy_codestream(path.read_bytes())
        want = (source.width, source.height, source.num_components, source.mcu_size)
    image = headers.parse(encoded)
    got = (image.width, image.height, len(image.components), image.mcu_size)
    assert got == want


@needs_corpus
@pytest.mark.parametrize("path", REAL_FILES, ids=lambda path: path.name)
def test_optimize_coding_never_grows_the_codestream(path):
    data = path.read_bytes()
    standard = len(multidrop.copy_codestream(data))
    optimized = len(multidrop.copy_codestream(data, optimize_coding=True))
    assert optimized <= standard, (path.name, standard, optimized)


@needs_cjpeg
def test_generated_fixtures_round_trip(fixtures, round_trip):
    """Grayscale, restarts, 4:2:0, 4:4:4, progressive, arithmetic, in one pass."""
    assert set(fixtures) >= {"gray.jpg", "restart.jpg", "420.jpg", "444.jpg", "progressive.jpg"}
    for name, path in sorted(fixtures.items()):
        result = round_trip(path)
        assert result["problems"] == [], (name, result["problems"])
        assert result["mismatches"] == 0, (name, result["detail"])


def test_abi_probe_matches_the_2x_target():
    """The struct layout the pure-ABI bindings will have to reproduce."""
    probe = libjpeg.abi_probe()
    assert 62 <= libjpeg.jpeg_lib_version() < 90, libjpeg.jpeg_lib_version()
    assert probe["sizeof(JBLOCK)"] == 128
    assert probe["sizeof(JCOEF)"] == 2
    assert probe["sizeof(void *)"] == 8
    assert probe["sizeof(jpeg_decompress_struct)"] > 0
    for name, value in probe.items():
        assert value >= 0, name


def test_a_non_jpeg_input_is_refused_with_a_message():
    with pytest.raises(libjpeg.LibjpegError) as caught:
        libjpeg.CoefficientSource(b"PNG\r\n\x1a\n not a jpeg", "junk")
    assert "junk" in str(caught.value)


def test_a_truncated_segment_is_refused(REAL_FILES=REAL_FILES):
    """A cut inside a header segment is a refusal; a cut inside the scan is not.

    Where the header ends depends on how much metadata the file carries, so the cut
    is taken relative to the markers.  Both behaviors are pinned on purpose: libjpeg
    finishes a truncated scan by repeating its last row instead of failing, which is
    why the walker, not the decoder, has to care about a missing ``EOI``.
    """
    if not REAL_FILES:
        pytest.skip("no test corpus to truncate")
    data = REAL_FILES[0].read_bytes()
    markers = list(headers.iter_markers(data))
    segment = next(offset for marker, offset, _ in markers if marker == headers.DHT)
    scan_start = next(offset for marker, offset, _ in markers if marker == headers.SOS)
    for name, cut in (("cut-segment", segment + 8), ("cut-sos-header", scan_start + 4)):
        with (
            pytest.raises(libjpeg.LibjpegError),
            libjpeg.CoefficientSource(data[:cut], name) as source,
        ):
            source.all_coefficients(0)
    with libjpeg.CoefficientSource(data[: scan_start + 4096], "cut-scan") as source:
        assert source.all_coefficients(0).size > 0
