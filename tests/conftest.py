"""Shared test plumbing: project path, corpus, generated fixtures."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import paths  # noqa: E402 - needs PROJECT_ROOT on sys.path first

# One search for the corpus, shared with spike_a.py and the benches: MULTIDROP_CORPUS,
# then the repository's own test_data/, then the maintainer's external copy.  A
# checkout with neither is normal: the corpus tests skip with a message and the
# fixture recipes fall back to spike_a.seed_image().
CORPUS = paths.corpus_dir()

IMAGE_SUFFIXES = (".jpg", ".jpeg")


def have_tools(*names: str) -> bool:
    return all(shutil.which(name) for name in names)


def corpus_files() -> list[Path]:
    if not CORPUS.is_dir():
        return []
    return sorted(
        path
        for path in CORPUS.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


@pytest.fixture(scope="session")
def corpus() -> list[Path]:
    files = corpus_files()
    if not files:
        pytest.skip(f"no test corpus in {CORPUS}")
    return files


@pytest.fixture(scope="session")
def fixtures() -> dict[str, Path]:
    """Small codestreams derived from one corpus image.

    Grayscale, restart markers, 4:2:0, 4:4:4, progressive and arithmetic are
    all missing from the corpus, and the support matrix needs them. Built by
    ``spike_a.make_fixtures``, which leaves existing files alone.
    """
    if not have_tools("cjpeg", "djpeg", "jpegtran"):
        pytest.skip("cjpeg, djpeg and jpegtran are needed to build the fixtures")
    import spike_a

    # The corpus seed when it is here, a synthetic codestream of the same raster
    # when it is not: the recipes and the test geometry are then identical.
    return spike_a.make_fixtures(spike_a.seed_image())
