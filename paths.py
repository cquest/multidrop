"""Where the test inputs live: one search shared by the suite, the spikes and the benches.

The corpus of reference panoramas is not part of the package.  It may sit in the
repository (`test_data/`) or outside it; a checkout that has neither is a normal
case, not an error - the suite then skips the corpus tests with an explicit message
and the fixture recipes fall back to `spike_a.seed_image()`.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

EXTERNAL_CORPUS = "/home/llm/projects/panocog/test-data"
DEFAULT_FIXTURES = "/tmp/opencode/multidrop-fixtures"


def corpus_dir() -> Path:
    """The corpus directory, in priority order.

    1. `MULTIDROP_CORPUS`, always respected, including when it points at a
       missing directory - that is how CI asks for the corpus-free run.
    2. `test_data/` inside the repository, so a checkout is self-contained.
    3. The maintainer's external copy.
    """
    override = os.environ.get("MULTIDROP_CORPUS")
    if override:
        return Path(override)
    in_repo = PROJECT_ROOT / "test_data"
    return in_repo if in_repo.is_dir() else Path(EXTERNAL_CORPUS)


def fixtures_dir() -> Path:
    """Scratch directory for the generated fixtures (gray, restarts, 4:2:0, ...)."""
    return Path(os.environ.get("MULTIDROP_FIXTURES", DEFAULT_FIXTURES))
