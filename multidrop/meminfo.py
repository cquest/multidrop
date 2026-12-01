"""Where a process really stands, read from ``/proc``."""

from __future__ import annotations

from pathlib import Path


def peak_rss_kib() -> int:
    """High-water mark of this process, from ``/proc/self/status``.

    Linux only, which is where the memory measurements of this project were
    made; it reports 0 elsewhere rather than failing a conversion.
    """
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:  # pragma: no cover - non-Linux
        return 0
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    return 0
