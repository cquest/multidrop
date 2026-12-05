"""Where a codestream's bytes come from: memory, or one file mapping per read.

A tile is read three times by one assembly — once for its headers, once for its
coefficients, once again as the write template when it is the first tile.  When
the caller hands over ``bytes``, those three reads share one resident buffer and
N tiles are resident together, which is a term of the peak nobody documented.
When the caller hands over a ``Path``, this module opens and maps the file for
one read and closes it again straight after: the tile is then bounded by its own
size rather than by the whole input, and pages the kernel does not need any more
stay reclaimable instead of turning into anonymous memory.

Mapping is not laziness about reading: libjpeg walks a whole entropy scan, so
every page of the tile is faulted in.  What the mapping buys is that those pages
are file pages, evictable, and that they are gone when the tile is done.  It
also buys the ``lseek``-free single buffer that libjpeg's own ``stdio`` source
would need its own marker parsing to reach, which is why the mapping is handed
to ``jpeg_mem_src`` and not the file.

A file that changes while it is being read is refused, not papered over: the
sizes recorded when the headers were parsed are compared to the sizes on disk,
so a half-written tile fails loudly instead of assembling into a wrong canvas.
"""

from __future__ import annotations

import mmap
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .jpeg.headers import ReadBuffer


class InputError(ValueError):
    """A tile that cannot be read: missing, unreadable, or changed mid-run."""


@contextmanager
def open_input(
    source: ReadBuffer | Path,
    name: str = "",
    *,
    expected_bytes: int | None = None,
) -> Iterator[ReadBuffer]:
    """Hand back a readable buffer for one read, and release it on the way out.

    Bytes are handed back as they are.  A ``Path`` is opened read-only and mapped
    read-only, then closed: the mapping never outlives the ``with`` block, so a
    caller that reads tiles one after another holds one tile of input at a time.
    ``expected_bytes`` is the size the file had when its headers were parsed; a
    mismatch means the tile moved under the run.
    """
    if not isinstance(source, Path):
        yield source
        return
    label = name or str(source)
    try:
        fd = os.open(source, os.O_RDONLY)
    except OSError as exc:
        raise InputError(f"{label}: cannot read the tile: {exc.strerror or exc}") from exc
    try:
        size = os.fstat(fd).st_size
        if expected_bytes is not None and size != expected_bytes:
            raise InputError(
                f"{label}: the tile file changed size during the run: {expected_bytes} B "
                f"when it was parsed, {size} B now"
            )
        if size == 0:
            # mmap has no empty mapping; the header parser reports the real problem.
            yield b""
            return
        try:
            view = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        except OSError as exc:
            raise InputError(f"{label}: cannot map the tile: {exc.strerror or exc}") from exc
        try:
            yield view
        finally:
            view.close()
    finally:
        os.close(fd)


def size_of(source: ReadBuffer | Path) -> int:
    """How many bytes this input is, without reading it."""
    if isinstance(source, Path):
        return source.stat().st_size
    return len(source)
