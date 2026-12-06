"""The only module in the project that talks to libjpeg.

It binds the classic libjpeg API (``jpeg_read_coefficients`` /
``jpeg_write_coefficients``) through a small compiled shim, never the TurboJPEG
API: ``libturbojpeg`` statically embeds the engine, exports no ``jpeg_*`` symbol
at all, and has no coefficient access (libjpeg-turbo issue #771).
"""

from __future__ import annotations

import contextlib
import mmap
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from .headers import ReadBuffer

try:  # pragma: no cover - built by multidrop.jpeg._build
    from . import _jpegshim as _shim
except ImportError as exc:  # pragma: no cover
    _shim = None
    _SHIM_IMPORT_ERROR: ImportError | None = exc
else:
    _SHIM_IMPORT_ERROR = None

ABI_FIELDS = (
    "sizeof(jpeg_decompress_struct)",
    "offsetof(decompress, mem)",
    "offsetof(decompress, err)",
    "offsetof(decompress, image_width)",
    "offsetof(decompress, image_height)",
    "offsetof(decompress, num_components)",
    "offsetof(decompress, comp_info)",
    "offsetof(decompress, quant_tbl_ptrs)",
    "offsetof(decompress, progressive_mode)",
    "offsetof(decompress, restart_interval)",
    "sizeof(jpeg_component_info)",
    "offsetof(component_info, component_index)",
    "offsetof(component_info, h_samp_factor)",
    "offsetof(component_info, v_samp_factor)",
    "offsetof(component_info, quant_tbl_no)",
    "offsetof(component_info, width_in_blocks)",
    "offsetof(component_info, height_in_blocks)",
    "sizeof(JQUANT_TBL)",
    "offsetof(JQUANT_TBL, quantval)",
    "sizeof(JBLOCK)",
    "sizeof(JCOEF)",
    "opaque jvirt_barray_control (not public)",
    "sizeof(void *)",
    "sizeof(unsigned int)",
    "sizeof(boolean)",
)


class LibjpegError(RuntimeError):
    """A libjpeg call failed, or the library is not the one we were built for."""


@dataclass(frozen=True)
class Component:
    index: int
    h_sampling: int
    v_sampling: int
    quant_tbl_no: int
    width_in_blocks: int
    height_in_blocks: int

    @property
    def mcu_blocks(self) -> tuple[int, int]:
        return self.h_sampling, self.v_sampling


def _load_shim():
    if _shim is not None:
        return _shim
    raise LibjpegError(
        'the libjpeg shim is not built; run "python -m multidrop.jpeg._build" first'
    ) from _SHIM_IMPORT_ERROR


def ffi():
    return _load_shim().ffi


def lib():
    return _load_shim().lib


def jpeg_lib_version() -> int:
    """``JPEG_LIB_VERSION`` of the library the shim was compiled against."""
    return int(lib().md_jpeg_lib_version())


def abi_probe() -> dict[str, int]:
    """Sizes and offsets of the libjpeg structures, as the compiler saw them.

    A pure-ABI cdef of these structs has to reproduce them; ``cross_check`` in
    the tests turns a wrong layout into a failure instead of corrupted memory.
    """
    values = lib().md_abi_probe
    out = ffi().new("int[25]")
    values(out)
    return {name: int(out[i]) for i, name in enumerate(ABI_FIELDS)}


#: How a coefficient store is backed.  ``library`` is libjpeg's own allocator,
#: which keeps every plane resident (this build has no virtual-array backing
#: store).  ``file`` maps the planes over a temporary file, so pages the library
#: stops touching can be dropped from the page cache; ``memory`` maps them
#: anonymously, which trims resident memory without the disk traffic.
BACKINGS: dict[str, int] = {"library": 0, "file": 1, "memory": 2}


def backing_code(backing: str) -> int:
    """The shim's code for a backing name, or a clear ``ValueError``."""
    try:
        return BACKINGS[backing]
    except KeyError:
        raise ValueError(f"backing must be one of {sorted(BACKINGS)}, got {backing!r}") from None


class CoefficientSource:
    """One codestream, held as coefficient arrays, without pixel decoding."""

    def __init__(
        self,
        data: ReadBuffer,
        name: str = "<memory>",
        *,
        max_mem: int | None = None,
        backing: str = "library",
        window_bytes: int | None = None,
    ) -> None:
        self._lib = lib()
        self._ffi = ffi()
        self.name = name
        self._ctx = self._lib.md_ctx_new()
        if self._ctx == self._ffi.NULL:
            raise LibjpegError("could not allocate a libjpeg context")
        self._closed = False
        # Two shapes of input, one buffer for libjpeg.  cffi maps ``bytes`` straight
        # onto the ``unsigned char *`` argument; a read-only file mapping needs
        # ``from_buffer``, which is the only way through and is refused for bytes
        # because they are read-only.  The cdata keeps the mapping alive, and so does
        # ``self._data``, which is what holds the tile's pages for this read.
        buffer = self._ffi.from_buffer(data) if isinstance(data, mmap.mmap) else data
        code = self._lib.md_read_coeff(
            self._ctx,
            buffer,
            len(data),
            max_mem or 0,
            backing_code(backing),
            window_bytes or 0,
        )
        if code != 0:
            message = self._ffi.string(self._lib.md_last_error(self._ctx)).decode(
                "utf-8", "replace"
            )
            self.close()
            raise LibjpegError(f"{name}: {message}")
        self._data = data
        self._components = tuple(self._read_components())
        self._check_jblock_layout()

    # -- construction helpers ------------------------------------------------

    def _read_components(self) -> Iterator[Component]:
        out = self._ffi.new("int[6]")
        for index in range(self._lib.md_num_components(self._ctx)):
            if self._lib.md_comp(self._ctx, index, out) != 0:
                raise LibjpegError(f"{self.name}: cannot read component {index}")
            yield Component(
                index=index,
                h_sampling=out[1],
                v_sampling=out[2],
                quant_tbl_no=out[3],
                width_in_blocks=out[4],
                height_in_blocks=out[5],
            )

    def _check_jblock_layout(self) -> None:
        size = int(self._lib.md_sizeof_jblock())
        if size != 64 * numpy.int16().itemsize:
            raise LibjpegError(
                f"{self.name}: JBLOCK is {size} bytes, expected "
                f"{64 * numpy.int16().itemsize} for 64 16-bit coefficients"
            )

    # -- structure -----------------------------------------------------------

    @property
    def width(self) -> int:
        return int(self._lib.md_image_width(self._ctx))

    @property
    def height(self) -> int:
        return int(self._lib.md_image_height(self._ctx))

    @property
    def num_components(self) -> int:
        return int(self._lib.md_num_components(self._ctx))

    @property
    def precision(self) -> int:
        return int(self._lib.md_precision(self._ctx))

    @property
    def progressive(self) -> bool:
        return bool(self._lib.md_progressive(self._ctx))

    @property
    def arithmetic(self) -> bool:
        # Not exposed by the shim yet: progressive and arithmetic scans both
        # reach the same coefficient arrays, the difference is scan coding.
        return False

    @property
    def restart_interval(self) -> int:
        return int(self._lib.md_restart_interval(self._ctx))

    @property
    def max_h_samp(self) -> int:
        return int(self._lib.md_max_h_samp(self._ctx))

    @property
    def max_v_samp(self) -> int:
        return int(self._lib.md_max_v_samp(self._ctx))

    @property
    def color_space(self) -> int:
        return int(self._lib.md_color_space(self._ctx))

    @property
    def components(self) -> tuple[Component, ...]:
        return self._components

    @property
    def mcu_size(self) -> tuple[int, int]:
        return 8 * self.max_h_samp, 8 * self.max_v_samp

    def quant_table(self, index: int) -> tuple[int, ...] | None:
        out = self._ffi.new("int[64]")
        code = self._lib.md_quant_table(self._ctx, index, out)
        if code == 1:
            return None
        if code != 0:
            raise LibjpegError(f"{self.name}: cannot read quantization table {index}")
        return tuple(int(out[i]) for i in range(64))

    def quant_tables(self) -> dict[int, tuple[int, ...]]:
        return {
            index: table for index in range(4) if (table := self.quant_table(index)) is not None
        }

    # -- coefficients --------------------------------------------------------

    def row_group_size(self, component: int) -> int:
        return self._components[component].v_sampling

    def coefficient_rows(self, component: int, row: int, nrows: int) -> numpy.ndarray:
        """Coefficient rows ``[row, row + nrows)`` as ``(nrows, blocks, 64)``.

        Windows stay within one iMCU row of the component, the granularity the
        virtual array manager of libjpeg hands out.
        """
        comp = self._components[component]
        if nrows > comp.v_sampling or row % comp.v_sampling:
            # Not fatal, but it defeats the bounded-memory layout; callers that
            # need whole planes go through iter_coefficients instead.
            pass
        if row < 0 or row + nrows > comp.height_in_blocks:
            raise IndexError(
                f"{self.name}: rows {row}..{row + nrows} outside component "
                f"{component} ({comp.height_in_blocks} block rows)"
            )
        plane = numpy.empty((nrows, comp.width_in_blocks, 64), dtype=numpy.int16)
        pointer = self._ffi.cast("short *", plane.ctypes.data)
        code = self._lib.md_coef_copy(self._ctx, component, row, nrows, pointer)
        if code != 0:
            raise LibjpegError(
                f"{self.name}: cannot access coefficient rows of component "
                f"{component} at row {row} (code {code})"
            )
        return plane

    def iter_coefficients(self, component: int) -> Iterator[numpy.ndarray]:
        """Walk a component's coefficient rows in increasing iMCU-row order."""
        comp = self._components[component]
        row = 0
        while row < comp.height_in_blocks:
            nrows = min(comp.v_sampling, comp.height_in_blocks - row)
            yield self.coefficient_rows(component, row, nrows)
            row += nrows

    def all_coefficients(self, component: int) -> numpy.ndarray:
        comp = self._components[component]
        plane = numpy.empty((comp.height_in_blocks, comp.width_in_blocks, 64), dtype=numpy.int16)
        row = 0
        for block in self.iter_coefficients(component):
            plane[row : row + block.shape[0]] = block
            row += block.shape[0]
        return plane

    def _raise(self, what: str) -> None:
        message = self._ffi.string(self._lib.md_last_error(self._ctx)).decode("utf-8", "replace")
        raise LibjpegError(f"{self.name}: {what}: {message}" if message else f"{self.name}: {what}")

    def mem_stats(self) -> tuple[int, int] | None:
        """Bytes mapped and bytes released by our memory manager, if any.

        ``None`` means the object uses libjpeg's own allocator, which reports
        nothing: its planes are plain malloc'ed and stay resident.
        """
        mapped = self._ffi.new("long long *")
        released = self._ffi.new("long long *")
        if self._lib.md_mem_stats(self._ctx, mapped, released) != 0:
            return None
        return (int(mapped[0]), int(released[0]))

    # -- lifetime ------------------------------------------------------------

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        self._lib.md_ctx_free(self._ctx)
        self._ctx = self._ffi.NULL

    def __enter__(self) -> CoefficientSource:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        with contextlib.suppress(Exception):
            self.close()


@dataclass(frozen=True)
class CanvasComponent:
    """One component of a canvas: sampling and the block grid it implies."""

    h_sampling: int
    v_sampling: int
    quant_tbl_no: int
    width_in_blocks: int
    height_in_blocks: int

    @property
    def mcu_blocks(self) -> tuple[int, int]:
        return (8 * self.h_sampling, 8 * self.v_sampling)


class Canvas:
    """The destination coefficient store of the image being assembled.

    The canvas is sized from the output raster, never from a tile: the encoder
    derives its own block grid inside ``jpeg_write_coefficients`` and refuses
    nothing, so a canvas sized from a tile would silently encode the wrong
    geometry.  ``md_canvas_write`` checks the two grids agree.
    """

    def __init__(
        self,
        template: CoefficientSource,
        width: int,
        height: int,
        *,
        pre_zero: bool = True,
        max_mem: int | None = None,
        backing: str = "library",
        window_bytes: int | None = None,
    ) -> None:
        """Open a canvas whose sampling and quant ids come from ``template``."""
        self._lib = lib()
        self._ffi = ffi()
        self.name = f"canvas {width}x{height}"
        self._width = width
        self._height = height
        self._ctx = self._lib.md_ctx_new()
        if self._ctx == self._ffi.NULL:
            raise LibjpegError("could not allocate a libjpeg context")
        self._closed = False
        specs: list[int] = []
        for comp in template.components:
            specs += [comp.h_sampling, comp.v_sampling, comp.quant_tbl_no]
        self._quant_ids = tuple(specs[2::3])
        buffer = self._ffi.new("int[]", specs)
        code = self._lib.md_canvas_open(
            self._ctx,
            width,
            height,
            len(specs) // 3,
            buffer,
            1 if pre_zero else 0,
            max_mem or 0,
            backing_code(backing),
            window_bytes or 0,
        )
        if code != 0:
            self.close()
            self._raise(f"cannot open the canvas (code {code})")
        self._components = tuple(self._read_components())

    def _read_components(self) -> Iterator[CanvasComponent]:
        out = self._ffi.new("int[8]")
        for index, quant_id in enumerate(self._quant_ids):
            if self._lib.md_canvas_comp(self._ctx, index, out) != 0:
                raise LibjpegError(f"{self.name}: cannot read component {index}")
            yield CanvasComponent(
                h_sampling=int(out[2]),
                v_sampling=int(out[3]),
                quant_tbl_no=quant_id,
                width_in_blocks=int(out[4]),
                height_in_blocks=int(out[5]),
            )

    # -- geometry ------------------------------------------------------------

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def components(self) -> tuple[CanvasComponent, ...]:
        return self._components

    @property
    def mcu_size(self) -> tuple[int, int]:
        return (
            8 * max(comp.h_sampling for comp in self._components),
            8 * max(comp.v_sampling for comp in self._components),
        )

    # -- filling -------------------------------------------------------------

    def paste(
        self,
        tile: CoefficientSource,
        component: int,
        *,
        dst_row: int,
        src_row: int = 0,
        nrows: int,
        dst_col: int = 0,
        src_col: int = 0,
        ncols: int,
    ) -> None:
        """Copy a window of blocks from ``tile`` into the canvas."""
        code = self._lib.md_canvas_paste(
            self._ctx,
            tile._ctx,
            component,
            dst_row,
            src_row,
            nrows,
            dst_col,
            src_col,
            ncols,
        )
        if code != 0:
            self._raise(
                f"cannot paste component {component} rows {dst_row}..{dst_row + nrows} "
                f"(code {code})"
            )

    def put_rows(
        self,
        component: int,
        *,
        dst_row: int,
        nrows: int,
        dst_col: int,
        ncols: int,
        plane: numpy.ndarray,
    ) -> None:
        """Write ``(nrows, ncols, 64)`` int16 coefficients into the canvas."""
        plane = numpy.ascontiguousarray(plane)
        pointer = self._ffi.cast("short *", plane.ctypes.data)
        code = self._lib.md_canvas_put_rows(
            self._ctx, component, dst_row, nrows, dst_col, ncols, pointer
        )
        if code != 0:
            self._raise(
                f"cannot write component {component} rows {dst_row}..{dst_row + nrows} "
                f"(code {code})"
            )

    def zero(
        self, component: int, *, dst_row: int, nrows: int, dst_col: int = 0, ncols: int
    ) -> None:
        """Zero a window: the part of an edge tile the source does not cover."""
        code = self._lib.md_canvas_zero(self._ctx, component, dst_row, nrows, dst_col, ncols)
        if code != 0:
            self._raise(
                f"cannot zero component {component} rows {dst_row}..{dst_row + nrows} (code {code})"
            )

    # -- writing -------------------------------------------------------------

    def write(
        self,
        template: CoefficientSource,
        *,
        optimize_coding: bool = False,
        restart_interval: int = 0,
    ) -> bytes:
        """Encode the canvas as one codestream, taking tables from ``template``.

        ``restart_interval`` is the DRI value in MCUs: the encoder then flushes
        and writes ``RSTn`` every so many MCUs, which is what makes a band
        boundary a legal restart point.  Zero means one scan with no reset.
        """
        code = self._lib.md_canvas_write_begin(
            self._ctx,
            template._ctx,
            1 if optimize_coding else 0,
            0,
            restart_interval,
        )
        if code != 0:
            self._raise(f"cannot start the destination image (code {code})")
        if self._lib.md_canvas_write(self._ctx) != 0:
            self._raise("cannot finish the destination image")
        size = int(self._lib.md_out_len(self._ctx))
        return bytes(self._ffi.buffer(self._lib.md_out_ptr(self._ctx), size))

    def write_to(
        self,
        fd: int,
        template: CoefficientSource,
        *,
        optimize_coding: bool = False,
        restart_interval: int = 0,
        inject: bytes = b"",
    ) -> int:
        """Encode the canvas straight onto ``fd`` and return the byte count.

        The codestream is written as the encoder produces it, so nothing of it
        stays in memory: the peak of the write is one output buffer, not the
        file.  ``inject`` is carried bytes to place right after ``SOI`` — the
        APP and COM segments of the first tile — and may be empty.
        """
        code = self._lib.md_canvas_write_begin(
            self._ctx,
            template._ctx,
            1 if optimize_coding else 0,
            0,
            restart_interval,
        )
        if code != 0:
            self._raise(f"cannot start the destination image (code {code})")
        carry = self._ffi.new("unsigned char[]", inject) if inject else self._ffi.NULL
        code = self._lib.md_canvas_write_fd(self._ctx, fd, carry, len(inject))
        if code != 0:
            self._raise(f"cannot write the destination image (code {code})")
        return int(self._lib.md_out_len(self._ctx))

    def _raise(self, what: str) -> None:
        message = self._ffi.string(self._lib.md_last_error(self._ctx)).decode("utf-8", "replace")
        raise LibjpegError(f"{self.name}: {what}: {message}" if message else f"{self.name}: {what}")

    def mem_stats(self) -> tuple[int, int] | None:
        """Bytes mapped and bytes released by our memory manager, if any.

        ``None`` means the object uses libjpeg's own allocator, which reports
        nothing: its planes are plain malloc'ed and stay resident.
        """
        mapped = self._ffi.new("long long *")
        released = self._ffi.new("long long *")
        if self._lib.md_mem_stats(self._ctx, mapped, released) != 0:
            return None
        return (int(mapped[0]), int(released[0]))

    # -- lifetime ------------------------------------------------------------

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lib.md_ctx_free(self._ctx)

    def __enter__(self) -> Canvas:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        with contextlib.suppress(Exception):
            self.close()
