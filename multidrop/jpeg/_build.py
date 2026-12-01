"""Build recipe for the coefficient shim.

cffi compiles ``_shim.c`` against the libjpeg development files present on the
machine, so struct layouts come from the real headers of the library we link
with.  The result is a small extension module (``multidrop.jpeg._jpegshim``)
next to this file, rebuilt whenever the shim is newer than the module.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from cffi import FFI

HERE = Path(__file__).resolve().parent  # multidrop/jpeg/
PKG_DIR = HERE.parent  # multidrop/
PROJECT_ROOT = PKG_DIR.parent  # the project root
SHIM = HERE / "_shim.c"

CDEF = """\
typedef struct md_ctx md_ctx;

md_ctx *md_ctx_new(void);
void md_ctx_free(md_ctx *ctx);
const char *md_last_error(md_ctx *ctx);

int md_read_coeff(md_ctx *ctx, const unsigned char *buf, size_t len,
                  unsigned long long max_mem, int coef_mem,
                  unsigned long long window_bytes);

int md_jpeg_lib_version(void);
size_t md_sizeof_jblock(void);

int md_image_width(md_ctx *ctx);
int md_image_height(md_ctx *ctx);
int md_num_components(md_ctx *ctx);
int md_precision(md_ctx *ctx);
int md_progressive(md_ctx *ctx);
int md_restart_interval(md_ctx *ctx);
int md_max_h_samp(md_ctx *ctx);
int md_max_v_samp(md_ctx *ctx);
int md_color_space(md_ctx *ctx);
int md_comp(md_ctx *ctx, int ci, int *out);
int md_quant_table(md_ctx *ctx, int idx, int *out);

int md_coef_copy(md_ctx *ctx, int ci, unsigned int row, unsigned int nrows,
                 short *dst);


int md_canvas_open(md_ctx *self, unsigned int width, unsigned int height,
                   int ncomp, const int *specs, int pre_zero,
                   unsigned long long max_mem, int coef_mem,
                   unsigned long long window_bytes);
int md_canvas_comp(md_ctx *self, int ci, int *out);
int md_canvas_write_begin(md_ctx *self, md_ctx *tile, int optimize_coding,
                          unsigned long long max_mem, unsigned int restart_interval);
int md_canvas_paste(md_ctx *self, md_ctx *from, int ci,
                    unsigned int dst_row, unsigned int src_row,
                    unsigned int nrows, unsigned int dst_col,
                    unsigned int src_col, unsigned int ncols);
int md_canvas_put_rows(md_ctx *self, int ci, unsigned int dst_row,
                       unsigned int nrows, unsigned int dst_col,
                       unsigned int ncols, const short *values);
int md_canvas_zero(md_ctx *self, int ci, unsigned int dst_row,
                   unsigned int nrows, unsigned int dst_col, unsigned int ncols);
int md_canvas_write(md_ctx *self);
int md_mem_stats(md_ctx *ctx, long long *mapped, long long *released);

unsigned char *md_out_ptr(md_ctx *ctx);
size_t md_out_len(md_ctx *ctx);

void md_abi_probe(int *out);
"""

SOURCE = (SHIM).read_text()

ABI_FIELDS = [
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
]


def _jpeg_flags() -> tuple[list[str], list[str]]:
    """Compile and link flags for the system libjpeg (classic API only)."""
    try:
        cflags = subprocess.run(
            ["pkg-config", "--cflags", "libjpeg"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        libs = subprocess.run(
            ["pkg-config", "--libs", "libjpeg"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        return cflags, libs
    except (OSError, subprocess.CalledProcessError):
        return [], ["-ljpeg"]


def build(verbose: bool = False) -> Path:
    """Compile the shim into the package directory and return its path.

    cffi writes ``_jpegshim.c`` and the extension module under
    ``multidrop/jpeg/``, which is exactly where ``libjpeg.py`` imports them from.
    """
    cflags, libs = _jpeg_flags()
    ffi = FFI()
    ffi.cdef(CDEF)
    ffi.set_source(
        "multidrop.jpeg._jpegshim",
        SOURCE,
        include_dirs=[str(SHIM.parent)],
        extra_compile_args=cflags,
        extra_link_args=libs,
        libraries=["jpeg"],
    )
    # tmpdir is the project root: the dotted module name places the output.
    ffi.compile(tmpdir=str(PROJECT_ROOT), verbose=verbose)
    target = PKG_DIR / "_jpegshim.so"
    if not target.exists():
        produced = sorted((PKG_DIR / "jpeg").glob("_jpegshim*.so"))
        if not produced:
            raise RuntimeError("the shim was compiled but no extension module appeared")
        target = produced[0]
    return target


if __name__ == "__main__":
    print(build(verbose=True))
