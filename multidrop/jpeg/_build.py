"""Build recipe for the coefficient shim.

cffi compiles ``_shim.c`` against the libjpeg development files present on the
machine, so struct layouts come from the real headers of the library we link
with.  The result is a small extension module (``multidrop.jpeg._jpegshim``)
next to this file, rebuilt whenever the shim is newer than the module.

``python -m multidrop.jpeg._build --probe`` prints what the build sees: the
compiler, the pkg-config flags, where each libjpeg header resolves, the ABI the
headers describe and the ABI the library reports.  ``build()`` runs the same
checks first and refuses to compile with a message that names the missing
header, the directories searched and the package to install.
"""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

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
int md_canvas_write_fd(md_ctx *self, int fd, const unsigned char *carry,
                       size_t carry_len);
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


HEADER_NAMES = ("jconfig.h", "jpeglib.h", "jerror.h")
ABI_DEFINES = ("JPEG_LIB_VERSION", "JPEG_LIB_VERSION_MAJOR", "LIBJPEG_TURBO_VERSION")
SONAME_ABI = {"62": 62, "7": 70, "8": 80}


def _run(
    argv: list[str], stdin: str | None = None, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, input=stdin, capture_output=True, text=True, env=env)


def include_environment(cflags: list[str]) -> dict[str, str]:
    """The environment the preprocessor needs to see what the build will see.

    Debian keeps ``jconfig.h`` in the multiarch directory and upstream clang
    does not search it, while gcc does.  Publishing the candidate directories
    on ``CPATH`` removes that difference from the diagnosis, so a probe that
    reports a reachable header matches a build that succeeds.
    """
    env = os.environ.copy()
    found = os.pathsep.join(d for d in candidate_dirs(cflags) if Path(d).is_dir())
    if found:
        current = env.get("CPATH")
        env["CPATH"] = f"{found}{os.pathsep}{current}" if current else found
    return env


def _cpp(
    cc: str, cflags: list[str], stdin: str, extra: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    """Preprocess with the build's flags and ``CPATH``, the fair comparison."""
    argv = [*cc.split(), "-E", "-x", "c", "-"] + list(cflags) + list(extra)
    return _run(argv, stdin, include_environment(cflags))


def compiler() -> str:
    """The C compiler cffi will use, the same one distutils would pick."""
    return os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"


def pkg_flags() -> tuple[list[str], list[str], str | None]:
    """Compile and link flags for the system libjpeg (classic API only).

    The version is ``None`` when pkg-config has no ``libjpeg`` entry, which is
    when the build falls back to a bare ``-ljpeg`` and finds whatever the
    compiler happens to search.
    """
    version = _run(["pkg-config", "--modversion", "libjpeg"])
    found = version.returncode == 0
    cflags = _run(["pkg-config", "--cflags", "libjpeg"])
    libs = _run(["pkg-config", "--libs", "libjpeg"])
    if cflags.returncode or libs.returncode:
        return [], ["-ljpeg"], version.stdout.strip() if found else None
    return cflags.stdout.split(), libs.stdout.split(), version.stdout.strip() if found else None


def candidate_dirs(cflags: list[str]) -> list[str]:
    """Directories worth searching for ``jconfig.h``, in the order to try them."""
    multiarch = sysconfig.get_config_var("MULTIARCH")
    roots = [argument[2:] for argument in cflags if argument.startswith("-I")]
    roots.append("/usr/include")
    if multiarch:
        # Debian and Ubuntu keep jconfig.h in the multiarch directory only, and
        # not every compiler searches it (upstream clang does not).
        roots.append(f"/usr/include/{multiarch}")
    roots.append("/usr/local/include")
    roots.extend(entry for entry in os.environ.get("CPATH", "").split(os.pathsep) if entry)
    unique: list[str] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def abi_defines(cc: str, cflags: list[str]) -> dict[str, str]:
    """The ABI macros of the ``jconfig.h`` the preprocessor would pick."""
    done = _cpp(cc, cflags, "#include <jconfig.h>\n", ("-dM",))
    if done.returncode:
        return {}
    macros: dict[str, str] = {}
    for line in done.stdout.splitlines():
        pieces = line.split()
        if len(pieces) == 3 and pieces[0] == "#define" and pieces[1] in ABI_DEFINES:
            macros[pieces[1]] = pieces[2]
    return macros


def run_time_abi(cc: str, libs: list[str]) -> tuple[str, int] | None:
    """Which libjpeg the linker picks, and the ABI its file name declares.

    The shared object name is what distros use to separate the ABIs:
    ``libjpeg.so.62`` is the v6b API, ``libjpeg.so.7`` and ``libjpeg.so.8`` are
    the v7 and v8 APIs.  Reading the name needs no extra tool and works even
    where ``jpeg_lib_version`` is not exported, which is the case for every v6b
    build -- the one we most need to recognise.
    """
    directories = [argument for argument in libs if argument.startswith("-L")]
    done = _run([*cc.split(), "-print-file-name=libjpeg.so"] + directories)
    path = done.stdout.strip()
    if not path or path == "libjpeg.so":
        return None
    try:
        resolved = Path(path).resolve()
    except OSError:
        return None
    name = resolved.name
    if "libjpeg.so." not in name:
        return None
    abi = SONAME_ABI.get(name.split("libjpeg.so.", 1)[1].split(".")[0])
    return None if abi is None else (str(resolved), abi)


@dataclass(frozen=True)
class Probe:
    """Everything the shim build depends on finding, as measured on this host."""

    cc: str
    pkg_version: str | None
    cflags: tuple[str, ...]
    libs: tuple[str, ...]
    reachable: bool
    first_error: str
    headers: tuple[tuple[str, str], ...]
    searched: tuple[str, ...]
    defines: tuple[tuple[str, str], ...]
    run_path: str
    run_abi: int | None

    @property
    def header_abi(self) -> int | None:
        for name, value in self.defines:
            if name == "JPEG_LIB_VERSION":
                return int(value)
        return None

    @property
    def missing(self) -> tuple[str, ...]:
        present = {name for name, _ in self.headers}
        return tuple(name for name in HEADER_NAMES if name not in present)

    @property
    def abi_mismatch(self) -> str:
        """A warning when the headers and the library describe different ABIs."""
        header, run = self.header_abi, self.run_abi
        if header is None or run is None or header == run:
            return ""
        return (
            f"the headers describe JPEG_LIB_VERSION {header} but this compiler links "
            f"{Path(self.run_path).name}, a JPEG_LIB_VERSION {run} library: the development "
            "package and the runtime library are not a pair, so every struct layout "
            "disagrees. Install the development package of the library being linked."
        )

    def describe(self) -> str:
        """The human-readable diagnosis, one line per fact."""
        lines = [f"compiler:   {self.cc}"]
        where = "pkg-config" if self.pkg_version else "no pkg-config entry: a bare -ljpeg"
        lines.append(f"libjpeg:    {self.pkg_version or 'unknown version'} ({where})")
        lines.append(f"cflags:     {' '.join(self.cflags) or '(none)'}")
        lines.append(f"libs:       {' '.join(self.libs) or '(none)'}")
        lines.append(f"links:      {self.run_path or 'no libjpeg.so visible to this compiler'}")
        for name, path in self.headers:
            lines.append(f"on disk:    {name} -> {path}")
        if self.missing:
            lines.append(f"missing:    {' '.join(self.missing)}")
            lines.append(f"searched:   {', '.join(self.searched)}")
        if self.defines:
            lines.append(
                "header abi: " + "  ".join(f"{name}={value}" for name, value in self.defines)
            )
        if self.run_abi is not None:
            lines.append(f"library abi: JPEG_LIB_VERSION {self.run_abi}")
        if self.abi_mismatch:
            lines.append(f"warning:    {self.abi_mismatch}")
        if not self.reachable:
            lines.append(f"compiler said: {self.first_error}")
        return "\n".join(lines)


def probe() -> Probe:
    """Measure the build environment without compiling anything."""
    cc = compiler()
    cflags, libs, version = pkg_flags()
    done = _cpp(cc, cflags, "#include <jconfig.h>\n")
    roots = candidate_dirs(cflags)
    headers = tuple(
        (name, str(Path(root) / name))
        for name in HEADER_NAMES
        for root in roots
        if (Path(root) / name).is_file()
    )
    linked = run_time_abi(cc, libs)
    return Probe(
        cc=cc,
        pkg_version=version,
        cflags=tuple(cflags),
        libs=tuple(libs),
        reachable=done.returncode == 0,
        first_error=(done.stderr.splitlines() or [""])[0][:200],
        headers=headers,
        searched=tuple(roots),
        defines=tuple(abi_defines(cc, cflags).items()),
        run_path="" if linked is None else linked[0],
        run_abi=None if linked is None else linked[1],
    )


def refusal(seen: Probe) -> str:
    """Why the build cannot start, and what to do about it."""
    return (
        "the shim cannot be compiled: this compiler cannot include <jconfig.h>.\n"
        f"{seen.describe()}\n"
        "Install the libjpeg development package (Debian libjpeg62-turbo-dev, "
        "Ubuntu libjpeg-turbo8-dev, Fedora libjpeg-turbo-devel), or point the "
        "preprocessor at the directory that holds jconfig.h, for example\n"
        f"  CPATH={' '.join(root for root in seen.searched if 'include' in root)} "
        f"{sys.executable} -m multidrop.jpeg._build"
    )


def build(verbose: bool = False) -> Path:
    """Compile the shim into the package directory and return its path.

    cffi writes ``_jpegshim.c`` and the extension module under
    ``multidrop/jpeg/``, which is exactly where ``libjpeg.py`` imports them from.
    """
    seen = probe()
    if not seen.reachable:
        raise RuntimeError(refusal(seen))
    try:
        from cffi import FFI
    except ImportError as error:  # the diagnostics above work without it
        raise RuntimeError(
            "cffi is not installed in this interpreter, so the shim cannot be generated: "
            f"python -m pip install cffi (or 'make venv').  Import error: {error}"
        ) from error
    # The candidate directories are passed explicitly: Debian installs jconfig.h
    # in /usr/include/<multiarch>, which upstream clang does not search on its own.
    includes = [str(SHIM.parent)] + [
        d for d in candidate_dirs(list(seen.cflags)) if Path(d).is_dir()
    ]
    ffi = FFI()
    ffi.cdef(CDEF)
    ffi.set_source(
        "multidrop.jpeg._jpegshim",
        SOURCE,
        include_dirs=includes,
        extra_compile_args=list(seen.cflags),
        extra_link_args=list(seen.libs),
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


def main(argv: list[str]) -> int:
    """``--probe`` prints the diagnosis and builds nothing; otherwise build."""
    if "--probe" in argv:
        print(probe().describe())
        return 0
    print(build(verbose="-v" in argv or "--verbose" in argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
