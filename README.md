# multidrop

[![AI:W WRITE](https://img.shields.io/badge/AI-WRITE-grey?style=flat&logoSize=auto&labelColor=13171f)](https://0rwx.com)
![license: WTFPL](https://img.shields.io/badge/license-WTFPL-green)
![python: 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![CI](https://github.com/cquest/multidrop/actions/workflows/ci.yml/badge.svg)](https://github.com/cquest/multidrop/actions/workflows/ci.yml)


**Lossless rebuild of one JPEG codestream from many JPEG codestreams** — the inverse of a
multi-crop — by stitching **DCT coefficients**, never pixels: no requantization, no second
colour transform, no chroma resampling.  The tiles' coefficients are copied verbatim, so the
canvas decodes to exactly what the source decoded to.

*This project has been mostly coded using OpenCode an Qwen3.8-flash-next*

## Guarantees

* **Exact**: 0 coefficients differing from the source, and a decoded frame identical to its
  digest to digest.
* **Conformant output**: one ordinary baseline sequential codestream — one `SOF0`, one scan —
  decodable by `djpeg`, `jpegtran` and GDAL with no container involved.
* **Metadata kept**: the Exif and XMP blocks of the first tile are carried onto the output.
* **No silent repair**: a tile that is not on the iMCU grid is refused together with its two
  nearest aligned placements, and is never moved.

## Measured

32 `jpegtran -crop` tiles of a corpus panorama (8x4 grid), reassembled in one pass:

| file | tile | crop (jpegtran) | assemble | coefdiff | bytes |
|---|---|---|---|---|---|
| `gopromax1.JPG` | 720x720 | 3.36 s | **0.27 s** | 0 | 3588220 → 3853600 |
| `qoocam3u.jpg` | 1744x1744 | 15.5 s | **0.93 s** | 0 | 17911562 → 18030627 |
| `v6m.jpg` | 1632x1632 | 19.2 s | **1.37 s** | 0 | 15099035 → 15094946 |

Peak RSS in the same runs: 109 / 406 / 605 MiB against 63 / 275 / 483 MiB of canvas
coefficients.  The growth on `gopromax1.JPG` is the crop stage, not the copy: that file is
coded with optimized Huffman tables, `jpegtran -crop` replaces them with the standard tables
in every window (+10 % of payload), and the assembler reproduces the tiles' tables faithfully.
Assembling those same tiles with `--optimize` gives 3523892 bytes, 1.8 % below the source.
`--jobs 2|4` assembles horizontal bands in parallel and joins them with
restart markers: on `v6m.jpg` the assembly drops from 3.01 s to **1.16 s** at 4 bands, still
with 0 coefficients differing.  Full single-pass versus 2- and 4-band figures are in AGENTS.md.
Tiles given as file paths rather than as bytes stay on disk: each tile is mapped for one read and
released at the end of it, whatever number of reads the copy takes.

Measured in a clean process that keeps its own output on the 32-tile `v6m.jpg` grid (483 MiB
of canvas coefficients, the same 16 948 551 bytes out either way), the peak is

| tiles given as | `--backing file --window 8` | `--backing library` |
|---|---|---|
| `bytes` | 145 MiB | 597 MiB |
| `Path` | **129 MiB** | **581 MiB** |


## Build and run

The coefficient shim is built on the machine that runs it: cffi in API mode generates C from
`multidrop/jpeg/_shim.c` (which `#include`s `_memmgr.c`) and the C compiler links that against
the **host libjpeg**, so the struct layouts come from the real headers of the library we call.

Both libjpeg ABIs are supported: the v6b API (`JPEG_LIB_VERSION 62`, what Debian installs as
`libjpeg62-turbo-dev`) and the v7/v8 API (70 or 80, as on Ubuntu and Fedora).  `_shim.c` carries
the field and prototype differences between them.  The build also passes the directories
distros actually keep the headers in — pkg-config's, `/usr/include`, `/usr/include/<multiarch>`
and `/usr/local/include` — because `jconfig.h` is a multiarch file on Debian and upstream clang
does not search that directory on its own.  When even those miss it, the build stops before
compiling and names the directories, the compiler's own error and the package to install.

| prerequisite | why | Debian/Ubuntu | Fedora/RHEL |
|---|---|---|---|
| C compiler | cffi emits C, `cc` turns it into the extension module | `build-essential` | `gcc` |
| libjpeg development files | `jpeglib.h`, `jconfig.h` and the `libjpeg` pkg-config entry | Debian `libjpeg62-turbo-dev`, Ubuntu `libjpeg-turbo8-dev` | `libjpeg-turbo-devel` |
| `pkg-config` | finds those two; without it the build falls back to a bare `-ljpeg` | `pkg-config` | `pkgconf` |
| Python headers | `Python.h` for the extension — uv-managed CPython ships them, a distro Python does not | `python3-dev` | `python3-devel` |
| libjpeg command-line tools | `jpegtran`, `djpeg`, `cjpeg`: the corpus round trips in `tests/` and `bench_cli.py` need them | `libjpeg-turbo-progs` | `libjpeg-turbo-utils` |
| GDAL (optional) | `gdalinfo`, a cross-check of the output, never a runtime dependency | `gdal-bin` | `gdal` |

```sh
uv venv .venv && uv pip install cffi numpy pytest pytest-cov ruff
pkg-config --modversion libjpeg                  # 2.1.5 on this host, JPEG_LIB_VERSION 80
.venv/bin/python -m multidrop.jpeg._build        # -> multidrop/jpeg/_jpegshim*.so
.venv/bin/python -m pytest -q                    # 189 tests, corpus-dependent ones skip
.venv/bin/python -m pytest -q --cov              # 86.6 % branch coverage, floor 80 %
```

`Makefile` wraps those steps: `make venv`, `make shim`, `make test`, `make coverage`,
`make lint`, `make bench`, and `make probe` — the same measurements `build()` takes before
compiling (`python -m multidrop.jpeg._build --probe`, which runs even before cffi is
installed): the compiler, the pkg-config flags, the libjpeg the compiler links, where each
header is, and the ABI of the headers next to the ABI of the library.  Run it first whenever
a compile fails on `jconfig.h` or dies with an undefined symbol.  `make deps` lists the system
packages of the table above.

Coverage is the Python side only: the coefficient copy itself lives in `_shim.c` and
`_memmgr.c`, and those are measured by the corpus round trips, not by coverage.py.
`make coverage` enforces the floor: `--cov-fail-under=80`, overridable with `FLOOR=…`.

Nothing rebuilds the shim by itself.  Until the module exists every libjpeg call fails with
`the libjpeg shim is not built; run "python -m multidrop.jpeg._build" first`, and after editing
`_shim.c` or `_memmgr.c` the rebuild must be forced, because cffi does not see the `#include`:

```sh
make rebuild
# the same, by hand:
rm -f multidrop/jpeg/_jpegshim.c multidrop/jpeg/_jpegshim*.so
.venv/bin/python -m multidrop.jpeg._build
```

A libjpeg installed outside the default prefix needs `PKG_CONFIG_PATH` to its `.pc` file, or
`CFLAGS` and `LDFLAGS` for the fallback path.

## Command line

One console script, `multidrop` (also `python -m multidrop.cli`).  It is the only part of the
project that prints; the library only logs.

```sh
multidrop info v6m.jpg --grid 8x4          # structure, iMCU grid, metadata, cost of one canvas
multidrop assemble out.jpg --dir tiles --grid 8x4 --backing file --window 8
multidrop assemble out.jpg --manifest tiles.csv --optimize --report run.json
multidrop assemble out.jpg --dir tiles --grid 8x4 --metadata all
multidrop assemble out.jpg --dir tiles --grid 8x4 --jobs 4 --backing file --window 8
```

Tiles come either from a directory of same-sized tiles (`--dir` plus `--grid`, default
`8x4`) or from a manifest of `x,y,path` lines, read in painter order: a later tile wins
where two overlap.  In the directory form a name of the shape `C_L.jpg` — column `C`, row
`L` — carries the position of its own tile, so `7_2.jpg` lands in column 7 of the third tile
row, and the tiles are taken row first then column whatever the order of the names.  The
numbers are read as integers, which makes `07_2.jpg` the same cell as `7_2.jpg`; two names
on one cell, a cell outside `--grid`, and a directory that mixes both naming rules are all
refusals.  A cell with no tile stays a hole, zero-filled.  A refusal exits 1 naming the
constraint that failed and writes nothing.  `--json` and `--report FILE` give the run
report: canvas, iMCU, placements, overlaps, byte counts, `input_tile_bytes` (the largest tile),
mapped and released coefficient bytes, peak RSS.

`--jobs 2` or `--jobs 4` assembles that many horizontal bands in their own processes and joins
their entropy payloads into one scan whose joins carry `RSTn` markers.  Coefficients and
decoded frame stay identical; the entropy bytes near a seam do not, because a restart re-bases
the DC predictor.  `--jobs` refuses `--optimize`, which would build one Huffman
table set per band.  `--jobs 1`, the default, is the untouched single pass, byte-identical.

`--metadata POLICY` decides what the output says about itself.  The coefficient path writes
pixels and tables only — the tiles' `APPn` and `COM` segments are invisible to it — so they are
carried separately: `exif-xmp` (the default) takes the Exif and XMP blocks of the **first** tile
in painter order, `all` takes every `APPn` and `COM` segment that tile has, `none` writes a bare
codestream.  Payloads are copied verbatim and never merged: N tiles carrying N different Exif
blocks is a decision about the scene, not about the coefficients, so the first tile speaks and
the others are silent.  The segments land right after `SOI`, outside the entropy write, which is
why carrying them changes no byte of the scan, and in the `--jobs` path it is the parent that
tags the joined stream once — the bands themselves stay metadata-free so the splicer can still
demand identical heads.  The source's JFIF `APP0` is never copied, because
`jpeg_write_coefficients` emits its own (and its own `APP14` Adobe when the tile carries the
Adobe transform): two `APP0` segments in one file is not a thing we produce.  When the first
tile's Exif declares a raster other than the canvas, the run warns and converts anyway.  Note
for whoever cuts the tiles: plain `jpegtran -crop` drops Exif and XMP (`-copy none` and the
default both drop them), so a cut that must keep them needs `jpegtran -copy all`.

Tiles are read from disk one at a time, never all at once.  The CLI hands the library a
`Path`, and `inputs.open_input()` opens, maps read-only and closes that file again at the end
of **each** read — headers, the first tile's segments, the canvas opener, the paste, the write
template.  What the run costs of input is therefore the largest tile, not the sum of them
(`input … MiB in N tile(s), largest … MiB` in the report).  A tile file whose size changed
since its headers were read is refused before anything is written.

The codestream leaves the same way, in one direction only: the encoder's destination is a
descriptor and one 16 KiB buffer, so its bytes reach the file as the encoder makes them and the
output never becomes a second resident copy.  The CLI writes `<output>.multidrop.part` and moves
that name onto the requested one only when the codestream is whole, so a refusal — or a write
error, which reports the `errno`, a full disk says so — leaves no half file where an image was
expected.  Measured in a clean process on that same 32-tile `v6m.jpg` grid, tiles as paths,
`backing="file"` and an 8 MiB window, the same 16 948 551 bytes out either way:

| where the codestream goes | single pass | `jobs=4`, parent process |
|---|---|---|
| returned as `bytes` (the library API) | 129 MiB | 103 MiB |
| written to a descriptor | **98 MiB** | **64 MiB** |

The single-pass difference is the output term twice removed: the library's own memory destination
held the whole scan, and the old path copied it once more before returning it — 31 MiB for a
16 948 551-byte codestream.  End to end through the CLI on the same grid,
`--backing file --window 8`, the same change took the run from 132 MiB to 101 MiB at the same
1.6 s.
