# AGENTS.md — multidrop

## Mission
Rebuild **one JPEG codestream** out of many JPEG codestreams — the inverse of a
multi-crop — by stitching **DCT coefficients**. No requantization, no second colour
transform, no chroma resampling, no pixel decode in the copy path: the MCU blocks of
the tiles are copied verbatim, so the assembled image decodes to exactly what the
source decoded to.

Target content: equirectangular panoramas cut into tiles (`jpegtran -crop` windows, or
any other block-aligned producer) that must be glued back into one image.

Standalone library

## Non-negotiable invariants
1. **Coefficient-exact output.** A tile that is a verbatim crop of a source,
   reassembled, must give back the source's coefficients everywhere (0 differing
   coefficients) and an identical `djpeg -bmp -nosmooth` digest.
2. **No whole-image pixel decode in the copy path.** Bounded memory is a design goal;
   see the memory model below for what is actually achieved today.
3. **Refuse rather than approximate.** An input that cannot be expressed as a block
   copy is rejected before a byte is written, with a message naming the constraint and
   the nearest option that would work.
4. **English only** for everything generated in the repository: code, docstrings,
   comments, CLI help, error messages, logs, docs, commit messages.

## The mechanism
* **Header analysis first, in pure Python** (`jpeg/headers.py`): SOI, APPn (opaque),
  DQT, SOF0/1/2, DHT, SOS, RSTn, EOI. Component count, sampling, precision, process,
  restart interval, quant tables. Everything decidable without libjpeg is decided
  there: geometry, compatibility, placement.
* **Coefficient access** through `jpeg_read_coefficients()` /
  `jpeg_write_coefficients()`, bound in `jpeg/_shim.c` (cffi API mode). Never the
  TurboJPEG/TJAPI layer — it has no coefficient access. All cffi calls live in
  `jpeg/libjpeg.py`.
* **The canvas is its own object** sized from the **output raster**, never from a tile:
  `jpeg_copy_critical_parameters()` copies sampling but **not** `width_in_blocks`;
  `initial_setup()` derives the grid from `jpeg_width`/`jpeg_height` (transcode skips
  `jpeg_calc_jpeg_dimensions`), so **both** pairs must be set. Sizing from a tile once
  produced `request_virt_barray(blocksperrow = 0)` and a SIGFPE inside `jmemmgr`.
  `md_canvas_write()` re-checks the encoder's derived grid against the canvas grid and
  refuses the output on mismatch. ADR 001.
* **Pasting walks one iMCU row group at a time, in increasing row order** — the
  `transupp.c:do_drop()` pattern. A virtual array is a sliding window: jumping
  backwards is what makes a hand-windowed destination array fail with
  `Bogus virtual array access`. `access_virt_barray` always runs on the canvas object,
  never on the encoder.
* **Placement rules** (ADR 003): a tile may start **only** on a multiple of the iMCU
  (`8*h_samp` x `8*v_samp`) — blocks must land on blocks. Positions are arbitrary
  `(x, y, jpeg)` in painter order; holes are legal (canvas allocated zero-initialized,
  holes decode to mid-grey); overlaps are legal, the later tile wins, and each overlap
  is reported. Off-grid is **always refused**, naming both nearest aligned offsets:
  there is no placement option and nothing moves a tile on the caller's behalf —
  `snap` was implemented and removed, because relocating a tile silently changes what
  the output shows. No policy re-encodes an off-grid band either: that would break
  coefficient exactness in the covered region, so off-grid input is refused or fixed
  by the caller.
* **Compatibility is checked by value**: component count, precision, per-component
  sampling, then quantization tables themselves (identical tables numbered differently
  are accepted; different tables refused — copying across tables *is* requantization,
  measured max |Δ| 9). Also verified: libjpeg's block grid is not smaller than what the
  tile's own headers claim (`_check_block_grid`), which catches truncated streams.
* **Metadata is carried, never written** (`jpeg/metadata.py`, pure Python): the
  coefficient path emits no `APPn`/`COM` of its own, so the Exif and XMP blocks of the
  **first tile** in painter order are re-emitted verbatim, right after `SOI`.  Policies
  `exif-xmp` (default), `all`, `none`; they never copy the tile's JFIF `APP0`, because
  `jpeg_write_coefficients` emits its own (and its own `APP14` Adobe when the tile
  carries the Adobe transform).  Insertion happens outside the entropy write, so the
  scan bytes do not change, and in the band-parallel path the bands stay metadata-free
  — `splice` demands byte-identical heads — while the parent tags the joined stream
  once.  ADR 006.

## Input support matrix
* Accepted: baseline sequential (SOF0), 8-bit, 1 or 3 components, gray/4:4:4/4:2:2/
  4:2:0/irregular h2v2+h1v1, restart markers, **progressive and arithmetic sources**
  (they come back baseline Huffman with identical coefficients — keeping the process
  would mean setting `progressive_mode`/`arith_code` plus a scan script: an open
  decision, not a default), dimensions that are not iMCU multiples, several quant
  tables or one shared by all components.
* Refused with a clear message, before libjpeg is touched: lossless (SOF3) and
  differential frames, 12-bit precision, non-JPEG input, truncated streams.

## Corpus and fixtures
* Real panoramas: four files, 5760x2880 to 13888x6944, `gopromax1.JPG` 4:2:2 + MPO +
  Exif thumbnail, `instax4.jpg` 4:2:0 with one shared quant table, `qoocam3u.jpg`
  irregular h2v2+h1v1, `v6m.jpg` 4:4:4 and a real partial MCU row.  `paths.corpus_dir()`
  resolves them in this order: `MULTIDROP_CORPUS`, then `test_data/` in the repository.
* Synthetic streams: `tests/jpegbuild.py` builds codestreams from raw segments
  (`frame(marker, width, height, precision, specs)`, `quant_table`, `huff_table`,
  `scan_start`, `codestream`, `restart_entropy`) — that is how the lossless,
  differential and 12-bit refusals are tested. `spike_a.py` also generates fixtures with
  `cjpeg`/`jpegtran` into `/tmp/opencode/multidrop-fixtures`.
* The crop helpers of `tests/test_assemble.py` and `tests/test_parallel.py` cut with
  `jpegtran -copy none` by default and take `keep_metadata=True` on the tile that has to
  carry the Exif and XMP blocks: plain `jpegtran -crop` drops them, so a metadata test must
  ask for them explicitly.  Measured on a 2880x2880 window of `gopromax1.JPG`: `-copy all`
  1 908 347 B (keeps `APP0`, XMP 1733 B, Exif 61 027 B, `APP2` ICC, `APP6`, `COM`), default
  1 844 233 B (`APP0` + `COM` only), `-copy icc` 1 844 267 B, `-copy none` 1 844 087 B.
* Builder traps already paid for: a marker is `0xFF` + code; the segment length field
  counts itself; entropy data may legitimately contain RSTn, `0xFF00` fills and `0xFF`
  padding.

## Memory model (what is true, measured)
* **What bounds memory is the order of operations**: `assemble()` opens one tile,
  pastes it, closes it, then opens the next. Peak = canvas + one tile of coefficients,
  plus whatever of the input the caller keeps resident (next bullet). Measured on the
  worst corpus case, `v6m.jpg` in halves: 483 MiB canvas + 242 MiB tile → **808 MiB**
  peak, versus **1007 MiB** when both tiles stay open.
* **The input is a third term, and it is bounded too.** `Tile.data` is either the
  codestream as `bytes` or the `Path` of the file holding it. A path is opened by
  `inputs.open_input()` for one read and closed at the end of that read — headers,
  the first tile's APP segments, the canvas opener, the paste, the write template —
  so N tiles on disk add one tile to the peak, not N tiles of memory. Measured on the
  32-tile grid of `v6m.jpg` (16.2 MiB of tiles, same 16 948 551 bytes out either way):
  file backing with an 8 MiB window **145 MiB with bytes, 129 MiB with paths**; library
  manager **597 MiB with bytes, 581 MiB with paths**. Mapping is not laziness — libjpeg
  walks the whole scan, so every page of a tile faults — what it buys is eviction: an
  unmapped tile leaves no anonymous memory behind, and what was read stays reclaimable
  page cache. A tile file whose size changed since its headers were read is refused
  before a byte of the canvas is written. The pair was measured on that grid in a clean
  process holding its own output (the 590/127 MiB figures above come from the CLI run,
  which writes it to a file instead). ADR 007.
* **The output codestream is no longer a term of the peak.** `md_canvas_write_fd()` installs a
  destination manager over `write(2)` with one 16 KiB buffer, so the encoder's bytes leave as
  they are produced; `jpeg_mem_dest` used to keep the whole codestream resident, and the shim
  copied it a second time before the compressor went away. Measured through the CLI on that same
  32-tile grid with `--backing file --window 8`: **101 MiB** against **132 MiB** with the memory
  destination — the 31 MiB is the 16 948 551-byte output twice — at the same 1.6 s and byte for
  byte the same file. `assemble()` still returns `bytes`, because that is the oracle the equality
  tests compare against; `assemble_to()` is the streamed call and `splice_to()` its join
  counterpart. ADR 008.
* **`mem->max_memory_to_use` does NOT bound memory on this library.** The distribution
  build of libjpeg-turbo has no virtual-array backing store: `jmemnobs.c` answers
  `jopen_backing_store()` with `ERREXIT("Backing store not supported")` (libtiff's
  `TIFF_JPEG_MAX_MEMORY_TO_USE` gotcha is the same wall). A cap below the planes is an
  error, not a paging trade: one 15 MB 1x1 codestream reads fine uncapped (507 MiB of
  planes), an 8 MiB cap makes the same read fail. `max_mem` stays exposed and that
  failure is a test.
* The field is a **signed `long`** (libjpeg-turbo issue #735), so the shim takes an
  `unsigned long long`, refuses values above `LONG_MAX` with its own error, then
  narrows.
* The canvas used to be one full image of coefficients, which capped the gain. Milestone C
  replaced the library's manager with a complete one of our own, `jpeg/_memmgr.c`: the
  coefficient virtual arrays are file-backed `mmap`s, released behind a sweep frontier
  with page-aligned `madvise(MADV_DONTNEED)`. The bound is now the `backing=` and
  `memory_window=` parameters of `assemble()`, with the manager's counters exposed as
  `Report.mapped_bytes` and `Report.released_bytes`. Measured on the 32-tile grid of
  `v6m.jpg`: 483 MiB of canvas coefficients, peak 590 MiB through the library manager,
  127 MiB through ours with an 8 MiB window, byte-identical output. ADR 002 and ADR 004.

## ABI facts this build assumes
`JPEG_LIB_VERSION 80`, `sizeof(jpeg_decompress_struct) 656`,
`sizeof(jpeg_component_info) 96`, `sizeof(JBLOCK) 128`, `sizeof(JCOEF) 2`,
`sizeof(void *) 8`. `struct jpeg_memory_mgr` is public in `jpeglib.h`
(`request_virt_barray` / `access_virt_barray` reachable, no `jpegint.h` needed);
`struct jvirt_barray_control` is opaque and never sized.
`tests/test_libjpeg.py::test_abi_probe_matches_the_2x_target` pins these numbers, so a
future compiler-free ABI binding has to reproduce them.

## Public API (as it stands)
```python
from multidrop import Tile, assemble, copy_codestream, Report, PlacementError, Rect

out, report = assemble(
    [Tile(x=0, y=0, data=left, name="left"), Tile(x=2880, y=0, data=right)],
    canvas=None,  # else (width, height); default = bbox of placements
    background="zero",
    optimize_coding=False,
    max_mem=None,  # per-object mem->max_memory_to_use
    backing="library",  # "library" | "file" | "memory"
    memory_window=None,  # resident rows to keep when backing is file-backed
    restart_interval=0,  # MCUs per reset; 0 lets assemble() choose it for several jobs
    clip_overhang=False,  # let a band cut a tile that straddles its edge
    metadata="exif-xmp",  # "exif-xmp" | "all" | "none": APP/COM of the first tile
)
```
`assemble_parallel(tiles, jobs=2|4, ...)` is the band-parallel path: it cuts the canvas into
`jobs` horizontal bands, assembles one per process, and joins their entropy payloads into one
scan with restart markers; it returns a `ParallelReport` with `restart_interval`, `mcus`,
`markers` and per-band `seconds`, `peak_rss_kib`, `crossed`.  ADR 005.
A `Tile` carries its codestream as `bytes` or as the `Path` of the file holding it: a path is
mapped for one read at a time and released again, which is what keeps the input out of the peak.
`Report` carries `canvas`, `mcu`, `placements`, `overlaps`, `source_bytes`,
`input_tile_bytes`, `output_bytes`, `metadata_policy`/`metadata_bytes`/`metadata_kinds`, and for
a file-backed run `mapped_bytes`/`released_bytes` from the memory manager.

```python
report = assemble_to("out.jpg", tiles, ...)          # or an open fd, or Path
report = assemble_parallel_to("out.jpg", tiles, jobs=4)
written = splice_to(fd, band_codestreams, canvas_height=..., restart_interval=...,
                     total_mcus=..., inject=segments_bytes)
```

Those three are the streamed forms: the codestream is written as the encoder makes it (or as
the join walks the band payloads), so only the report comes back, `output_bytes` counts bytes
that reached the descriptor, and a large output costs 16 KiB of memory instead of its own size.
The bytes are identical to what `assemble()` and `assemble_parallel()` return — the destination
is the only difference, and the tests hold both paths to that. ADR 008.  Layers:
`jpeg/headers.py`, `jpeg/metadata.py` and `inputs.py` (pure Python) → `jpeg/libjpeg.py`
(`CoefficientSource`, `Canvas`, `LibjpegError`, `abi_probe`) → `grid.py` (pure-Python
rect→block math: `blocks_for`, `plan_paste`, `nearest_aligned`,
`fit_inside`, `unaligned_message`) → `assemble.py` (spec pass, compatibility,
placement, paste, write) → `cli.py` (argparse front end, the only place that prints),
whose `--dir` discovery is fed by `naming.py` (pure-Python tile names `C_L.jpg`: column,
row, painter order, no libjpeg).
Only `jpeg/libjpeg.py`, `_shim.c` and `_memmgr.c` may touch libjpeg.

## Repository layout
```
pyproject.toml            AGENTS.md  README.md  Makefile
paths.py                  corpus and fixture directories, one search shared by
                          tests/, spike_a.py and the benches
.github/workflows/        ci.yml: ruff, an Ubuntu matrix on the v7/v8 ABI,
                          a debian:trixie job on the v6b ABI
LICENCE.txt               WTFPL v2, verbatim
docs/decisions/           001-one-canvas-sized-from-the-output-raster.md
                          002-memory-cap-versus-order-of-operations.md
                          003-placement-policies.md
                          004-file-backed-coefficient-memory.md
                          005-band-parallel-assembly.md
                          006-metadata-from-the-first-tile.md
                          007-input-window-mapped-tiles.md
                          008-streamed-output-destination.md
multidrop/
  __init__.py  grid.py  inputs.py  assemble.py  parallel.py  splice.py  meminfo.py
  naming.py  cli.py
  jpeg/  headers.py  metadata.py  libjpeg.py  _shim.c  _memmgr.c  _build.py  (_jpegshim*.so, generated)
tests/   conftest.py  jpegbuild.py  test_headers.py  test_inputs.py  test_libjpeg.py
         test_assemble.py  test_cli.py  test_metadata.py  test_parallel.py
         test_naming.py  test_build.py
spike_a.py              milestone A harness: cross-check, round trip, sizes, RSS
bench_b.py              milestone B harness: crop a corpus file, reassemble, verify
                        (takes --backing and --window)
bench_cli.py            benchmark through the unmodified CLI: jpegtran -crop grid,
                        `multidrop assemble` in a child process, then verification
```

## Tooling and style
* Python >= 3.11, flat package `multidrop/`, `uv`, single `pyproject.toml`.
* Runtime deps: `cffi`, `numpy`. Dev: `pytest`, `pytest-cov`, `ruff`. Host toolchain used as an oracle:
  `jpegtran`, `djpeg`, `cjpeg`.
* System prerequisites for the shim build: a C compiler, the libjpeg development files
  (`jpeglib.h`, `jconfig.h`) and `pkg-config`.  Debian
  `build-essential libjpeg62-turbo-dev pkg-config python3-dev libjpeg-turbo-programs`;
  Ubuntu `build-essential libjpeg-turbo8-dev pkg-config python3-dev libjpeg-turbo-programs`;
  Fedora/RHEL `gcc libjpeg-turbo-devel pkgconf python3-devel libjpeg-turbo-utils`.
  `pkg-config --modversion libjpeg` names what the build will link; without `pkg-config` the
  build falls back to a bare `-ljpeg`, so an out-of-prefix libjpeg needs `PKG_CONFIG_PATH` or
  `CFLAGS`/`LDFLAGS`.
* Two build traps, both handled inside `_build.py` and printed by `make probe`
  (= `python -m multidrop.jpeg._build --probe`, which works before cffi is installed).
  `jconfig.h` can sit in a multiarch directory (`/usr/include/x86_64-linux-gnu`) that
  upstream clang does not search while gcc does: `build()` hands the pkg-config
  directories, `/usr/include`, the multiarch directory and `/usr/local/include` to cffi as
  explicit `-I`, and when even those do not hold the header it refuses with that list, the
  compiler's own error, and a `CPATH=` recipe.  The **libjpeg ABI differs between
  distributions**: Debian builds the v6b API (`JPEG_LIB_VERSION 62`), Ubuntu and Fedora the
  v7/v8 API (70 or 80).  The v6b headers hide `min_DCT_h_scaled_size`,
  `min_DCT_v_scaled_size`, `jpeg_width`, `jpeg_height`, and hide the
  `jpeg_mem_src`/`jpeg_mem_dest` prototypes too.  Never use those unguarded: go through
  `md_min_DCT_is_flat()`, `md_set_jpeg_dims()` and the declarations at the top of `_shim.c`.
  The probe prints `header abi` and `library abi` side by side, because a development
  package and a runtime library of different series disagree on every struct layout.
* Ruff (line length 100, `E,F,I,UP,B,SIM`), `ruff format`. mypy strict configured.
* Coverage: `make coverage` (`pytest --cov`; configuration in `pyproject.toml`, branch
  coverage of `multidrop/` only — the coefficient copy itself is C, measured by the corpus
  round trips, not by coverage.py).  Baseline measured: **86.6 %** over 189 tests (the first
  such run surfaced the dead `grid.uncovered()` helper, whose removal accounts for two of the
  points).
  `parallel = true` only keeps data files apart: coverage.py cannot follow the forked band
  workers, and its `concurrency = ["multiprocessing"]` option is unusable here because the
  patch re-imports numpy in the parent (`cannot load module more than once per process`), so
  `parallel._assemble_band` is covered by a direct in-process call in `tests/test_parallel.py`.
* CI (`.github/workflows/ci.yml`, on pushes to `main` and pull requests): `lint` (ruff); a
  matrix of Ubuntu 22.04/24.04 × Python 3.11/3.13 running `make probe` then
  `make coverage COV=--cov-report=xml` — the v7/v8 libjpeg ABI, `coverage.xml` kept as an
  artifact, no external coverage service, floor `--cov-fail-under=80`; and a `debian:trixie`
  container job on the **v6b ABI** (`libjpeg62-turbo-dev`), which is the only runtime check of
  the compatibility layer at the top of `_shim.c` (until that job has run, treat the layer as
  compile-checked only).  The corpus **is** committed (`test_data/`, four panoramas, 48 MB),
  so every job runs the full suite: measured **189 passed, 86.6 %** in 127 s.  When no
  panorama is present the suite seeds its fixtures with `spike_a.seed_image()` — a gradient
  with one hard edge, encoded at the corpus raster size — and the 19 corpus-dependent tests
  skip: measured **161 passed, 19 skipped, 86.1 %** in 17 s, the configuration
  `MULTIDROP_CORPUS=/nonexistent` reproduces.
  `paths.corpus_dir()` (root module, shared by the suite, `spike_a.py` and the benches) resolves
  the corpus: `MULTIDROP_CORPUS`, then `test_data/` in the repository, then the maintainer's
  external copy; `MULTIDROP_FIXTURES` relocates the generated fixtures.
* Rebuild the shim after editing `_shim.c` **or `_memmgr.c`** (the shim `#include`s the latter,
  which cffi does not track): `make rebuild`, or by hand delete `multidrop/jpeg/_jpegshim.c` and
  `_jpegshim*.so`, then `.venv/bin/python -m multidrop.jpeg._build`. A silent build
  failure shows up as an undefined symbol at import time, so check the build output.
* Commands:
  ```sh
  make shim                                      # build the shim (cffi is incremental)
  make probe                                     # what the build links, and where the headers are
  .venv/bin/python -m multidrop.jpeg._build
  .venv/bin/python -m pytest -q
  make coverage                                  # branch coverage of the Python side
  env MULTIDROP_CORPUS=/nonexistent make coverage  # the CI configuration, corpus tests skip
  .venv/bin/python -u spike_a.py --optimize      # milestone A campaign
  .venv/bin/python bench_b.py <file> --grid 8x4  # milestone B campaign
  .venv/bin/python bench_cli.py --grid 8x4 --optimize  # CLI benchmark, all four files
  .venv/bin/python bench_cli.py --reuse --jobs 1 --jobs 2 --jobs 4  # band-parallel sweep
  ```
* Keep the grid math pure-Python and separable so libjpeg can be faked in tests; keep
  the header walker independent of libjpeg too.

## Measured results so far

Milestone F, the same 8x4 grids through `multidrop assemble --jobs`, same tiles
(`--reuse`), `--backing file --window 8`, one process per band.  `wall` is the CLI
assembly, `work` the sum of the band times, `peak` the highest worker RSS, `cuts` the
tiles a band boundary split, `coeff` the coefficients differing from the source:

| file | planes | wall 1 / 2 / 4 bands | speedup | peak 1 / 2 / 4 | interval, markers at 4 | work at 4 | cuts | coeff |
|---|---|---|---|---|---|---|---|---|
| `gopromax1.JPG` | 63 MiB | 0.84 / 0.85 / **0.52 s** | 1.62× | 84 / 52 / 51 MiB | 32400, 3 | 0.46 s | 0 | 0 |
| `instax4.jpg` | 242 MiB | 1.91 / 1.59 / **1.23 s** | 1.55× | 112 / 106 / 101 MiB | 61952, 3 | 1.78 s | 0 | 0 |
| `qoocam3u.jpg` | 275 MiB | 2.24 / 1.37 / **1.18 s** | 1.90× | 133 / 142 / 136 MiB | 868, 433 | 1.98 s | 16 | 0 |
| `v6m.jpg` | 483 MiB | 3.01 / 2.32 / **1.16 s** | 2.60× | 129 / 122 / 125 MiB | 1625, 812 | 2.26 s | 32 | 0 |

Every row reproduced the source's decoded frame digest with zero differing samples outside
the seam band.  The gain grows with the canvas: a quarter-canvas band stays inside its own
window, which is why 483 MiB goes from 3.01 s to 1.16 s.  `work` always exceeds `wall`, so
the workers really overlap; the speedup is not 4× because the splice, the process start and
the page-cache warm-up stay serial.  Bands are not free: on `qoocam3u.jpg` the tile rows are
109 iMCU rows while the bands are 109/109/108/108, so 16 tiles straddle a boundary and are
decoded once per band — the band times then sum to 1.98 s against the 2.24 s a single pass
needed, and the wall time still drops to 1.18 s because the bands overlap.  Cutting tiles on
their own row boundaries would remove that double decode; it is a caller-side grid choice, not
a mechanism change.  The `gopromax1.JPG` and `qoocam3u.jpg` rows were re-measured after the
corpus files were refreshed (the new `gopromax1.JPG` is 3.59 MB, carries restart markers and
is coded with optimized Huffman tables); `instax4.jpg` and `v6m.jpg` are unchanged files.
ADR 005.

That `peak` column is the highest *worker* RSS, so it predates ADR 008: what the streamed
destination removed is the parent's copy of the codestream, which that column never counted.
Re-measured at the library level on the `v6m.jpg` grid (paths, `backing="file"`, 8 MiB window),
the parent process of a 4-band join peaks at **64 MiB** where the same join returned as `bytes`
peaked at 103 MiB.

## Milestones
| Milestone | Content | Gate |
|---|---|---|
| **A — done** | pure-Python header walker; cffi API-mode shim; `jpeg_read_coefficients` → canvas → `jpeg_write_coefficients`; ABI probe | 10 codestreams (4 corpus + gray, restart, 4:2:0, 4:4:4, progressive, arithmetic): 0 coefficient differences, `djpeg` digest equal, tables reproduced |
| **B — done** | canvas object sized from the output raster; `md_canvas_paste` row-group windows; `grid.py` placement math; `assemble()` for N tiles with staged open/paste/close; refusal of lossless/differential/12-bit | two halves rebuild the source exactly; 32-tile 8x4 grid, 0 differing coefficients, inside the time budget; off-grid refused naming both candidates; peak = canvas + one tile (808 vs 1007 MiB) |
| **C — done** | complete custom `jpeg_memory_mgr` (`jpeg/_memmgr.c`): coefficient virtual arrays are file-backed `mmap`s (`mkstemp` + `ftruncate` + `MAP_SHARED` + immediate `unlink`), released behind a sweep frontier with page-aligned `madvise(MADV_DONTNEED)`; `backing=`/`memory_window=` on `assemble()`; `Report.mapped_bytes`/`released_bytes` | met: 32-tile assembly of `v6m.jpg` peaks at 127 MiB against 483 MiB of canvas coefficients (library manager: 590 MiB), output byte-identical, 0 coefficient differences; halves 144 MiB vs 808 MiB |
| **E1 — done** | CLI (`multidrop/cli.py`, argparse, the only module that prints): `info` and `assemble`; tiles from a `x,y,path` manifest (painter order, line-numbered errors, relative paths resolved against the manifest) or a `--dir` + `--grid` directory; every `assemble()` option mirrored (`--canvas`, `--backing`, `--window`, `--optimize`, `--replace`); `--json` and `--report FILE`; `[project.scripts]` entry | met: 18 CLI tests in `tests/test_cli.py`; the CLI's bytes equal the library API's on the same tiles; a refusal exits 1 naming the constraint and leaves no output file; `--replace` guards an existing output |
| E | process preservation for progressive/arithmetic sources (scan script), packaging (vendored libjpeg-turbo), 200 MP+ benchmark | no regression in exactness; one 200 MP panorama assembled with a bounded peak, faster than chained `jpegtran -drop` |
| **F — done** | band-parallel assembly: `split_bands()` on whole iMCU rows, one band per process (`ProcessPoolExecutor`), `restart_interval` through the shim, `splice.py` byte surgery (patch the `SOF0` height, keep one header, one `RSTn` per seam, one global marker counter), `assemble_parallel()`, `--jobs {1,2,4}` | met: 0 differing coefficients and an identical `djpeg` frame on every 2- and 4-band run; the joined stream is one conform baseline scan (one `SOF0` at full height, `DRI`, `total_MCUs // interval - 1` cycling markers) that `jpegtran -copy none` re-encodes to the single-pass bytes and GDAL opens; v6m 3.01 s → 1.16 s at 4 bands, gopromax1 peak 83 → 45 MiB; byte equality with the single pass is **not** the contract, because a restart re-bases the DC predictor (ADR 005) |
| **G — done** | input window: `Tile.data` accepts `bytes` or the `Path` of the tile file; `inputs.open_input()` maps a path for one read (headers, first tile's `APP` segments, canvas opener, paste, write template) and closes it at the end of that read; the size read with the headers is re-checked on every later open; `Report.input_tile_bytes`; the CLI hands paths to the library | met: the same tiles as bytes and as paths produce **identical output bytes** (single pass and `--jobs 2`); a mapping counter proves no two tiles are ever mapped at once (6 reads for two tiles, peak 1, all closed); the 32-tile `v6m.jpg` grid peaks at **129 MiB against 145 MiB** with the file backing (581 against 597 MiB through the library manager) for the same 16 948 551 bytes out (ADR 007) |
| **H — done** | streamed output destination: `md_dest_mgr` in `jpeg/_shim.c` (own `jpeg_destination_mgr` over `write(2)`, one 16 KiB buffer, `EINTR` retried, `errno` reported through `JERR_FILE_WRITE`), `md_canvas_write_fd` / `md_canvas_emit` shared with the memory path, `Canvas.write_to(..., inject=…)`, `assemble_to()`, `assemble_parallel_to()`, `splice_to(fd, …)` walking the band payloads with one `RSTn` counter, the CLI staging `<output>.multidrop.part` before `Path.replace` | met: streamed and in-memory bytes **identical** (single pass, `--jobs 4`, with and without carried Exif/XMP); 32-tile `v6m.jpg` peak **132 → 101 MiB** through the CLI single pass, and at the library level **129 → 98 MiB** single pass and **103 → 64 MiB** for the parent at `jobs=4`, same md5 (`c0609f1ef73d8d71508580904cf003f5` memory path, `1be90132f8123dcf65f0c6fd653ad200` join); a sub-buffer codestream (a 64x64 crop) closes out correctly, so the `EOI` belongs to `jpeg_finish_compress`; a refusal leaves neither the output nor the staging name (ADR 008) |

## Open questions, do not silently decide
* Keep the entropy process of a progressive/arithmetic source, or always emit baseline
  Huffman? Currently always baseline; coefficients identical, entropy rewritten.
* `optimize_coding` on the assembled output: smaller streams, different Huffman tables
  than the source. Default off.
* When should `backing="file"` be the default instead of `"library"`? Measured on the
  corpus: 3 to 4.7 times lower peak RSS from 242 MiB of canvas upwards, about 20 %
  slower, and one scratch file per open object. The threshold is a decision, not a fact.

## Definition of done for the current scope
* `assemble()` proves coefficient equality everywhere for: components (1, 3) x
  sampling (h1v1, h2v1+h1v1, h2v2+h1v1, h2v2+h1v2) x dimensions (iMCU multiple, ±1) x
  restart markers (none, present), tiles produced by `jpegtran -crop` and by
  `jpegbuild`.
* Placement tests: aligned accepted; off-grid refused with both candidates named and
  never moved; overlaps reported and resolved in painter
  order **where the two tiles actually disagree**; uncovered canvas regions decode to
  zero coefficients, never to leftover data.
* Memory tests: the cap failure is asserted, and a clean-process peak proves the
  canvas + one tile model. The input term is proved too: a mapping counter shows one
  tile open at a time, and a clean-process pair on the 32-tile grid shows the same
  output bytes with the tiles cheaper by their whole size when they are held as
  `bytes` instead of staying on disk as `Path`.
  once, before the tables; `all` reproduces that tile's `APPn`/`COM` list; `none` leaves
  only the encoder's own boilerplate; the scan bytes are unchanged by carrying them; the
  band-parallel path inserts once, after the join.
* Every refusal names the constraint and what to change; nothing is written on a
  refusal.

## Working agreements
* No git operations from agents: commits, staging and history are handled by the
  maintainer. Leave the working tree dirty and describe what changed instead.
* Upstream sources are not vendored.  A passage cited by file name (`jcmaster.c`,
  `transupp.c`) means the libjpeg-turbo sources of the matching version, 2.1.5 here;
  `pkg-config --modversion libjpeg` names the version the shim links against.
