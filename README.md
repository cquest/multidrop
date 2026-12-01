# multidrop

**Loessless rebuild a single JPEG codestream out of many JPEG codestreams** — the inverse of a
multi-crop — by stitching **DCT coefficients**, never pixels. No requantization, no
second colour transform, no chroma resampling: the source coefficients are copied
verbatim, so a full canvas of tiles decodes to exactly what the source decoded to.

*This project has been mostly coded using OpenCode an Qwen3.8-flash-next*

## Current result

Tiles are `jpegtran -crop` windows of a corpus panorama, reassembled onto one canvas in
a single pass. `coefdiff` counts coefficients that differ from the source.

| file | tiles | tile | crop (jpegtran) | assemble | coefdiff | bytes |
|---|---|---|---|---|---|---|
| `gopromax1.JPG` | 32 (8x4) | 720x720 | 3.00 s | **0.22 s** | 0 | 3339401 → 3073901 |
| `qoocam3u.jpg` | 32 (8x4) | 1744x1744 | 15.6 s | **0.93 s** | 0 | 19962157 → 19957637 |
| `v6m.jpg` | 32 (8x4) | 1632x1632 | 19.2 s | **1.37 s** | 0 | 15099035 → 15094946 |

Peak RSS in the same runs: 109 MiB / 414 MiB / 605 MiB, against 63 / 275 / 483 MiB of
canvas coefficients — the model is the canvas plus one tile, never one resident tile per
input.

## Layout

```
pyproject.toml
LICENCE.txt                 WTFPL v2, verbatim
AGENTS.md                 maintainer/agent contract: invariants, mechanism, milestones
multidrop/jpeg/headers.py   pure-Python marker walker: SOF/DQT/DHT/SOS/RSTn, opaque APP
multidrop/jpeg/_shim.c      thin C shim over the classic libjpeg API (cffi, API mode)
multidrop/jpeg/_memmgr.c    our jpeg_memory_mgr: file-backed coefficient arrays
multidrop/jpeg/_build.py    compiles the shim against the system libjpeg
multidrop/jpeg/libjpeg.py   the only module that touches libjpeg
multidrop/grid.py           placement arithmetic: pixel rectangles to block windows
multidrop/assemble.py       tiles in, one codestream out: checks, canvas, paste, write
multidrop/parallel.py       band-parallel assembly: one band per process, then join
multidrop/splice.py         pure-Python join of band codestreams into one scan
multidrop/meminfo.py        peak RSS of this process, from /proc
multidrop/cli.py            the command line: `multidrop info`, `multidrop assemble`
spike_a.py                  milestone A harness: cross-check, round trip, sizes, RSS
bench_b.py                  milestone B harness: crop a corpus file, reassemble, verify
bench_cli.py                benchmark through the CLI: jpegtran -crop grid, then assemble
tests/                      unit tests (synthetic streams) + corpus round trips
docs/decisions/             one document per design decision
reference/                  libjpeg-turbo 2.1.5 sources, read for reference only
```

## Build and run

The shim is compiled against the system libjpeg (2.1.5 on this host, `JPEG_LIB_VERSION
80`):

```sh
uv venv .venv && uv pip install cffi numpy pytest ruff
.venv/bin/python -m multidrop.jpeg._build      # -> multidrop/jpeg/_jpegshim*.so
.venv/bin/python -m pytest -q                  # 114 tests, corpus-dependent ones skip
```

## Command line

The package installs one console script, `multidrop` (also reachable as
`python -m multidrop.cli`).  It is the only part of the project that prints; the library
only logs.

```sh
multidrop info v6m.jpg --grid 8x4          # structure, iMCU grid, cost of one canvas
multidrop assemble out.jpg --dir tiles --grid 8x4 --backing file --window 8
multidrop assemble out.jpg --manifest tiles.csv --optimize --report run.json
multidrop assemble out.jpg --dir tiles --grid 8x4 --jobs 4 --backing file --window 8
```

`assemble` takes its tiles either from a directory of same-sized tiles cut in row-major
order (`--dir` plus `--grid`, default `8x4`) or from a manifest of `x,y,path` lines read
in order — that order is the painter order, so a later tile wins where two overlap.  A
manifest line blames itself by number, and a relative tile path is resolved against the
directory holding the manifest:

```
# x, y, tile        (pixel offsets, must be multiples of the iMCU)
0,0,tiles/r0c0.jpg
2880,0,tiles/r0c1.jpg
```

A refusal exits 1 naming the constraint that failed and writes nothing: a tile that is
not on the iMCU grid is named together with its two nearest aligned placements, and is
never moved.  `--json` and `--report FILE` give the machine-readable run report: canvas,
iMCU, placements, overlapping pairs, byte counts, and for a file-backed run
the mapped and released coefficient bytes plus the peak RSS of the process.

`--jobs 2` or `--jobs 4` cuts the canvas into that many horizontal bands, assembles one per
process, and joins their entropy payloads into a single scan: the band joins carry `RSTn`
restart markers, so the output is one ordinary baseline codestream, not a container.  What
must be identical is the coefficient array and the decoded frame, and it is; what is not is
the entropy bytes near a seam, because a restart re-bases the DC predictor.  `--jobs` refuses
`--optimize`: a scan is preceded by one Huffman table set, while `--optimize` would build one
per band.  `--jobs 1`, the default, is the untouched single pass with byte-identical output.
A multi-band run adds `jobs`, `restart_interval`, `mcus`, `markers` and a `bands` list
(per-band rows, tile count, tiles cut on an edge, seconds, peak RSS) to the report.
