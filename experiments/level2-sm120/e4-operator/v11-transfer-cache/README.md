# SM120 timing-only L2 reuse probe

This package needs a C++17 host compiler, nvcc targeting
`-arch=sm_120`, a compatible NVIDIA driver, ordinary CUDA context access,
one idle SM120 GPU with at least 64 SMs and Python 3.9 or later.
The GPU must support cooperative launch and 64 KiB of dynamic shared
storage per CTA with one active CTA per SM. Budget 12 times the reported
L2 capacity plus CUDA context and runtime overhead in free VRAM.
Reserve the GPU for the process. It does not require elevated privileges,
a profiler, performance counters, clock locks or GPU management tools.

From this directory, choose a fresh local path for the run and a second
one for derived tables. `--device` uses the CUDA-visible ordinal.
`--expect` checks for the specified substring in the runtime GPU name.
The current board size is read from CUDA. No assumed product capacity
enters address generation.

```bash
python3 -B test_cache.py
python3 -B run.py --out capture --device 0 --expect 5080 --repeats 7
python3 -B analyze.py capture reduced
```

For a separately authorized future target change only the expected
product name and output paths. For a short tool check use
`--quick --repeats 3` and different directories. A quick run cannot
identify the transition. On the development board only, an optional
`--history /path/to/validation/scan` argument to `analyze.py` joins
the earlier independent read counts by working set and lag. It requires
both `summary/scan.csv` and `extra-summary/scan.csv` and a full panel.

[The protocol](protocol.md) defines the paired controls, addresses and
limitations. The raw directory includes the exact build sources, compiler
and runtime logs, executable, compressed per-CTA observations, run
arguments and SHA-256 digests. Raw fields ending in `ns` refer to the
device's global timer. Fields ending in `cycles` use local clocks.
`busy_cycles` sums dependent half-chain intervals and excludes the
inter-half waits. `span_cycles` includes waits. The reducer verifies
the recorded hashes, geometry, active SM placement, terminal pointers,
clock order, repetitions and immediate-pass synchronization.

| Derived file | Interpretation |
| --- | --- |
| `cases.csv` | Individual launches with independently conditioned controls, per-cohort cycles per dependency, measured lag and overlap. |
| `summary.csv` | Paired ratios by capacity, shift and address order. The ratio uses the median of within-round comparisons. |
| `crossings.csv` | First sampled scale in units of C/64 whose normalized timing ratio reaches 1.10. A missing crossing is retained. |
| `history.csv` | Optional matched historical traffic evidence with its own measurements and denominator. |

A change in dependent latency is a timing observation. Address translation,
busy GPU clients, scheduling skew and memory-level parallelism can affect
it. The timing ratios provide no byte-count or cache-hit-rate estimate.
