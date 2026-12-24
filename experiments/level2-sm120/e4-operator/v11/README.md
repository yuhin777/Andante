# SM120 paired load benchmark

This fixture tests the V11 traffic and contention model on an RTX 5080.
The scanner and a permuted gather read disjoint pools on one chip. The
scanner varies replica sharing and the gather varies reuse across sweeps.
The benchmark isolates memory interference. It omits selection, matrix
math, page table loads, logical candidate generation and payload stores.
It cannot establish a dedicated Indexer's timing or predict a 170-SM device
by itself. See [the preregistered protocol](protocol.md) and
[parameter panels](design.py).

## Trace contract

Use byte offsets relative to the same CUDA allocation. One MiB is 2^20
bytes. Every warp visit reads a 512-byte aligned record through 32
contiguous 16-byte lane loads with the global cache operator `cg`.
For each formula, `b` starts at zero in that arm, `w` ranges from 0 to 15
within the CTA and `j` starts at zero. Stop at the first out-of-bounds
record index. The kernel unrolls eight visits at a time. Independent
warps and CTAs may progress at different rates.

| Arm | Record index | Upper bound, exclusive | Byte offset |
| --- | --- | --- | --- |
| I | `r = w + 16*j` | `2048*k_mib` | `(b//fan)*k_mib*2^20 + 512*r` |
| A | `t = 16*b + w + 16*n_a*j` | `N = 2048*a_mib` | `1024*2^20 + 512*((t*stride) mod N)` |

I scans once. Every `fan` adjacent CTAs share one interval. A repeats
`laps` times without a global lap barrier. Its stride is coprime to
`N`, so each record is visited once per lap by the entire arm. Total
requested payload in MiB is `n_i*k_mib` on I and `a_mib*laps` on A.
Reuse can take place inside one arm. The arms never read the same data.
These offsets determine address equality and line/sector alignment.
They do not reveal physical page placement, the L2 set hash or the issue
order across warps.

## Placement and timing

[The kernel](pair.cu) launches one cooperative grid with 84 CTAs of
512 threads. Each CTA reserves 64 KiB of dynamic shared memory. The
program checks the occupancy API for one resident CTA per SM and checks
the uniqueness of active CTA SM identifiers in every invocation.
This enforces disjoint SMs while retaining a single kernel for profiling.
It leaves assignment to particular SMs, TPCs and chip regions to CUDA.
It also leaves memory links, cache, power and clock domains shared.
The solo path starts the same grid and allows peer CTAs to return after
publishing the epoch. Numbers of active CTAs are checked on each arm.
A 384 MiB sweep of a separate region precedes each launch. Displacement
is a cold-start approximation without a guarantee of complete eviction.

The device publishes a common epoch after a grid barrier. Positive
`lag_ns` delays A, negative delays I. Only `plus` and `minus` use a
nonzero planned lag. `IA` and `AI` execute in series with a grid barrier.
`joint` releases both arms at zero. In-kernel timestamps span the first
CTA start through the last CTA finish on each arm. Pair elapsed time
includes the serial gap or offset. Per-CTA completion waits for the
shared reduction inputs. The subsequent digest and trace stores are
outside that CTA's interval. They can overlap remaining CTAs. The host
path, launch, conditioning sweep and data transfer are outside timing.

Nsight Compute captures the full cooperative launch between profiler
start and stop calls. L2 sectors include synchronization, metadata,
digest traffic and unrelated device clients visible to the counters.
On-chip and off-chip reads and writes are whole-range observations.
They do not attribute shared counters to a particular concurrent arm.
The DRAM write count can include evictions of earlier dirty data.
The program leaves clocks under device control and explicitly conditions
the cache instead of letting the profiler flush it.

## Reproduction

Run in a fresh directory containing the three acquisition files. The
capture requires CUDA 13.2, C++17, Python 3, Nsight Compute 2026.2.1
at the path in [run.sh](run.sh), GPU counters and an available RTX 5080.
`nvdisasm` is optional. With the GPU reserved and visible as device 0,
run `bash run.sh train`. Run `bash run.sh test` in a separate directory
only after the predictor has been frozen. Use the same training link
rates for both panels. Reacquisition of the published test parameters
is a replication of that panel.

Run the offline checks below from this source directory. Set `raw` to
the acquired `output` directory and `summary` to a fresh result path.
The optional CPU audit requires a C99 compiler. Its reference enumerates
logical records, assigns them to their owning lanes and independently
predicts the 32-bit digest on each arm. The digest check catches many
workload errors but cannot detect every collision or issue-order change.

```bash
python3 -B reduce.py "$raw" "$summary"
python3 -B audit.py "$raw" "$summary" > "$summary/audit.json"
```

| File | Content |
| --- | --- |
| `time.csv`, `repeat.csv`, `order.csv` | Two timing processes and the profiled process in acquisition order. Negative repetition indices identify pilots. |
| `counters.csv.gz` | NCU raw CSV, indexed by zero-based range ID in `order.csv`. |
| `bench.csv` | One row per geometry and mode. Primary unprofiled medians are unprefixed. The repeat and NCU processes have separate prefixes. |
| `samples.csv` | Individual non-pilot observations with the same timing boundary and counters only for profiled rows. |
| `ports.csv` | Effective rates in decimal GB/s, computed as requested bytes divided by median ns for one probe. |
| `audit.json` | Digest checks, signed and absolute process shifts, counter spreads and release fidelity. |

Use `i_ns` from mode I and `a_ns` from mode A as the only solo timing
inputs. Use the programmed `lag_ns` and the geometry to predict joint
observations. All observed pair spans, realized lags, counters and
profile timing are outputs. Each metric is reduced separately.
`lr` and `lw` are 32 times the measured L2 read and write sector counts.
`dr` and `dw` are DRAM read and write bytes. Each summary counter is
the arithmetic mean of the two range measurements. For each range pair,
spread is their absolute difference divided by their mean. Process shifts
use the primary unprofiled median as denominator.

Both link probes stripe across all SMs. One traverses prewarmed 16 MiB
64 times, the other reads 384 MiB once after displacement. For each
probe, average the rates before and after the primary training process's
paired workloads. These are effective streaming rates for the probe.
No peak-bandwidth, isolated fabric or 5090 measurement is implied.
