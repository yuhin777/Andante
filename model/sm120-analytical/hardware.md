# SM120 parameter evidence

Run from this directory with Python 3.10 or newer. Set `E3` to the main checkout's
`experiments/level1-rtx5090/e03-microarchitecture/results`, `RUN` to an existing
local E4 result directory, and `CAL` to the independent probe output. Use a fresh
destination for each revision.

```sh
python3 -m unittest test_hardware
python3 calibrate.py "$E3" --independent "$CAL" \
  --output "$RUN/hardware.json" --validate "$RUN/shared-development.json"
```

The optional `--independent` input comes from [the RTX 5090 runner](probes/run.sh).
Omitting it leaves explicit scenarios for missing parameters. The optional
`--validate` step scores the four shared-memory development probes only after
writing the database. A passing subset cannot satisfy the full microbenchmark
gate. The frozen [protocol](protocol.json) assigns whole probe types to splits.

## Database contract

[hardware.py](hardware.py) exposes `database()` for the full uncalibrated record,
`default()` for a structural scenario and `load(path)` for a checked numeric
mapping. The nominal scenario is for unit tests and sensitivity work. Use the
generated database for device comparisons. Each entry records meaning, units,
source, method, applicability, uncertainty, revision, central value and bounds.
Categories A, B, C and D identify published specifications, independent hardware
observations, derived quantities and proposed Andante hardware respectively.
Class C includes explicit provisional architectural scenarios when a required
observation is absent. Traceability measures documented origin, not accuracy.

All times are SM cycles. Divide by MHz for microseconds. Warp rates count
instructions across one SM per cycle, including all participating partitions.
One MMA denotes one warp operation of the indicated shape with FP32 accumulation.
Each tensor instruction uses the common native tensor resource. Each new private
K64 grant follows the [architecture contract](../../doc/andante-sm120/rtx5090.md).
A native and private K64 grant may not use the same hardware simultaneously.
Shared bandwidth is per SM. L2, fabric and DRAM rates are device-wide payload bytes
per SM cycle. DRAM latency includes the L2 lookup. All bandwidth estimates apply
to the measured access pattern and may include other limiting resources.

Use the [CUDA 12.x capability table](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)
for resident CTA, warp, register and shared limits. The maximum shared carveout
is distinct from unified cache size. The largest block requires dynamic opt-in.
The [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
supplies native arithmetic ceilings and bank geometry. The [RTX 5090 product page](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090.html)
and [architecture announcement](https://www.nvidia.com/en-us/geforce/news/rtx-50-series-graphics-cards-gpu-laptop-announcements/)
supply reference clocks, core count and peak DRAM bandwidth. Hardware properties
from the actual E3 log guard the SM count, warp width, L2 size and shared carveout.

## Calibration and validation

The archived E3 source is in commit `332692984f3eea84861070ea41491f85cc3abbb4`
under `experiments/level1-rtx5090/e03-microarchitecture`. The importer checks
the CUDA source hashes, device validation, grid geometry, work units and all
13 retained repetitions. It uses no precomputed calibration summary. The
`samples.csv` digest covers only the allowlisted calibration rows, serialized
as a JSON list with sorted object keys. Other evidence file hashes cover raw
bytes. Keep the inputs together in their original run directory.

For paired probes, subtract short from long within the same repetition.
Divide cycles by the work difference for dependency latency. Invert the ratio
for independent instruction or byte rates. Report the median with sample
extrema. One feedback chain identifies a load-to-use or arithmetic dependency
interval including loop overhead. Sixteen warps with four chains each measure
aggregate sustained issue. The separate five-step prefix fixture estimates an
inclusive scan dependency chain. Single-lane phase arrival and wait, serial
bulk copy with its completion handshake, and CTA rendezvous are distinct.
Never add a second phase wait to the measured serial bulk interval.

The E3 CUDA event interval surrounds a disjoint copy. Count source and destination
bytes once each. Convert milliseconds with the median active SM clock. E3
telemetry is session-wide. The later independent runner converts graph-node
intervals and warm L2 stream spans using a clock-to-globaltimer ratio per
repetition. The importer checks the compiled source against this checkout,
the archived hashes, the output validation log and all six ordered samples per
repetition. Device and driver identities are in each run's environment log.
Transferring cycle estimates between RTX 5090 boards and driver revisions adds
unquantified uncertainty. Graph-node intervals exclude host submission.
A host-driven launch comparison requires separate eager dispatch measurements.

For the development shared reads, define `g = gcd(word_stride, 32)` for
32 distinct scalar addresses. An aligned contiguous vector uses four words
per lane across conflict-free transactions. The predicted payload rate is

```text
min(scalar_issue_bytes_per_cycle * words_per_lane, bank_bytes_per_cycle / g)
```

The scalar calibration includes the cost of accumulating checked values.
A stride with more bank work can still be limited by that issue cost. The
formula excludes broadcasts, unaligned vectors and mixed-width warps. The
development report gives every paired-delta cycle prediction, MAD, absolute
microsecond error, time APE and bandwidth APE, plus nearest-rank P90 and worst
probe. These points test the isolated bank law. A kernel that provides only
aggregate shared bytes can use the bank ceiling but lacks a known bank mapping.

## Remaining assumptions

- The L2 ring includes dependent addressing and control. The larger ring measures
  a miss-dominated distribution. Both labels describe footprint and policy.
  No hit-rate counter separates TLB effects or proves all requests hit or miss.
- The required sector count is `ceil(L2 bytes/cycle * dependent cycles / (32 * SMs))`.
  This Little's law estimate combines separate regimes. It cannot determine
  physical queue size. Sweep one through sixteen sectors per resident warp.
  A definitive measurement requires varying independent loads and active
  warps at fixed footprint until throughput plateaus, with residence times.
- The fabric scenario transfers one sector per SM every two cycles. The range
  spans one sector every eight cycles to one per cycle. The warm stream passes
  through both fabric and cache, so a single observation cannot separate them.
  Test partition skew and read/write mixtures before claiming separate limits.
- The aggregate issue envelope assumes one warp per partition each cycle.
  Collective measurements apply to the tested integer maximum and XOR shuffle
  chains. They cannot establish arbitrary mixed instruction issue or reduction
  dependencies. Sweep the number of chains and co-issued instructions.
- The converged copy-group limit is a provisional pipeline scenario. Sweep
  outstanding groups, copy widths, producer warps and wait distance before
  interpreting async saturation. Per-repetition extrema omit transfer error.
- A full Andante Key group requests 34 sectors. Each sector issue acquires one
  backend credit. The database sweeps
  through six such groups. Selector bounds follow the four histogram passes,
  compaction, handoff and minimum service gap. Submission, synchronization and
  publication intervals are separate design assumptions with nonzero minima.
  No software observation can validate the extension's physical clock or area.
