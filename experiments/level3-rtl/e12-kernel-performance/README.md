# E12. Paired OpenBPU4 kernel replay

Use the [continuous replay](stream/README.md) for all seven profiles,
Index-only pairs and independent request streams. It models exactly
300 MHz with a 5000 ps service slot. [U250 runs](../e14-fpga/stream/README.md)
reuse its workload generators and report board observations separately.

The finite `run.sh` driver below is for paired diagnostics and schedule
controls. Its default `OB4_CORE_PS` is 5000. The 3333 ps setting is an
integer-period timing point, distinct from exact 300 MHz.

This driver compares Native with Andante using the
[same Main kernel](../../../doc/openbpu4/csa.md). It follows the
[finite E12 timing rules](../../../doc/openbpu4/folded/experiments.md).
The two Verilator images both use two cores, eight lanes, four physical warp contexts,
`DOT_P=2`, 128 KiB shared L2 and the production XRT wrapper. Both enable
K32, Direct Fetch and eight-lane vector operations. Only Andante
enables one Folded engine per core.
Both set `ATTENTION_ONLY=1`. Use [the workload contract](../../../doc/openbpu4/workload-contract.md)
and its linked image audit before adding a kernel. Regenerate earlier
images containing scalar integer products before using this profile.

Both use [one synchronous Tag lookup](../../../doc/openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#tag-port-and-installation) per admission. The [activity checker](report.py) expects 153 Native or 185 Andante bank records for this profile. These include 42 records for the register files, L1D tags and L2 return and write payloads implemented in logic. The [ASIC profile](../../../openbpu4/asic/README.md) binds 111 or 143 SRAMs. Keep these counts separate. Each directory write changes one 49-bit way. Scoring reads four Q banks per live D128 dot. A radix split reads eight full 51-bit records, while copy and live export each read one.

Start with the 24 Ki two-batch CSA diagnostic for schedule and score
controls. Use the 14 Ki BF16 diagnostic for the alternate layout. The
[device kernels](../../../openbpu4/kernels/README.md) and
[simulation host](../../../openbpu4/sim/README.md) also run independently.

## Reproduction

Run the [targeted checks](../../../openbpu4/test/README.md) first.
Use Linux, a little-endian C++17 host, Verilator with assertions, Make,
Python 3, GNU coreutils and a bare-metal RISC-V toolchain on PATH. The
[FPU builder](../../../openbpu4/tools/prepare-fpu.sh) uses the pinned
Vortex sources. Use
`CROSS_COMPILE` to override the default `riscv64-unknown-elf-` prefix.
Each invocation requires a new output directory. Build threads split across
the two images. Include memory for both simulations and the reference.

```sh
e12=experiments/level3-rtl/e12-kernel-performance
JOBS=8 bash "$e12/run.sh" replay csa24
python3 -B "$e12/report.py" replay/evidence > replay/counters.json
python3 -B "$e12/phases.py" replay/evidence > replay/phases.json
python3 -B "$e12/traffic.py" replay/evidence > replay/traffic.json
python3 -B "$e12/balance.py" replay/evidence > replay/balance.json
# CSA profiles only
python3 -B "$e12/cadence.py" replay/evidence > replay/cadence.json
```

| Profile | Original history per request | Selection | Main heads and purpose |
| --- | ---: | ---: | --- |
| `csa24` | 24 Ki | Top-512 | First 16, two M8 batches sharing a gather |
| `csa24x32` | 24 Ki | Top-512 | First 32, verify reuse across two cohorts |
| `dots3` | 14 Ki | Top-2,048 | First 8, [BF16 and tiled selection](dots3/README.md) |
| `csa88` | 88 Ki | Top-512 | All 64, finite end-to-end comparison after qualification |

Each profile uses two independent requests, four causal suffix rows per
request and 64 D128 Indexer heads. Diagnostic profiles execute complete
selected heads. Only full CSA supports completed original rows per finite
interval. Prepare and time each requested profile independently.

## Shared sources

The [device programs](../../../openbpu4/kernels/README.md) and
[simulation host](../../../openbpu4/sim/README.md) share each
workload's request layout. The [input builder](../../../openbpu4/sim/build-inputs.sh)
assembles the images, checks the issuer and prepares the fixture before
either arm runs. The [numerical references](../../../openbpu4/test/kernel/reference/)
stay outside the timed image.

The paired driver hashes the common sources, RTL, FPU preparation,
host checks and profile-specific inputs in the evidence directory.
For each new program, audit both the linked images and the retained trace.

```sh
audit=openbpu4/test/kernel/kernel_contract.py
python3 -B "$audit" replay/input
python3 -B "$audit" --trace replay/evidence
```

## Ownership and arithmetic

The host freezes both arenas before simulation. No output, rank or Top-k
oracle enters the timed image. Each launch preloads 32 KiB. The assembler
compares the linked `.attention` bytes on every consumer image. Native A
and B each use two score helpers, the exact selector and local IDs. Andante
scans A, consumes A while scanning B, then consumes B. The first reload
follows the A writer join. The second waits for both jobs in the mixed
launch. Native uses the resident selector at 24 Ki and the tiled selector
for full CSA and dots3. Native score passes, compaction and Folded ID
reloads all run inside the timed workload.

In the reference CSA schedule, warp 0 controls DMA, softmax, vector correction
and output. Warp 1
issues matrix commands. The producer helper or Folded submission uses
warp 2 when required. Two M8 batches reuse each of ten 64-token gathers
per cohort. QK retains ordered BF16 feedback and token-specific scales.
Ordinary PV uses two ordered E4M3 K32 steps and a separate FP32 correction
for each group. Rotary PV rounds masses to BF16 and preserves four K16
steps. The vector unit holds each sigma until the matching owner consumes
it. See [main.S](../../../openbpu4/kernels/csa/main.S), [attention.S](../../../openbpu4/kernels/csa/attention.S) and [scalar.inc](../../../openbpu4/kernels/common/scalar.inc).

The fixture regenerates both requests independently from the fixed seeds.
[layout.h](../../../openbpu4/kernels/csa/layout.h) defines a 16 MiB arena per 24 Ki request and a 32 MiB
arena per 88 Ki request. Full CSA uses 512 physical compressed page slots
and 128 KiB score rows. [consumer_ref.h](../../../openbpu4/test/kernel/reference/consumer_ref.h) walks physical maps
to check payloads, residuals, footers and each accepted TMA copy. The exact
ordered oracle checks all feedback blocks, mass stores, every BF16 output,
FP32 LSE, poison and guards. The dense comparison is a separate numerical
check. For a CPU-only witness build `openbpu4/sim/fixture.cpp` with `-std=c++17 -O3
-ffp-contract=off -DHISTORY=24576 -DHEAD_BATCHES=2 -DTIES=1 -DSINK_ONLY=1`
and run `fixture selftest . 24576`.

## Native controls for 24 Ki CSA

A completed `combined` replay from the same checkout supplies both simulators,
the input arena, oracle and unchanged Main. Use a new output directory for
each control. Keep the original replay and build directories in place.

```sh
CSA_SCHEDULE=combined OB4_CORE_PS=3333 bash "$e12/run.sh" pair csa24
bash "$e12/native_controls.sh" pair resident
CSA_HISTOGRAM=unroll4 bash "$e12/native_controls.sh" pair unrolled
```

The ordinary pair always uses DDR scores and the scalar histogram.
Each control replays the original Native program on the enabled cluster
with no Folded launch (`idle`). It then runs the SMEM version on Native
(`resident`) and on enabled hardware (`resident_idle`). All Native modes
use the same two launches. [The reducer](native_controls.py) reads both
evidence directories and checks the input hashes, schedule, Main, outputs,
score bits and transfers. Enabled-idle cases require the enabled physical
port and bank inventory with zero Folded traffic and execution.

`CSA_SCORES=smem` is a Native assembly option for the 24 Ki H16 and H32
diagnostics only. Each helper fences its SMEM stores before arriving on
slot 12. The passive [score observer](../../../openbpu4/sim/local_scores.h) checks every word at
the join, before the selector converts scores in place. The fixture still
checks all DDR bytes, including the unused score area. Q and double-buffered
K end at byte 0x3200. The 6,144 scores occupy [0x4000, 0xa000), before
the histogram at 0xc000. At most 2,048 compacted ranks fit in [0, 0x2000).
Their histogram ends at 0x4000 and their IDs replace the first histogram
below the final list at 0xe000. Main reuses this scratch only after the
list fence. Longer histories still use their original tiled selector.

The optional `CSA_HISTOGRAM=unroll4` preloads four independent vectors
and overlaps key conversion with a bin read. Each lane updates repeated
bins in order. The original loop handles the last zero to three vectors.
Build [the observer test](../../../openbpu4/test/kernel/check_local_scores.cpp)
with a C++17 compiler to check packed addresses, partial writes, repeated
writes and incomplete publication without running RTL.

## Experimental CSA schedules

`CSA_SCHEDULE` selects an assembly schedule for all five CSA consumer images.
The default `reference` follows the published protocol. The alternatives
change software ownership or timing. They do not select different hardware.
The BF16 diagnostic accepts only the default.

| Option | Change relative to the reference |
| --- | --- |
| `exp8` | Interleave eight independent mass exponentials. Preserve the clamp, per-element RNE operations, fused Horner order and reduction tree. Save max and alpha as exact bits. |
| `map` | Compute only the following tile's offsets after the gather fence, in the current offset table. Never cross a cohort or overwrite current payloads, footers or IDs. |
| `overlap` | Warp 1 computes the second softmax while warp 0 issues PV0 directly. Warp 1 still issues QK and PV1. |
| `combined` | Enable all three changes. |

In the split schedule, slot 8 advances three times per tile. Its old parities
are p, 1−p and p. Warp 0 publishes the gathered tile. Seeing QK0 done on
slot 9 proves the issuer observed it. Warp 0 publishes the first batch's
completed masses and preparation. Warp 1 waits for QK1 on slot 10 and
that second event on slot 8 before using its own registers, state and
scratch group 3. It fences and signals the third event. Warp 0 observes
this before preparing PV1, hence also before publishing the next tile.
The next old parity is 1−p. Both warps wait independently on slot 10.
PV0 needs only batch 0 data and can start after this join.

Warp 0 pre-packs groups 0 and 1 under QK1. Only the coefficients for group 2
can be started at that point. Group 2 waits for done0 and UPDATE0 to free
the even A, D and sigma slots. All PV commits still use 3 and 15, with
four flips per slot per batch. Ready slots 11 and 13 are needed only for
PV1. The issuer consumes every event before reuse. Warp 0 retains vector
operations, all DMA and all output. The final raw row lifetime still
extends through both PV batches. On malformed input, an offset check can
trap one tile earlier. Floating-point sticky flags may move to the peer.
The numerical contract for valid workloads concerns the ordered results.

Use Python 3.10 or newer for the optional trace reducers. Set
`OB4_SCHEDULE_TRACE=1` during replay to save a passive cycle sample for
core 0 on the first three tiles of every consumer launch. Leave the
variable unset to disable sampling. Match the simulator binary within
each arm, the service, the workload, the checker and the frozen inputs.
Reusing the same two simulators with separate linked program directories
avoids build differences. The checker for the split schedule is
[check_schedule.py](../../../openbpu4/test/kernel/check_schedule.py).
It checks descriptors and ownership at linked instruction addresses.
It cannot establish dynamic progress or arithmetic equivalence.

```sh
# Use distinct run folders. Each paired evidence folder must contain
# the validated results produced by run.sh or the equivalent replay.
python3 -B "$e12/check_replay.py" combined/evidence
python3 -B "$e12/schedule_sample.py" combined/evidence
python3 -B "$e12/schedule_compare.py" reference/evidence combined/evidence
```

The three archived CSA pairs and their fixed nominal model can be
reconciled with `schedule_baseline.py` at `6502902`.

`schedule_compare.py` rejects differing simulators, inputs and raw stream
hashes within each arm. A single-option diagnostic may supply only
the Andante arm. Use elapsed ticks and disjoint tile cuts to measure gains.
`schedule_sample.py` checks exact PC words for the softmax boundaries.
It separates actual array beats from software PCs and vector command
edges. Its gap state labels describe conditions seen on an empty edge.
They cannot prove how many clocks would disappear if a resource changed.

## Timing and evidence

The clock starts at configuration after four reset edges. A launch ends
after drain, all write responses, completion and status checks. The AXI
service phase continues across launches. Every transfer is one 64 B beat.
Use the [absolute service model](absolute-service.md). At external epoch
s, AR, AW and W stall at s mod 5 = 0, s mod 7 = 1 and s mod 3 = 2
respectively. R becomes eligible 3 + (7 × RID mod 11) external periods
after AR. B becomes eligible 5 + (11 × BID mod 23) external periods after
AW and W pair. The service periods remain 5 ns for every core period. Both drivers use the same
ordered response queues, first eligible response, RTL outstanding limits
and cold start. Timed clocks exclude host preparation and trace processing.

- `report.py` checks per-core MMA, vector and commit counts, dot and D
  conservation, logical padding, instruction partitions, stream manifests
  and activity coverage. It checks producer starts and writer retirements
  separately for each launch. Both consumer rows must complete before done.
  A reload must start after the previous status check. Completion and
  external drain come from the live driver. A PC marker alone cannot prove
  a writer ACK. Ratios use Native ticks divided by Andante ticks. The
  middle interval enters elapsed time once.
- Each consumer must contain the same linked Main. When `CSA_SCHEDULE`
  is present, the linked split and offset markers and the lengths of the
  RNE conversion groups must agree with that option. Older archives without
  this field retain their image hashes. Use [check_replay.py](check_replay.py)
  on a complete combined pair to exercise the rejection paths in memory.
  Add `--dots3 dots3/evidence` to check the fixed M8 profile and the
  separate BF16 per-core reference digests.
- `phases.py` reconstructs per-warp boundaries from linked symbols and the
  actual issued instruction stream. Stage windows may overlap. PV utilization
  includes preparation and the final correction. The report identifies
  upper bounds supplied by software markers.
- `balance.py` partitions Native and Andante time and counts Main beats
  issued alongside live Folded work on the same core. It also estimates
  isolated scan B and consumer A costs using the observed scan A and
  consumer B residuals. The serial and ideal intervals are model outputs.
  The signed residual includes both model error and interference.
- `cadence.py` compares steady ordinary-group release intervals with the
  active-issue floor, the modeled owner recurrence and the separate isolated
  service allowance. Release and issuer PCs bound software progress. Hardware
  completion can occur at a different edge.
- `traffic.py` decodes accepted addresses and reports distinct logical pages,
  physical slots, gather visits, TMA bytes, lane accesses and reloads.
  Requested bytes and external transfers have separate meanings.
- [activity.svh](../../../openbpu4/sim/activity.svh) records bank operations and event counts. `taps.py` and
  `toggles.h` retain per-bit dwell and transition counts on selected buses.
  All non-clock cluster inputs are observed separately from shell AXI.
  Sample immediately before each rising edge of [0, TOTAL), including
  invalid data, holds, idle time, preloads, retries and status. Sample zero
  establishes the first level. A two-state simulation cannot resolve unknowns
  or physical glitches. Coverage is limited to listed probes. These data
  alone cannot establish energy, power or an achieved clock.

Archive the entire `evidence` directory, the applicable derived reports and the
run record. It contains build logs, input and source hashes, program images,
stream checksums, checker logs and service counters. For CSA the checker
consumes every raw word before [retention](retain.py). The archive keeps
the first and last 4 KiB and a digest per MiB of each large dot stream,
the complete output and LSE regions, scratch scores and IDs, visits, masses
and masks. To inspect all raw streams, preserve `raw-native` and `raw-mixed`
in the run's build directory. A clean replay regenerates the frozen inputs
and full oracles.

Keep local inputs, reports, traces, generated programs and checks in the
main checkout under `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/`.
Record the source revision, profile, schedule, toolchain, clocks and
correctness gates with the [run record](../../run-record.md).

Historical replay code and matching RTL remain at `openbpu4/v1-indexer`
and `openbpu4/v1-folded`. Use `openbpu4/fold-quad` for the original
SIMT FPU diagnostics.
