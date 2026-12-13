# Andante SM120 for FlashGPU-Sim

This target runs the [persistent-wave CSA indexer](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/rtx5090.md)
alongside a persistent CUDA attention kernel. It starts from the
[RTX 5090 baseline](../rtx5090/README.md), applies the release, CSA and
timing series, then applies [the simulator hooks](runtime.patch) and copies
the indexer sources into a fresh build. It uses the baseline `sparse-5090`
clock, memory and native tensor profile. This is the
[shared build](../../../model/hybrid/workloads/csa/) for unmarked CSA and marked Andante.
A marked module cannot also issue native K64 instructions. The software-only
targets omit the hooks.

## Build and check

Use Linux with the [baseline prerequisites](../rtx5090/README.md#build-the-publication-runtime),
Python 3, a C++17 compiler and CUDA 13.2. Choose new output directories.
The host tests need only Python and the C++ compiler. Add `--long` to
`tests/check.sh` to exercise all legal dispatch settings at 128K, 256K and
512K context lengths with a synthetic memory backend.

```bash
bash tools/flashgpu-sim/andante-sm120/tests/check.sh
export CUDA_INSTALL_PATH=/usr/local/cuda-13.2
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
export BUILD="$PWD/flashgpu-andante"
bash tools/flashgpu-sim/build.sh andante-sm120 "$BUILD"
bash tools/flashgpu-sim/andante-sm120/tests/replay.sh "$BUILD" "$PWD/andante-controls"
```

The build records artifact, patch, source, library and helper identities
alongside the staged profile. The replay script checks the library and
helpers, compiles a marked CUDA image and runs the control cases against
the simulator. It replays the same pair with feedback off and on and checks
the number of peer reports. It also checks coherent next-wave ID reads,
a paired rejection, a live operand fault, missing participation, divergent
generations and stale image metadata. The [persistent attention fixture](attention/README.md)
also needs the pinned FlashInfer headers. It exercises one and two panels,
both head passes, separate local and compressed lists, and consumer drain.

**Run marked kernels only with the Andante simulator.** The inline PTX
instructions in [markers.cuh](markers.cuh) are placeholders on hardware.
Use the original unmarked launcher for native comparisons.

## Register a launch

Follow the [PTX and descriptor contract](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/supported_ptx.md).
Build one marked `sm_120a` entry with the original PTX 9.2 and cubin images
in the same binary. Use one submit site and one wave sync site in the loop.
Create the manifest after linking, then set `ANDANTE_MANIFEST` to its
absolute path for that replay. For example, from this directory with
`OUT` set by the [attention build](attention/README.md) run

```bash
python3 manifest.py create "$OUT/tail2" andante_attention "$OUT/tail2.json" \
    --schedule attention/tail.json --rows 8 --slots 6 --panels 2
```

The schedule is a JSON array indexed by wave, then by `blockIdx.x`. Each
entry is `[pair_id, peer_ordinal, role]`. Use the same participant count in
every wave and finish with an all-omitted wave. Generations start at one.

| Role | Meaning | Peer |
| ---: | --- | --- |
| 0 | Singleton | 4294967295 |
| 1 | Leader | Higher ordinal |
| 2 | Follower | Lower ordinal |
| 3 | Omitted scan | Ignored, still participates in sync |

`--schedule b32` derives the [170-ordinal mapping](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/analysis.md#2-finite-wave-model)
for the selected row count. The launcher supplies matching device tile
pointers and buffers. A null pointer omits the scan. A scheduled tile with
zero valid rows submits a descriptor. Each CTA consumes only its own
previous tile, including on a wave with no new scan.

[The verifier](manifest.py) checks both image hashes, the selected PTX,
original site byte offsets, predicates and typed registers. The loader
binds sites before instruction transforms and rejects overrides and
reordering. A resident CTA has 384 threads and holds its rounded registers
and one or two KV panels through drain. The runtime requires an exclusive
one-dimensional grid, one core per simulator cluster and simultaneous
placement of every participant. Give the indexer live CUDA allocations.
Keep writable ranges disjoint for the launch. The runtime checks descriptor
ranges as they arrive. The caller owns the attention buffers, page tables,
input publication and cross-tile ownership of those buffers.

## Independent scan progress

Paired descriptors still validate together. After admission, each SM issues
its own Key reads and advances independently by default. Readers send no
progress or final reports and never wait for a peer to advance or finish.
All participants still meet at wave sync. The optional follower start delay
is independent of this choice.

If [L2 measurements](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/analysis.md#decision-tests)
show that reader skew costs cache hits and stalls the scan, add
`--peer-feedback` to `manifest.py create` for a controlled comparison.
This sets the launch-wide boolean `peer_feedback`. Omitted fields in older
manifests default to false. Keep the same pair placement and follower delay
for both runs. With feedback enabled, paired scans report every 16 staged
groups and at completion. The [192/128-group limits](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/rtx5090.md#optional-peer-feedback)
gate new groups, and each peer waits for the other's final report before
reporting local completion. Singletons always bypass feedback.

The `peer_reports` field of each `Andante scan` log line counts reports sent
by that reader, including the final report. Wave-level `reports` count CTA
arrivals and remain required in both modes.

## Execution and timing scope

- [The runtime](runtime.cc) parks the issuing warp, takes one shared-port
  cycle for the 128-byte snapshot and returns the decision after both peers
  validate. The indexer injects masked sectors into the existing interconnect
  and L2 path. A denied fragment gets the next injection opportunity.
  Acknowledgements fence ID publication. An abort drains accepted traffic
  and releases the failed wave only after CTA quiescence.
- [The wave controller](../../../model/hybrid/hardware/andante/wave.h) checks assignments, positions, epochs,
  ranges and generation. [The reader](../../../model/hybrid/hardware/andante/scan.h) handles setup, the six-slot
  Key ring, the eight-sector FIFO, optional peer throttling, private-port
  reservations and export. Staging and grant events follow the frame calendar.
  Each partition issues K64 every 16 cycles and returns results after 25 cycles
  under continuous service.
- [Scoring and selection](../../../model/hybrid/hardware/andante/score.h) evaluate both K64 halves with FP32
  feedback using the baseline's double intermediates. The ordered reduction
  feeds stable radix selection. Equal scores favor larger IDs. Export keeps
  ascending ID order and pads each valid row to 512 words with −1.
  Arithmetic is evaluated at rank write. A merge reserves the full
  1,664-cycle selector budget. Intermediate SRAM contents and individual
  histogram lane transfers are abstracted.
- A successful `Andante scan` log line gives whole-scan service as
  `admitted / (admitted + misses)` and the first-check miss fraction as
  `first_misses / first_checks`. Treat a zero denominator as unavailable
  and report aborted scans separately. These counters span the scan.
  Filtering by the native attention interval requires additional tracing.

The extension uses the simulator's functional address space and allocation
checks. It does not model a separate translation cache. It forms effective
addresses at the declared register width so a 32-bit arithmetic carry cannot
redirect a shared load. The persistent entry keeps its original instruction
order and skips folding across the controls. Native K16/K32 scheduling gaps
without a matched issue guide remain unknown. PTX replay can omit spill
traffic introduced by ptxas. Inspect the compiler reports before interpreting
timing. The host checks and small replays establish functional and scheduling
coverage only. Hardware bit equivalence, full-operator validation and
concurrent service calibration require separate evidence.
