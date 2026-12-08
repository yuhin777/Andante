# Shared pointer dependencies in scalar gathers

[indirect.cu](indirect.cu) measures the cost of waiting for a shared
pointer before issuing a burst of generic halfword loads. Eight warps
perform the same synthetic reads in every arm. The probe includes no
operator inputs, target times or fitted constants. It tests whether the
address path and distance between dependent bursts matter at fixed
sector demand, as a separate check on the dependency assumptions in
[phase service](../phases.md#dependencies-and-service).

## Geometry and recurrence

In one step a warp executes 16 independent scalar loads per lane.
For load index `k`, lane `l` and warp `w`, the row within the tile is
`4*k + l%4` and the byte offset is `16*w + 2*floor(l/4)`. Rows have
a 576-byte pitch. Each instruction reads four distinct 16-byte halves.
Warps `2p` and `2p+1` read complementary halves of sector `p` for
each row. They need not arrive together. A CTA step covers all 128
useful bytes in each of 64 rows, yielding 512 sector references and
256 unique 32-byte sectors. Neither count measures actual transactions.

Each CTA owns a disjoint row range. The 64-row case revisits the same
tile every step. The 2048-row case cycles through 32 tiles in order.
The useful footprints are 8 KiB and 256 KiB per CTA, or 1.328125 MiB
and 42.5 MiB across 170 CTAs. The larger useful footprint is sized for
L2 reuse. Pitch padding, cache allocation and competing traffic can
affect residency. Neither case establishes a cache hit rate.

Each lane accumulates all 16 values into an unsigned sum. Its low bit
gates the next burst on the same chain. Every input halfword is even,
so the gate is always zero at runtime. With one group the recurrence
returns on the next step. With four groups the kernel rotates four
independent sums through registers and reuses each after four steps.
The load loop has the same 16 instructions in both cases. The extra
chains allow overlap subject to compiler scheduling, register pressure
and hardware limits.

| Arm | Row address | Gate on the previous sum | Expected SASS per warp step |
| --- | --- | --- | --- |
| `direct` | Computed from the base and pitch | Add twice the gate to the byte offset | 16 `LDG.E.U16` |
| `generic` | Same arithmetic | Same displacement | 16 `LD.E.U16` |
| `early` | Read a 64-bit pointer from shared memory | Same displacement after pointer selection | 16 `LDS.64` and 16 `LD.E.U16` |
| `late` | Read the same table | XOR the row index with the gate before the shared load | 16 `LDS.64` and 16 `LD.E.U16` |

The early lookup can proceed before the preceding sum is known. The
late lookup must wait for that sum. Both arms issue generic data loads
through addresses read from shared memory. Each shared instruction
reads four distinct pointers with eight lanes per pointer. Every warp
reads the same table. Initialization and the table publication barrier
precede the timed interval.

## Collection

Use the [standalone probe environment](README.md) on a dedicated RTX
5090 selected as device zero. Start in `model/sm120-analytical` with
`RUN` set to a new absolute scratch directory. For a copied checkout
export `ANDANTE_REVISION` with the source commit. Preserve the exact
source snapshot along with any local modifications.

```bash
set -euo pipefail
revision=${ANDANTE_REVISION:-$(git rev-parse HEAD)}
mkdir "${RUN:?set a new directory}"
cp probes/indirect.cu "$RUN/"
cd "$RUN"
{
    printf 'revision=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$revision" "${CUDA_VISIBLE_DEVICES-unset}"
    date -u
    nvidia-smi -q
    nvcc --version
    cuobjdump --version
} > environment.txt
nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v indirect.cu -o indirect 2>build.log
cuobjdump -sass indirect | gzip -n > indirect.sass.gz
./indirect > probe.csv 2>check.log
grep '^PASS ' check.log
test "$(wc -l < probe.csv)" -eq 73441
sha256sum indirect.cu indirect indirect.sass.gz environment.txt build.log probe.csv check.log > SHA256SUMS
sha256sum -c SHA256SUMS
```

Retain the collection, exact commands and validation notes in the local
E4 run directory under `indirect01/`. Inspect the disassembly for the
loop back edge, address arithmetic and any motion of pointer reads.
Trace the sum through the displacement or shared index and check the
recurrence distance in the four-group arm. Opcode counts alone cannot
establish how early the compiler scheduled a lookup.

## Validation and CPU report

Each launch requests 170 CTAs of 256 threads with 96 KiB of dynamic
shared memory per CTA. The executable checks one resident CTA per SM,
zero reported local storage and 170 distinct sampled SM IDs. Thread
zero records `clock64` cycles and global timer nanoseconds from after
initialization through a CTA parity reduction consuming all groups.
The interval includes loop control, address generation, reduction and
drain. It excludes global output stores. A host reference sums every
fourth row in the lane's column, assigning tiles to groups by tile
index modulo group count. For a single repeated tile each group has
the same sum. All lengths cover an integer number of complete sweeps
and rotations. The host scales the sums by the repeat count and checks
every lane and group, including three warm-ups per configuration.

From `model/sm120-analytical`, choose a new JSON output path and run

```bash
python3 indirect_check.py "$DATA/indirect01" "$REPORT"
```

[indirect_check.py](../indirect_check.py) checks the manifest, validation
marker, spill diagnostics and per-specialization load counts. It checks
the launch order and recomputes each launch's upper median (sorted
index 85) and maximum from all CTA intervals. It reports the clock
cross-check `1000 × cycles / ns` in MHz and the maximum-to-median ratio.
Each footprint and group count runs nine measured repetitions. The
three lengths rotate across repetitions. The four arms rotate within
each length. Footprints and group counts run in fixed order.

For each repetition let `C(n)` be the launch median cycles for `n` steps.
The short and long slopes are `(C(256) - C(64)) / 192` and
`(C(1024) - C(256)) / 768` in CTA cycles per step. Compare their
difference against the spread across repetitions before interpreting
a steady rate. The report pairs long slopes by repetition and gives
test minus reference and test divided by reference, with median,
median absolute deviation and range. Read the contrasts as follows.

- Compare `generic` with `direct` to check the instruction path with
  identical address arithmetic.
- Compare `early` with `generic` to assess replacing row arithmetic with
  a shared pointer read that can run ahead.
- Compare `late` with `early` to assess delaying pointer selection.
  The gate arithmetic also changes. Compare `late` with `direct` for
  the combined effect.
- Compare four groups with one and 2048 rows with 64 at fixed arm.
  These pairs share repetition numbers across separate sweeps, so
  slow clock or workload drift can influence their differences.

A smaller delay with four chains is consistent with overlap. These
measurements do not isolate a unique load latency or identify which
dependency occurs in an application. The report leaves model parameters
unchanged.
