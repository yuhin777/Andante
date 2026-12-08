# Shared atomic maxima in the H64 weight phase

[amax.cu](amax.cu) isolates the shared signed integer maxima counted by
[the H64 phase model](../phases.md). Eight math warps each issue one
`atomicMax(int*, int)` per lane per round. The probe uses synthetic
positive integers and no operator inputs. It excludes the producer,
weight arithmetic and normalization.

## Addresses and barriers

Each step unrolls two groups, one or seven chunks per group, and two
half-heads per chunk. For `D` lanes per word the width is `W = 32/D`.
The shared word index is

```text
(private ? 28*W*warp : 0) + (14*group + 2*chunk + half)*W + floor(lane/D)
```

With `D=4`, seven chunks and shared targets this gives
`112*group + 16*chunk + 8*half + floor(lane/4)`. Each of 224 words
receives 32 updates, four from each warp. The CTA issues 224 warp
instructions and 7,168 lane updates per step. The one-chunk control
retains the original group pitch. For all three widths the private
stride is a multiple of 32 words. Switching to private targets removes
cross-warp address collisions and preserves every bank index. The
private one-lane arm has a different word for every lane and round.

All arms have a CTA barrier after initialization and a timed final
barrier. With `join=1` each step ends in a barrier. With `join=0`
successive steps can overlap as warps revisit the same addresses.
Neither arm synchronizes between rounds of a step. A single step in
either arm reproduces the placement of the final math barrier. The
two arms can have different compiler schedules.

Each lane submits `32*(256*step + threadIdx.x + 1) + 14*group + 2*chunk + half`.
Once the final barrier completes, the winning value at each word
comes from the final step and the highest thread ID targeting it.
After timing, every lane compares all its words with that formula
and writes a bit mask. The host checks all 43,520 masks per launch,
including warm-ups. This tests final maxima. Intermediate losing
updates are invisible in the final values, so also check the generated
instructions.

## Collection

Use the [standalone CUDA environment](README.md) on a dedicated RTX
5090 selected as device zero. From `model/sm120-analytical`, set
`RUN` to a new absolute staging directory. For an exported tree set
`ANDANTE_REVISION` to the source commit. Save local changes with the
run.

```bash
set -euo pipefail
revision=${ANDANTE_REVISION:-$(git rev-parse HEAD)}
mkdir "${RUN:?set a new directory}"
cp probes/amax.cu "$RUN/"
cd "$RUN"
{
    printf 'revision=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$revision" "${CUDA_VISIBLE_DEVICES-unset}"
    date -u
    nvidia-smi -q
    nvcc --version
    cuobjdump --version
} > environment.txt
nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v amax.cu -o amax 2>build.log
cuobjdump -sass amax | gzip -n > amax.sass.gz
./amax > probe.csv 2>check.log
grep '^PASS ' check.log
test "$(wc -l < probe.csv)" -eq 110161
sha256sum amax.cu amax amax.sass.gz environment.txt build.log probe.csv check.log > SHA256SUMS
sha256sum -c SHA256SUMS
```

Use `amax-base/` for this run. Repeat in a new `amax-wide/` directory
with `-DAMAX_WIDE` added to the compile command. The second grid uses
three or five chunks and 4, 8 or 16 lanes per word. For the latter two
widths the private stride can also change the bank index across warps.
Within each warp the conflict multiplicity stays fixed.

Keep the files, commands and validation notes in the
local E4 run directory. Inspect the loop back edge, timer placement,
barriers and atomic offsets in SASS. The executable requires one
resident CTA per SM with 52 KiB of dynamic shared storage, zero local
storage and 170 distinct sampled SM IDs. Thread zero records SM cycles
and global timer nanoseconds from after initialization through the
final barrier. Timing includes value construction, loop control and
drain. It excludes the validation reads and output stores.

## CPU report

From `model/sm120-analytical`, use a new output path for the report.

```bash
python3 amax_check.py "$DATA/amax-base" "$REPORT" --database "$DB"
python3 amax_check.py "$DATA/amax-wide" "$WIDE_REPORT" --database "$DB" --wide
```

Pass `--database "$DB"` for a separate hardware database. The default
uses the uncalibrated [hardware records](../hardware.py). The
[checker](../amax_check.py) verifies hashes, matching CUDA source,
the validation marker and spill diagnostics. Each of 24 specializations
must contain four `ATOMS.MAX.S32` instructions per chunk. The checker
validates launch order, register counts, intervals and placement.
It reports the median of 170 CTA cycle counts per launch and a clock
cross-check in MHz from `1000*cycles/ns`.

Each arm cycles through 1, 8 and 32 steps in rotated order, with three
warm-ups and nine measured repetitions at each length. For launch
medians `C(n)` the report gives the single-step cost and the slopes
`(C(8)-C(1))/7` and `(C(32)-C(8))/24`. Compare slopes to check whether
the incremental cost changes with length. Contrasts pair long slopes
by repetition for lane multiplicity, cross-warp sharing and barrier
placement. Arm order is fixed, so comparisons can include clock drift.

The checker enumerates addresses and counts updates to bank
`word % 32`. It compares the long slope with four service estimates.
Each charges for read and write traffic.

* **Payload** divides total updates by 32 to obtain full bank rounds.
* **Packed banks** uses the busiest bank's update count, allowing work
  across warp instructions to fill idle banks.
* **Warp serial** sums each warp instruction's busiest bank count,
  assuming no packing across instructions.
* **Bank floor** takes the larger of the payload's read and write
  rounds and one service round per conflicting lane within each
  instruction. In the formula below its `R` is the larger of the
  payload count and half the sum of the per-instruction bank counts.

For `R` rounds, each estimate takes the greater of
`2*R*128/shared_bw` and `warp_instructions/issue_rate`. Only the
per-step join adds `barrier` to the slope. The single final barrier
contributes to the intercept. These scenarios omit fixed address
dependencies, atomic implementation details and loop overhead. A
difference between shared and private targets at fixed bank mapping
tests an effect absent from all four. The report leaves the phase
model and hardware records unchanged.
