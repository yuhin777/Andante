# Paired BF16 updates and operand dependencies

[pipe.cu](pipe.cu) asks how much operand preparation eight warps can
overlap with ongoing matrix updates. It uses regular synthetic fragments
and no application code or input traces. The experiment tests the
distinction in [phase service](../phases.md#dependencies-and-service)
between recurring dependencies and shared resource demand. It supplies
no operator-specific multiplier.

## Collection

Use the standalone environment in the [probe guide](README.md). Select a
dedicated RTX 5090 as CUDA device zero. From `model/sm120-analytical`, set
`RUN` to a new absolute scratch directory. For a copied source tree, set
`ANDANTE_REVISION` to the source commit. Keep the source snapshot with the
run, including any local changes.

```bash
set -euo pipefail
revision=${ANDANTE_REVISION:-$(git rev-parse HEAD)}
mkdir "${RUN:?set a new directory}"
cp probes/pipe.cu "$RUN/"
cd "$RUN"
{
    printf 'revision=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$revision" "${CUDA_VISIBLE_DEVICES-unset}"
    date -u
    nvidia-smi -q
    nvcc --version
    cuobjdump --version
} > environment.txt
nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v pipe.cu -o pipe 2>build.log
cuobjdump -sass pipe | gzip -n > pipe.sass.gz
./pipe > probe.csv 2>check.log
grep '^PASS ' check.log
test "$(wc -l < probe.csv)" -eq 68851
sha256sum pipe.cu pipe pipe.sass.gz environment.txt build.log probe.csv check.log > SHA256SUMS
sha256sum -c SHA256SUMS
```

Retain these files, commands and validation notes under `pipe01/` in the
local E4 run directory. Inspect the compiler diagnostics for spills and
the disassembly for the four-step loop. Expect eight BF16 matrix updates
per warp in the body. Shared arms also request eight four-matrix loads
and eight scalar loads. Trace the latter back to the accumulator registers
in each feedback arm. Check the conversion sequence and any compiler
scheduling across steps. Record actual instruction counts and any unverified
contrast before drawing conclusions.

## Work and dependencies

Each CTA runs eight warps. Every warp step updates two independent
m16n8k16 BF16 products with FP32 accumulation, sharing B and using
separate A inputs. Steps rotate among one, two or four accumulator pairs.
Each pair has its own two read-modify-write chains. The loop always
unrolls four steps and takes a runtime trip count. Changing the pair
count changes recurrence distance and register pressure at fixed work.

| Arm | A inputs | Shared B operand for the two updates |
| --- | --- | --- |
| `reg` | Registers | Two packed BF16 register pairs |
| `shared` | Two shared matrix loads | Two packed BF16 word loads |
| `shared_fb` | Same as `shared` | Same loads with accumulator-dependent addresses |
| `convert` | Two shared matrix loads | Two packed E4M3 halfword loads, widening, scaling and packing |
| `convert_fb` | Same as `convert` | Same conversion path with accumulator-dependent addresses |

Each shared stage uses 1536 bytes per warp. The 32 row addresses for each
A fragment are 16 bytes apart. Two 128-byte B planes give each lane one
word per plane. Conversion reads the low halfword of each word, so both
formats use the same bank indices. For each E4M3 pair the warp converts
to two halves, widens both to FP32, multiplies by a runtime scale of two
and packs the results as BF16. The conversion contrast also changes the
scalar load width. There are four warp-private stages with 48 KiB total
payload and padding per CTA.

In a feedback arm the low bits of one FP32 result from each update of the
same pair jointly select a possible 256-byte displacement into two zero
planes. All intermediate results are exact integers below 2²², so these
mantissa bits stay clear. Shared addresses therefore match the corresponding
independent arm at runtime. The gate adds integer work and a recurrence
through the B loads. A loads can still move ahead. The independent arm has
only the accumulator recurrences between updates, apart from loop control
and address generation. A conversion chain within a step need not serialize
successive steps.

## Validation and comparison

For warp index `w`, A is constant `a = 1 + (w mod 2)` for the first
update and `2a` for the second. Each B column contains eight copies each
of `z` and `2z`. One update adds `24az` to each of four results per lane
in the first group and twice that in the second. The register arm keeps
`z = 1`. Shared arms rotate stages by one each four-step iteration, so
every pair sees `z = 1, 2, 3, 4` equally often. The host checks every
element of every pair against the closed form using mean increments
`24a` or `60a`, including three warm-ups per length.

Each launch requests 170 CTAs and reserves 52 KiB of dynamic shared
memory per CTA. The probe checks that occupancy permits exactly one CTA
per SM, that no local allocation is reported and that all 170 sampled SM
IDs differ. Thread zero records elapsed SM cycles and global timer
nanoseconds from after initialization to after a CTA reduction consuming
every final fragment. This includes the loop and final drain. Both timers
exclude global output stores. Their ratio `1000 × cycles / ns` provides
a clock cross-check with a small timer-boundary difference.

Each of 15 specializations rotates three lengths across nine measured
repetitions. Each CSV row retains one CTA's raw intervals. Group by
`arm,pairs,steps,rep` and verify 170 distinct CTAs and SMs. Recompute
the upper median (sorted index 85) and maximum of `cycles` and compare
with the repeated launch summaries. Count each summary once.

For each arm, pair count and repetition let `C(n)` be the launch median
for `n` steps. Compare `(C(256) - C(64)) / 192` with
`(C(1024) - C(256)) / 768` and report the distribution across repetitions.
The unit is CTA cycles per step, covering 16 warp matrix updates.
Disagreement between slopes warrants checking clock drift, startup costs
and scheduling before assuming a steady rate.

- Compare `reg` across pair counts to test whether accumulator reuse limits
  issue at this warp count.
- Compare `shared` with `reg` and `convert` with `shared` at fixed pair
  count to test how much operand preparation remains visible.
- Compare each feedback arm with its independent counterpart and repeat
  across pair counts. A shrinking gap is consistent with overlapping
  independent operand chains. The gap also includes address instructions
  and can change with register allocation.

These comparisons characterize the specified instruction streams.
They cannot establish a unique pipeline latency, isolate contention
from scheduling, or establish that an application has a feedback edge.

## CPU report

From `model/sm120-analytical`, use Python 3.10 or newer, a validated
hardware database and a new JSON output path.

```bash
python3 pipe_check.py "$DATA/pipe01" "$DB" "$REPORT"
```

[pipe_check.py](../pipe_check.py) checks the manifest, validation marker,
spill report, launch order and every repeated summary. Preserve the raw
CSV order. The report retains launch summaries, all paired slopes, their
median, median absolute deviation and range, and the long slopes grouped
by which length ran first. The clock and maximum-to-median summaries pool
all lengths within a specialization. Lengths rotate within a repetition.
Arms and pair counts run in fixed order, so slow changes in operating
conditions may affect differences between specializations.

For the three ordinary arms the checker calls
[`_service`](../phases.py) with 16 BF16 warp updates and a feedback
floor of one BF16 latency divided by the number of pairs. The shared
arm adds 32 warp loads, including 16 scalar loads, and 10240 payload
bytes per step. Conversion adds eight conversion operations and four
multiplies per warp. Its 9216 payload bytes still occupy 80 bank rounds
because each halfword uses a separate bank word. As in the phase counts,
the projection omits induction, address arithmetic and compiler packing.
The checker reports fractional absolute error against the median long
slope and averages over the three pair counts per ordinary arm. Feedback
arms have no calibrated gather recurrence and receive only empirical
comparisons. Ratios and differences use the medians of long slopes.
The checker leaves the hardware database unchanged.
