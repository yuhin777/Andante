# Warm histogram reads by one prefix owner

[prefix_load.cu](prefix_load.cu) isolates the time for one CTA to read a
warm histogram and join. One block on an otherwise idle RTX 5090 is the
primary case. A separate 170-block sweep tests the effect of concurrent
traffic on disjoint histograms. Neither sweep runs an operator or supplies
a hardware parameter.

## Address and timing controls

Each 384-thread CTA owns 2,048 aligned 32-bit words. Its first one, four
or eight warps read the highest 1, 4 or 8 KiB. The other warps participate
in every join. For warp `w`, lane `l` and instruction `j` from 0 through 7,
the two layouts visit exactly the same words.

| Layout | Word within CTA | 32 B sectors per warp instruction | References per warp step | Unique sectors per warp step |
| --- | --- | ---: | ---: | ---: |
| Stride eight | `2047 - 8*(32*w+l) - j` | 32 | 256 | 32 |
| Consecutive lanes | `2047 - 256*w - l - 32*j` | 4 | 32 | 32 |

With eight active warps, stride eight issues 2,048 sector references to
256 unique sectors. Consecutive lanes issue 256 references to the same
256 sectors. These are address counts. They do not identify actual cache
transactions or whether a repeated request consumes another credit.
Both layouts use eight independent scalar loads with either PTX `.cg`
or `.ca`. The latter permits L1 caching. No hit rate is assumed.

Each lane accumulates the eight results in a register modulo 2^32.
XORing the sum's low bit into the next thread index makes the next burst
depend on all previous loads. Every input is even, so this bit stays zero.
A CTA-wide parity reduction and barrier consume every lane's sum each step.
Four steps warm the same addresses in the same kernel before the start
timestamps and a single start barrier. Thread zero records `clock64` and
global timer intervals through the last parity check. A further barrier
keeps output stores outside the interval. The host inverts word ownership
and checks every lane, including inactive zeros and all warm-up steps.

The 52 KiB dynamic shared allocation restricts residency to one CTA per SM.
The executable checks occupancy, zero reported local storage, positive
intervals and distinct sampled SM IDs within each launch. Use a dedicated
GPU and record other activity and clocks. Sampled placement alone cannot
prove simultaneous execution or exclude other processes.

## Collection

Use the [standalone CUDA 12.8 environment](README.md) with the dedicated
GPU visible as device zero. Start in `model/sm120-analytical` and set
`RUN` to a new absolute scratch path. Export `ANDANTE_REVISION` when
working from a source copy without Git metadata.

```bash
set -euo pipefail
revision=${ANDANTE_REVISION:-$(git rev-parse HEAD)}
mkdir "${RUN:?set a new directory}"
cp probes/prefix_load.cu "$RUN/"
cd "$RUN"
{
    printf 'revision=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$revision" "${CUDA_VISIBLE_DEVICES-unset}"
    date -u
    nvidia-smi -q
    nvcc --version
    cuobjdump --version
} > environment.txt
nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v prefix_load.cu -o prefix_load 2>build.log
cuobjdump -sass prefix_load | gzip -n > prefix_load.sass.gz
./prefix_load > probe.csv 2>check.log
grep '^PASS ' check.log
test "$(wc -l < probe.csv)" -eq 55405
sha256sum prefix_load.cu prefix_load prefix_load.sass.gz environment.txt build.log probe.csv check.log > SHA256SUMS
sha256sum -c SHA256SUMS
```

Keep the collection under `prefix_load01/` in the local E4 run directory
with exact commands and validation notes. Inspect the SASS loop back edge,
the eight independent load addresses, the register sum feeding the next
address and the parity barrier before the stop timestamps. The checker
verifies opcode counts and modifiers. It cannot prove these dependencies.

## Independent comparison

From `model/sm120-analytical`, use a new output file and an existing
independently calibrated hardware database.

```bash
python3 prefix_load_check.py "$DATA/prefix_load01" "$REPORT" --database "$DB"
```

[prefix_load_check.py](../prefix_load_check.py) validates the manifest,
source snapshot, validation marker, spill diagnostics and eight scalar
`LDG.E.STRONG.GPU` or `LDG.E.STRONG.SM` instructions per specialization.
It checks the complete launch order and reports median and maximum CTA
cycles and the median clock cross-check `1000 * cycles / ns` in MHz.
Three warm-up repetitions precede nine recorded repetitions. Lengths
rotate across repetitions and arms rotate within each length. Grid and
warp counts run in fixed order.

For each repetition, let `C(n)` be the median CTA cycles at length `n`.
The short and long slopes are `(C(256)-C(64))/192` and
`(C(1024)-C(256))/768`. Each includes the recurring reduction, join,
address generation and loop control. Check agreement between slopes and
the spread across repetitions. The report pairs long slopes by repetition
for stride versus consecutive lanes and for `.cg` versus `.ca`.

For each `.cg` arm compare two hypotheses, using the unique or issued
sector count `S` per CTA step. The local estimate is
`max(l2_latency, S*l2_latency/mlp)`. The device service term is
`blocks*32*S/l2_scatter_bw`. The report retains both and compares their
maximum with the observed long slope. This memory estimate excludes
the probe's arithmetic and synchronization. The consecutive layout
provides a control where both counts agree. The `.ca` cases test cache
policy sensitivity and receive no L2-only prediction. A one-block
layout difference can reveal serialization even when device bandwidth
is idle. It cannot determine the number of outstanding transactions
or reproduce a complete prefix scan.
