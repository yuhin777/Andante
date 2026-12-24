# E3 real consumer and scanner coexistence

The test asks whether the frozen memory model predicts traffic, slowdown
and overlap when a native Mapping + Sparse Attention graph competes with
a controlled, disjoint Key reader. The reader runs on CUDA SMs. This
experiment cannot directly validate the execution of dedicated Indexer
hardware. The primary, wide and split conditions are separate panels.
Use the panel name as part of every join since case names repeat.

## Fixtures and measured range

The historical prepared-batch ledger supplies request-zero ordered
candidate IDs, physical support and backend identity for 1024 queries.
The current experiment reuses known fixtures at offset 300000. The new
observations are the combinations, release schedules, cache conditioning,
measurements and hardware counter ranges. The model had access to the historical
fixtures. The smoke run uses offset 200000 and never supplies a
formal metric.

`design.py` verifies the historical reference table and map ledger,
then checks each original run record, first.i32 file and AM11 map by
SHA-256. On the GPU host `consumer.py` decodes IDs in original row
order from the archived AM11 maps. GLM inverts the four-token expansion.
CSA inverts the seeded compressed-page table. A second hash check on the
recovered ID stream precedes native execution. The original mapping code
then regenerates the support and the GPU result must match both historical
mapping digests and every physical offset. This verifies pool-relative
offsets. GPU virtual bases and physical DRAM channel selection can vary.

For AX and Mistral the original FlashInfer consumer reads 656-byte FP8
records. GLM uses 528-byte FP8 records with local suffix. CSA uses local
and compressed paged storage with a 576-byte body and an 8-byte footer
per record. Kimi and Dots use the published partitioned SGLang path
with respectively three and four 32-head calls, including the head-layout
copies. ERNIE uses the sink-enabled Triton path and a 128-token local
suffix. The three BF16 layouts have 1152-byte records. The consumer
executes its own gather inside the sparse kernel. Some paths map IDs by
identity. Others dispatch standalone mapping kernels.

Dense Q and KV values are new seeded buffers with the recorded shapes,
dtypes, strides and alignment. Eager output finiteness, dispatch count,
backend choice and hashes after graph replay are checked. The historical
dense values and selector are outside this experiment. The result
validates physical support and structural execution. It carries no task
accuracy result.

## Controlled reader and resource control

Each of 128 warps scans a tile covering eight of the 1024 query rows.
For logical tile t, define the number of padded groups as
`ceil(floor((length - 1024 + 8*(t+1) - local)/ratio)/16)`.
The local term is 128 for ERNIE and zero elsewhere. The ratio is four
for GLM and CSA and one otherwise. A warp reads the prefix of history
`floor(t/fan)` with a history stride of `length/ratio/16 * 1088` bytes.
Every group comprises sixteen 64-byte packed keys and two 32-byte
scale sectors. The first eight keys and their scale sector have offsets
0 and 1024. The second half has offsets 512 and 1056. Vector .cg loads
bypass L1. A consumption checksum and warp gate telemetry are retained.

For half i the earliest issue gate is
`begin + floor(i * 8 * p * 1000 / 2730)` ns. The period p is 16
for Mistral, Kimi and GLM, 32 for other profiles. The clock denominator
defines a prescribed cadence. On the device stalls and instruction
overhead can make the actual cadence much slower. Gate timestamps
precede loads and cannot establish sector acceptance times. The scanner
issues no other Indexer data traffic. The measurement includes timer
and telemetry costs, checksum reduction and CTA launch.

Same-binary control runs launch the exact scanner grid with no K loads.
A register-only FMA loop runs for the median of five solo scanner pilots.
A few telemetry writes remain. This matches grid and static resources but
cannot guarantee matched warp issue rate, SM assignment, runtime or power.
Measure both the control and its own solo duration. Never charge the whole
change against memory interference. In particular, the registers required
by two different kernels can interact even if some compute resources remain.

The primary panel uses eight CTAs of sixteen warps. The second panel
changes the scanner to 64 CTAs of two warps, holding the 128 readers,
mapping and deadlines fixed. The third panel returns to the first grid
but maps raw warp r to logical tile `2*(r%64)+floor(r/64)`. The second
64 warps wait `floor(length/ratio/16 * 512 * 1000 / 2730)` ns before
starting. A history is therefore visited in two waves, which can expose
reuse across the intervening reads. The control still runs for its solo
pilot duration with no intentional wave delay. In the split panel,
second-wave CTAs are resident but waiting before their first issue gate.
Their recorded gate does not imply a delayed CTA launch.

## Design and timing

The primary design uses seven profiles at 128, 256, 512 and 1024 Ki
with fan 8 and cold start. Deep cases are AX and GLM at 512 Ki, Kimi
at 256 Ki, Dots at 128 Ki and CSA at 1024 Ki. Deep cases add cold fan
2 and 128 plus warm fan 8. Wide and split cover those five deep cases
with all three cold fans. Each condition includes I alone, A alone,
both serial orders, simultaneous and both 25% offsets, control I and
simultaneous control. Deep conditions add both 75% offsets and all
delayed controls. Positive offsets release I first. Delay is an integer
fraction of the leading arm's pilot median. Repetitions are shuffled
within each condition. A fresh 384 MiB sweep precedes each launch and
warm adds one A replay. These are operational cache conditions with no
guarantee of a completely empty cache.

A fourth panel, paced, uses the split ordering at period 128 with fans
8 and 128. The prescribed second-wave delay is unchanged. This puts
the delay near one quarter of an ideal scan. Compare recorded late
fractions and wave delays to the requested ones. The faster issue
schedules can be limited by reader execution itself. This is a targeted
check of the sensitivity to actual concurrency, separately registered
after primary acquisition. Do not pool the adaptive panels with the
original test to estimate an unconditional prediction error.

For each condition, five independent solo pilots per arm set the lag
commands and the control duration before main repetitions. The executable
exports a narrow table of independent durations before profiling. Only
`solos.csv`, design and prior inputs may be used by a conditional
predictor. No measured overlap, gate stamps, joint time or counters are
included. The reducer recomputes every solo median from the event log
and verifies equality with this early export.

Timing uses eleven unprofiled repetitions. A common 600 microsecond gate
queues both streams before release. Each arm has a CUDA event pair after
its intentional wait, and whole-range time runs from the earlier arm
start to the later arm completion. This includes a commanded offset
when both clients run. It excludes the gate, preparation, cache priming,
profiling API calls and CPU collection. Serial orders depend on the
other stream's end event. CUDA event intervals can include dispatch
queueing and idle gaps. Use device activity to establish simultaneous
kernel execution. A separate CUDA activity trace measures the intersection
of the reader interval and the union of native graph device-kernel intervals.
The trace also verifies backend names, partition counts and the mapping
kernel where applicable. Memcpy and memset activities are excluded from the
kernel overlap. Per-warp telemetry records SM ID, first and final issue
gates, completion, checksum and deadline slip. The warp timer origin is
the epoch stamp immediately preceding the common CUDA event. This offset
limits the interpretation of small startup and gate-overlap differences.

## Counters and conditioned probes

After timing, the worker starts a new Python process under Nsight Compute
application-range replay. Each condition is profiled twice per application
execution. The driver disables cache and clock resets in Nsight. The
range includes the release gate, lag wait and selected native graph and
reader work. The sweep, prior replay, priming sequence, CPU inspection,
telemetry readback and correctness checks stay outside. Use the arithmetic
mean of both counters, preserve individual values and check every replay
for literal equality of case, mode, order, repeat index, lag and scanner
digest. Profiling can change launch timing and therefore cache state.
`passes.csv` exposes this temporal uncertainty separately for both
instrumented app passes. The `ncu_` spans in the reduced table summarize
all instrumented event records. They are not model inputs.

Nsight definitions are captured in `metrics.txt`. L2 read and write
counts are sectors times 32 bytes. DRAM counters give bytes. The
read-sector hit rate is lookup-hit sectors divided by total read sectors.
Counter groups can come from different replays. If any repeat gives an
impossible ratio, retain each raw number and mark the ratio unavailable.
The zero-payload I control is also excluded from hit scoring. Lookup hits
and DRAM reads are not complements in these units.

Each deep, cold history adds two paired directional interventions per
target. After a sweep and prime by target X, execute either client Y or
a clock delay of Y's solo pilot duration. Only X's second execution is
inside the measured range. The reducer exposes observed intervention
duration and target time separately. This can identify a change in
re-read traffic under intervening work with no joint counters attributed
to either client. It does not distinguish capacity replacement from all
other cache effects. Background traffic, residual writebacks, clock
state and replay noise remain possible. For A as target, the whole
native graph includes mapping, query, support, layout and output accesses,
so a change in A's reads alone cannot be called an exact count of KV
evictions. The paired denominator for `delta_dr_pct_of_lr` is the idle
condition's target L2 read volume. DRAM differences use other minus idle.

## Reproduction

Run on the dedicated branch with the ordinary research archive available.
Set ROOT to the historical experiments/level2-sm120 directory and keep
the destination in a new directory. The 5080 must have the historical
AM11 maps in the read-only run directory referenced by `consumer.py`.
Use the pinned consumer package and the recorded GPU environment.

```bash
python -B design.py test "$ROOT" "$DEST/design"
mkdir "$DEST/t1-source"
cp consumer.py design.py measure.py proxy.cu run.sh "$DEST/t1-source"
cp -R "$ROOT/e05-operator/results/20261224-v11/main/source/bundle" "$DEST/t1-source/"
cp "$DEST/design/"{design.csv,sources.json} "$DEST/t1-source"

for panel in wide split paced paired; do
    python -B "$panel.py" design "$DEST/design" "$DEST/$panel-design"
    python -B "$panel.py" stage "$DEST/t1-source" "$DEST/$panel-source"
    cp "$DEST/$panel-design/"{design.csv,sources.json} "$DEST/$panel-source"
done
```

Use a fresh managed run per panel on GPU 0 only. Record the inventory
and the hashes of all staged source files. `CLI` is the site's approved
5080 remote runner. Synchronize the exact stage, run the corresponding
panel and fetch only after terminal status, preserving each receipt.
Use t1-source as SRC for test. The recorded wide, split and paced
acquisitions use names w1-source, p1-source and q1-source respectively.
The additional sensitivity replay uses q2-source for paired.

```bash
python3 -B "$CLI" --host 5080 check --json
(
    cd "$SRC"
    python3 -B "$CLI" --host 5080 sync --run-id "$RUN" \
        bundle *.py run.sh proxy.cu design.csv sources.json
)
python3 -B "$CLI" --host 5080 run --run-id "$RUN" \
    --env /home/lyx/.local/share/remote-rtx5080/envs/andante-csa-4f3c43c/venv \
    --cuda /usr/local/cuda-13.2 --devices 0 --mode benchmark \
    --cpus 4 --memory-gb 12 --output out -- bash run.sh "$PANEL"
python3 -B "$CLI" --host 5080 status --run-id "$RUN" --json
# Wait for a terminal state before the archive fetch.
python3 -B "$CLI" --host 5080 fetch --run-id "$RUN" --to "$ARCHIVE"
RAW="$ARCHIVE/artifacts/out"
python -B reduce.py "$PANEL" --src "$SRC" --raw "$RAW" --out "$OUT" --solos-only
python -B reduce.py "$PANEL" --src "$SRC" --raw "$RAW" --out "$OUT"
python -B audit.py "$RAW" "$OUT"
```

The shell archives the child exit even after an acquisition error so a
managed terminal state alone cannot certify success. The reducer rejects
a nonzero child exit and mismatched checksums. It also verifies all
device, input, output and replay identities before joining ranges.
For early prediction, fetch only the managed work directory's
`out/solos.csv` after the independent worker completes. Supply that
file unchanged as `$OUT/solos.csv` for the reducer to reverify against
the full archive. Keep each panel in its own directory.

For a complete local archive with the recorded directory names, rerun
`python -B census.py "$ARCHIVE_ROOT" "$FRESH_CENSUS"` to compare
fixtures across all panels and inspect measured cadence. This last
step is strictly retrospective. `gate_vs_ideal` divides the observed
reader gate span by the planned full scan including a potential split
delay. `late_fraction` counts a half as late when its issue gate misses
its prescribed time by at least a full half interval. `rep0_peak_sms`
comes from the maximum number of distinct SM IDs simultaneously covered
by the common executing interval of every warp in a block during repetition
zero. It is a lower bound on each block's occupied time. None of these
quantities identify how many SMs the native graph occupied.

The supplementary paired replay keeps only the two AX conditions of the
paced panel and allocates a Key buffer sized for fan 2, as in split.
The random initializer receives the same size and seed as split. Verify
the resulting per-warp checksums and native fixture hashes with
`python -B pair_check.py "$ARCHIVE_ROOT"`. This comparison is a
post-audit sensitivity check. Keep it separate from every predictor
score. For the entire archived run, `python -B check_archive.py
"$ARCHIVE_ROOT"` independently regenerates the reduced files in
temporary storage and verifies the result byte by byte.
