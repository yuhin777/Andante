# CUDA placement and memory contention

This 5080 acquisition contrasts native sparse consumers and a CUDA Key
reader on shared SMs and disjoint sets of SMs. Both configurations still
share the L2, DRAM, clocks and power budget. The disjoint experiment is
a mechanism check for scheduler interference. It does not reproduce the
dedicated Indexer or the throughput of a 170 SM GPU.

## Design

`design.py` checks the historical reference ledger, each original
request-zero ID file and run record, and the ledger and binary contents
of every AM11 map. The recorded offset is 400000. The held-out variable
is the combination of placement, workload and schedule. These candidate
files were available to prior modeling. The development panel uses
offset 200000. No smoke observation supplies a model parameter.

| Consumer | Final length, Ki tokens |
| --- | ---: |
| Mistral | 128 |
| AX | 512 |
| Kimi | 256 |
| Dots BF16 | 128 |
| GLM | 512 |
| ERNIE | 256 |
| CSA | 1024 |

The reader has eight 512-thread CTAs or 64 64-thread CTAs, always 128
warps in total. In both cases CUDA devices report 84 SMs. Shared runs
use two ordinary streams. Isolated runs use two disjoint resource
descriptors split from the same primary device resource. The first
green context admits respectively eight or 64 SMs. The second admits
the remaining 76 or 20. Each client launches on its own non-blocking
stream. Every arm, including its matched solo, retains the corresponding
allocation. The ordinary solo cannot serve as the baseline for a
restricted-stream slowdown.

Use independent oversized collectors on each stream, serially, with
168 CTAs and 1024 threads per CTA. Record three trials of SM ID, start,
finish and clocks before each condition. `placement.csv` contains the
observed unions. `collectors.csv` also reports coverage in each trial.
The reader independently records one SM ID per warp on every measured
launch. Separate CUPTI activity records verify the scanner, every native
mapping and attention launch, participation on the expected stream
and actual kernel overlap. The I stream is identified by the gate
kernel. The A stream is independently identified by the positive-lag
delay kernel. Stream identity is checked throughout the condition,
including A-only and control schedules. A's eligibility follows from
its stream assignment and the SM collector. Individual SMs used by
each native attention CTA are not instrumented.

All formal runs use eager mapping and attention dispatch through
`torch.cuda.ExternalStream` on green contexts and eager dispatch on
ordinary streams. The development graph probe is excluded from the
formal timing path. The [CUDA programming guide on green
contexts](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html)
explains how node placement is bound during stream capture. Replaying a
previously captured graph on another stream cannot establish the native
kernel's resource assignment. Probe both streams in isolation to avoid
mistaking co-scheduling for a hard partition.

## Work and timing boundaries

The loader in `../v11-validation/real/consumer.py` reverses the AM11 map,
verifies the exact ID order, regenerates the mapping and checks every
physical KV offset. The consumer package and FlashInfer revision are
pinned. AX and Mistral use 656-byte packed records. GLM uses 528-byte
records with four-token expansion, CSA uses separate local and compressed
pools with 576-byte bodies and scale footers, and the BF16 profiles use
1152-byte records. The native kernel performs its own gather. Kimi and
Dots retain the head partitions and layout-copy kernels. Dense values are
fresh seeded buffers. Output identity and dense input stability are
checked against eager execution. This boundary excludes candidate
selection, dense preparation, validation and memory transfers for logging.

For tile t the scanner covers a prefix of
`ceil(floor((length - 1024 + 8*(t+1) - local)/ratio)/16)` groups.
Each group has 1024 data bytes and two 32-byte scale sectors. The two
half-groups use 16-byte lane loads and a two-lane scale load with the
global .cg operator. The history is `floor(t/fan)`. Fan 2, 8 and 128
therefore vary address reuse without changing the logical request stream
size. The allocation and seed are held constant across all three fans
of each fixture. A warp's earliest gate for half h is
`begin + floor(h * 8 * p * 1000 / 2730)` nanoseconds. Period p is 16
for GLM, Mistral and Kimi, and 32 otherwise. This is a requested cadence.
Gates can slip, and they precede memory acceptance.

The no-K control takes the register-only FMA branch of the same reader
kernel. Its target duration is the median of five independent solo
scanner pilots. It preserves block count, launch shape and static
resources. It still performs telemetry writes and can change clocks,
instruction pressure and actual SM occupancy. Compare its runtime against
the real reader before interpreting a residual slowdown. The ideal gate
frequency is a design parameter. The median per-warp ratio of clock64
cycles to global timer duration, the independent collector ratios and
the device-wide clock log are measurements.

After warming each placement's kernels, a separate full-device stream
executes a 384 MiB sweep before each observation. It is synchronized
before the timing gate. This gives a consistent operational cold state.
A 600 µs common gate queues both streams before release. For each condition
five independent pilots per client set the commanded offsets and control
target. One round contains I, A, I then A, A then I, simultaneous,
I first by 25% of its pilot, A first by 25% of its pilot, compute-only
I and its three corresponding overlaps. The 13 rounds independently
shuffle the 11 modes. Condition order is also shuffled within a fixture.

The interval for each arm starts after its deliberate wait. Whole-range
wall time runs from the earlier start to the later finish. It includes
the planned gap between clients but excludes the common gate. CUDA
events may include wait for dispatch. `active_overlap_ns` instead
intersects the scanner kernel with the union of device-kernel intervals
for the native path in a separate activity trace. The latter includes
layout and mapping kernels and excludes transfer activity. A single
trace per condition and mode provides dispatch evidence. The unprofiled
median is the scoreable latency. CUPTI tracing and clock telemetry do
not measure L2 or DRAM bytes. The experiment cannot quantify cache
misses by observing elapsed time alone.

## Outputs and independence

`publish.py` writes only the three solo durations, their pilot medians
and a separate table of solo kernel windows relative to each solo's
first kernel. The latter table is one independent activity replay per
solo. A predictor may use the predeclared solo inputs and prior evidence.
Do not use joint times, measured lag, active overlap, actual SM count or
frequency observations as joint predictor inputs. `reduce.py` verifies
the published table against the archived raw records and emits
`bench.csv`, `samples.csv` and `placement.csv`. `audit.py` verifies the
managed receipt and each staged and raw file. It emits the independent
collector checks and clock and dispatch summaries. Local reduction checks
both the managed run state and the worker exit file. The latter is
required because the worker archives diagnostics even on child failure.

## Reproduction

From this directory, choose a fresh destination and set ROOT to the
absolute level2-sm120 experiment archive. Use the managed 5080 runner
as CLI and set RUN to an unused job name. The 5080 requires the archived
AM11 maps under the read-only path used by the consumer. Use `panel=smoke`
for the separate three-fixture check or `panel=test` for the full panel.
The standalone low-level probe uses `run.sh`, `smoke.py` and `green.cu`
only. Its concurrent occupancy census cannot replace the oversized
independent collectors.

```bash
panel=test
mkdir "$DEST"
python -B design.py "$panel" "$ROOT" "$DEST/design"
src="$DEST/$TAG-source"
mkdir "$src"
cp "$DEST/design/"{design.csv,sources.json} "$src"
cp ../v11-validation/real/consumer.py "$src"
cp green.cu reader.cu measure.py design.py launch.sh publish.py "$src"
cp -R "$ROOT/e05-operator/results/20261224-v11-validation/real/t1-source/bundle" "$src/"
python3 -B "$CLI" --host 5080 check --json
(
    cd "$src"
    find . -type f | LC_ALL=C sort | xargs shasum -a 256 > "$DEST/$TAG-source.sha256"
    python3 -B "$CLI" --host 5080 sync --run-id "$RUN" *
)
python3 -B "$CLI" --host 5080 run --run-id "$RUN" \
    --env /home/lyx/.local/share/remote-rtx5080/envs/andante-csa-4f3c43c/venv \
    --cuda /usr/local/cuda-13.2 --devices 0 --mode benchmark --cpus 4 \
    --memory-gb 12 --output out -- bash launch.sh "$panel"
python3 -B "$CLI" --host 5080 status --run-id "$RUN" --json
# Wait until the managed worker has archived the result.
python3 -B "$CLI" --host 5080 fetch --run-id "$RUN" --to "$DEST/$TAG"
python -B reduce.py "$panel" --src "$src" --raw "$DEST/$TAG/artifacts/out" \
    --out "$DEST/$panel"
python -B audit.py "$DEST" "$TAG" "$panel"
```

Choose a short local tag for each worker, e.g. t1. Use absolute paths
for CLI and DEST. The measured run has only one GPU. CUDA graphs are
used solely to expose the historical placement hazard in smoke. The
graph path is skipped for the formal panel.

Run `python -B check_archive.py "$DEST"` against the complete archived
s3 and t1 runs to regenerate the timing exports, dispatch summaries,
per-sample data, placement and audit files in a scratch directory and
compare them byte by byte. In the reduced table, `i_wait_proxy_ns`
subtracts the I event timestamp from the scanner's first gate. The
global timer origin slightly precedes the start event. The result
includes a small fixed launch and timestamp offset and should only
be interpreted as a proxy for waiting.

The post-measurement high-sharing diagnostic can be regenerated with
`python -B cadence.py "$DEST/t1/artifacts/out" "$DEST/test" "$FRESH"`.
Its comparisons use matched I solos, and it preserves the full set
of modes including serial controls. The mode-level summaries cover
all placements and fans. Detailed launch and warp tables focus only
on the green, 64-CTA, fan-128 observation.
