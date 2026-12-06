# CSA operator experiments on SM120

Use the [Andante B model](../../../../doc/andante-sm120/b.md) and an unmodified [RTX 5090 runtime](../../../../model/rtx5090/) built from the same base. Keep all outputs under the main checkout's local `experiments/level2-sm120/e05-operator/results/RUN`. Use a new run directory for each source revision. Record source and binary digests, profile, environment, fixture identity, command, clocks, validation status and claim scope alongside the output.

## Packed operator

Build on Linux with CUDA 13.2 and the [E1 FlashInfer revision](../../../level1-rtx5090/shared-baseline/reference.py) including its submodules. Set FI to its source directory, INPUT to a complete [seeded bundle](seeded/README.md) with preparation inputs and RUN to the absolute run directory. The prepared and full paths use the same score, selection, mapping and attention kernels.

```sh
make FI="$FI" packed packed-prep
app=$PWD
mkdir -p "$RUN"
python3 seeded/check_bundle.py "$INPUT"
```

From a separate shell per runtime, set BUILD to the selected absolute build directory. Load the corresponding runtime once and copy the profile into a fresh directory per case. Use the original runtime for native and dual. Use the Andante runtime for serial, pipeline, pipeline2 and pipeline4. Do not run the MMIO modes on hardware.

```bash
cd "$BUILD/simulator"
source setup_environment
export GPGPUSIM_CONFIG OMP_NUM_THREADS=4
run_case() {
    local name=$1
    shift
    mkdir -p "$RUN/$name/trace"
    cd "$RUN/$name"
    cp "$BUILD"/sparse-5090/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
    ANDANTE_TRACE_DIR="$PWD/trace" "$@" >sim.log 2>&1 || return 1
    python3 -B "$app/packed_report.py" "$PWD" "$RUN/review/$name"
}
```

The positional arguments are input directory, output directory, mode, queries per group, rows per domain and rows per request. Use all 1,024 rows for full runs. Only B1 permits shorter diagnostic prefixes. Do not compare different preparation scopes. The following examples use a common group geometry for the schedule ablation.

```bash
# Original runtime
run_case whole "$app/packed-prep" "$INPUT" out native 1024 2 1024
run_case matched "$app/packed-prep" "$INPUT" out native 84 2 1024
run_case dual "$app/packed-prep" "$INPUT" out dual 84 2 1024
```

```bash
# Andante runtime
export ANDANTE_HW_CREDITS=256 ANDANTE_HW_KEY_BANKS=8
export ANDANTE_HW_STRIPE_RETURN=1 ANDANTE_HW_PREFIX_SHARE=1
export ANDANTE_HW_FP4_LANES=32 ANDANTE_HW_SCORE_LOOKAHEAD=256
run_case serial "$app/packed-prep" "$INPUT" out serial 84 2 1024
run_case pipeline "$app/packed-prep" "$INPUT" out pipeline 84 2 1024
```

* `packed-prep` runs projections, compression, rotation, normalization, quantization and both cache updates before selection by default. A short prefix still pays for preparation of the complete chunk. `packed` starts with prepared inputs and cannot establish boundary C.
* Native computes visible MXFP4 scores and applies an exact radix selector. The scorer reuses Q over adjacent 16-key tiles. Use `make -B CSA_KEY_TILES=1 FI="$FI" packed packed-prep` for a reuse ablation. Dual alternates streams with private scratch. Each scoring segment stays within one request. The [hardware controls](calibration/README.md) include shipping FlashInfer and E1 preparation alternatives. Rank only numerically valid schedules and compare the fastest one at the same boundary. A portable control alone cannot substitute for calibration of the shipping kernels.
* Serial submits each group after the previous attention kernel. Pipeline issues the next group before the current attention kernel. Both use one mapper CTA per row and the same paged FlashInfer consumer. The mapper reads dynamic winners, translates the page tables and releases the tag before attention. The last group can reduce its packing to spread work. The group size may not exceed 42 times the requested packing of 1, 2 or 4.
* References are read on the host after the final device synchronization. Each request must pass exact ID and physical slot comparison. The driver checks finite BF16 output, maximum per-row relative L2 at most 0.01 and maximum absolute error at most 0.05 against the packed Native reference. It counts bit differences separately. Check archived input and output hashes independently before claiming strict E1 replay.
* `packed_report.py` checks run completion and numerical receipts. For endpoint runs it reconciles event identities, generation order, causal dot counts, DMA sectors, rank and reader ordering and timeline totals. A binned overlap does not prove same-cycle activity. The BF16 counter records the modeled tensor service window. Registration and polling costs remain in the simulation. Retain the full log and per-stage timing separately for the [comparison gate](../../e04-validation/csa/compare.py).

## Variable group widths

The default schedule fills each group up to GROUP and shortens the tail.
Set `CSA_GROUP_PLAN` to a comma-separated list of positive widths for a
different partition. The widths must sum to BATCH × ROWS and each must fit
GROUP. Shipping keeps its whole-batch launch. The other Native modes and
the endpoint use absolute prefix offsets and the same contiguous tensors.
For example, compare moving a short group before the first full group.

```sh
export CSA_GROUP_PLAN=16,84,84,84,84,84,84,84,84,84,84,84,84
run_case head "$app/packed-prep" "$INPUT" out pipeline 84 2 1024 index-first
unset CSA_GROUP_PLAN
run_case tail "$app/packed-prep" "$INPUT" out pipeline 84 2 1024 index-first
```

For the endpoint, a full group retains PACKING. A partial group uses one,
two or four slots per domain at widths through 42, 84 or 168 respectively.
The two global descriptor banks have identical stride. For packing one,
descriptor 2i follows pair zero of domain i. For packing two or four,
descriptor i follows row i. Allocate through the largest index used in
any group. Release and submission use the same slot and tag. Use a model
with [generation tracing](../../../../doc/andante-sm120/supported-ptx.md#tracing-variable-groups).
The trace audit verifies each plan against event and log identities. Pair
Serial and Pipeline only under an identical plan. An explicit fixed plan
uses the same trace mode as any other explicit plan.

## Four-group comparison

For one or two rows per domain, compare depths two and four with identical
tag and command counts. The four-group driver requires four output tags
and at least three queued commands per scoring slot. Use the standard
96 KiB rank slice. Keep the last group within the row count and inspect
the first reuse of tag zero before scaling up to early preparation.

```bash
export ANDANTE_HW_OUT_SLOTS=4 ANDANTE_HW_CMD_FIFO_DEPTH=3 ANDANTE_HW_RANK_KIB=96
export CSA_GROUP_PLAN=1,1,1,1,2 CSA_FUSED_REFILL=1
run_case four "$app/packed" "$INPUT" out pipeline4 2 2 6
run_case two "$app/packed" "$INPUT" out pipeline2 2 2 6
python3 -B "$app/packed_timing.py" "$RUN/four" --shallower "$RUN/two"
unset CSA_GROUP_PLAN CSA_FUSED_REFILL
unset ANDANTE_HW_OUT_SLOTS ANDANTE_HW_CMD_FIFO_DEPTH ANDANTE_HW_RANK_KIB
```

## Refilling from the mapper

Set `CSA_FUSED_REFILL=1` for any pipeline with packing one or two.
The final groups without successors use ordinary mapping. The [ownership rule](../../../../doc/andante-sm120/b.md#refilling-from-the-mapper)
covers changes of packing in either direction. The default is a separate
submission after all mapping CTAs retire. Compare the same input, program,
plan, depth and hardware with the flag off and on.

```sh
export CSA_GROUP_PLAN=1,2,2
export CSA_FUSED_REFILL=0
run_case unfused "$app/packed" "$INPUT" out pipeline 2 2 5
export CSA_FUSED_REFILL=1
run_case fused "$app/packed" "$INPUT" out pipeline 2 2 5
unset CSA_GROUP_PLAN CSA_FUSED_REFILL
python3 -B "$app/packed_timing.py" "$RUN/fused" --unfused "$RUN/unfused"
```

The audit checks the launch sequence, owner releases, submit times and
all four output files. Early submissions and first dots count rows that
beat the last release of the group being mapped. Neither count proves
simultaneous MMA activity. Use the same-cycle counters for that claim.
A Serial comparison with fusion includes the change in mapper work.
Its unfused service reference cannot identify scheduling efficiency alone.

## Separating preparation from scheduling

Rebuild each control with the same projection variant. The default scalar
loads use variant 0. Variant 1 uses a swizzled 64-wide K tile with vector
loads and matrix loads. Variant 2 alternates two such tiles with asynchronous
copies. A split with a partial K tile uses the original path. Test both the
raw FP32 split partials and the final prepared tensors before timing.

```bash
make -B FI="$FI" CSA_PROJECTION=2 projection check-prep packed-prep packed-fi-prep
./projection 2 64 64 192 1 bf16
./projection 2 64 64 128 2 fp32
CSA_CHECK_INDEX_FIRST=1 ./check-prep "$INPUT" 1 131072  # for the B1 128K bundle
```

The last argument of a full-input run selects the preparation order.
`original` preserves the original launch order. `index-first` computes
the index records first but defers submission until all inputs are ready.
`early` submits the initial groups as soon as the index records are ready.
Use the same group geometry, command capacity and other settings throughout.

```bash
export ANDANTE_HW_CMD_FIFO_DEPTH=1
run_case control "$app/packed-prep" "$INPUT" out serial 84 2 1024 index-first
run_case one "$app/packed-prep" "$INPUT" out pipeline 84 2 1024 index-first
run_case two "$app/packed-prep" "$INPUT" out pipeline2 84 2 1024 index-first
run_case early "$app/packed-prep" "$INPUT" out pipeline2 84 2 1024 early
```

Pipeline2 primes up to two groups. Packing four consumes both tags in a
pair and is rejected in this mode. The first completion reply separates
preparation MMA from attention MMA in this single-stream schedule. The
report counts overlapping intervals only once and checks descriptor reuse
against the last release in each group. Retain the original order control
when attributing gains to preparation order.

## FlashInfer ragged Native control

Use the same FI checkout as the attention build. The generator verifies the
binding and device header hashes and extracts the host launch sequence
into a temporary build directory. The adapter supplies fixed typed storage,
an unpartitioned SM count and the 64-head MXFP4 specialization. It preserves
the upstream resident class dispatch, scan scratch limit and exact fallback
on hardware. Build from a clean directory after changing FI or CUDA flags.

```sh
make FI="$FI" packed-fi packed-fi-prep
./packed-fi-prep "$INPUT" "$RUN/physical" shipping 1024 1 1024
```

In the simulator build the matched pair with
`bash model/build.sh rtx5090-csa "$NATIVE_BUILD"` and
`bash model/build.sh andante-sm120-csa "$B_BUILD"` from the repository root.
Load the first runtime for the following calls, then the second runtime
in a fresh shell for the serial and pipeline controls above.

```sh
run_case resident "$app/packed-fi" "$INPUT" out shipping 2 1 2
run_case shipping "$app/packed-fi-prep" "$INPUT" out shipping 1024 1 1024
```

Use a 128K B1 bundle for the two-row smoke test. Shipping takes one
ragged call over the entire batch, so GROUP must equal ROWS per request.
For full input, the history is resident in split data and scale arrays.
Device kernels split newly produced Q and appended Keys inside the timed
interval. The prepared control loads both arrays before launch. Neither
control imports winners. Only the unpartitioned 170-SM simulation profile
is supported. The simulator rejects small cooperative scans and nonempty
fallback lists. See [launch restrictions](../../../../doc/andante-sm120/supported-ptx.md#matched-csa-runtime-extensions)
before comparing physical and simulated timings. A shared preparation
implementation alone does not reproduce E1 library GEMM timing.

## Persistent diagnostics

The independent `driver` target uses the [fixture generator](datasets.py), a dense BF16 cache view and persistent consumers. It supports local-first work, multiple readers, scan shards and hierarchical merge. Its preparation scope and attention arithmetic differ from E1. Use it for controlled bottleneck analysis, never as the full packed denominator. Run `python3 datasets.py --help` for the input choices. Keep holdout inputs sealed while tuning.

```sh
make driver
python3 run_detailed.py --build "$BUILD" --fixtures "$FIXTURES" \
    --matrix screen.json --output "$RUN/screen"
python3 -B -m unittest discover
```

Use an initialized simulator shell for this command. The runner hashes the executable and runtime, copies the profile, records the selected knobs and validates each case. The [design-space screen](../../e07-design-space/csa/) accepts verified detailed traces for incremental cost estimation.

## Packed cycle and traffic diagnostics

Run `python3 -B packed_timing.py "$RUN/pipeline" --serial "$RUN/serial"`.
The schedule comparison checks PTX, configuration, shape, endpoint options
and exact result files. Retain the fixture and runtime hashes separately.
Use the [completion observer](../../e04-validation/rtx5090/rtx5090-joint/kernel-boundaries.cc)
when several kernels share a statistics block. Without an observer only
the last kernel in a single stream has a known block end. Unresolved edges
and C for prepared runs remain null. For prefixes C covers only those rows.

A and B here start at the pre-selection kernel boundary, including dispatch.
A ends at last publication or selection retirement and may include work
between groups. B ends at the final simulator total. The separate endpoint
interval uses the first physical dot through the last observed output write.
Do not use a prepared interval or a grouped selection span for E1 calibration.
The per-group calculation gives every domain the entire time from the first
dot through the prior output write, inclusive. It charges only the busiest
domain's dot work with partial beats for paired issue. A positive spill
cannot be fixed by eliminating stalls at those fixed timestamps. An earlier
submission or a different row assignment changes that bound.

DRAM bytes count final cumulative read, allocation, write and writeback
commands times burst bytes. Dirty cache lines can survive the interval.
Interconnect counters count packets. Neither counter measures useful payload.
