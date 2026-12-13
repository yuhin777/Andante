# E13 architecture study with ASAP7 and Modified NeuroSim

Use the full two-core `openbpu4_cluster_top` in both configurations. Keep all eight native lanes per core, two dot lanes, a shared 128 KiB L2 and the 64-byte external interface. Enable the two folded engines only in the second netlist. Use that same second netlist for idle, serialized and overlapped schedules. Keep production RTL, kernels, workload, completion and external service fixed. The [earlier physical flow](../FOLDED.md) is historical.

## Reproduction order

Use fresh run directories on Linux with Bash, Python 3.11+, Icarus, Verilator, Docker, the E12 RISC-V toolchain and the frozen patched Vortex FPU. Set `VORTEX_SOURCE` as in the [integration guide](../../../../integration/openbpu4/baseline/README.md). Reserve memory for ABC's largest SIMT module, its parent Yosys process and the separate OpenSTA run. Check process limits before starting either arm. Keep generated views, annotated netlists, reports and measurements outside Git.

From the repository root, pin the image and verify the five RVT typical NLDM files. The example uses an existing ORFS image by local content ID. Archive hashes when changing image. Use the actual library headers for time, voltage, temperature and loading. Check the power report unit label independently of the library leakage unit.

```bash
E=$PWD/experiments/level3-rtl/e13-ppa
A=$E/asap7
export ORFS_IMAGE=sha256:e4e71714221bbabba09242c03d3c093af07f6231d4a76de17ecc6408061c6802
export MEMORY_LIMIT=22g SWAP_LIMIT=28g
mkdir -p "$VIEWS"
docker run --rm --network none --entrypoint tar "$ORFS_IMAGE" \
    -C /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM -cf - . | tar -xf - -C "$VIEWS"
python3 -B "$A/test_activity.py"
python3 -B "$A/test_budget.py"
python3 -B "$A/test_wires.py"
python3 -B "$E/neurosim/model.py" --out "$MODEL" --sweep
python3 -B "$E/neurosim/test_model.py" "$MODEL"
```

Use absolute paths for environment variables. Follow the [source, attribution, primitive and test instructions](../neurosim/README.md). Keep the 7 nm LSTP circuit assumptions separate from the ASAP7 predictive library. The models do not establish common silicon characterization.

### Digital graph

Run one target in each isolated checkout. Use `engine`, then `native` and `folded`.

```bash
"$A/map.sh" "$TARGET"
MAPPED=$PWD/reports/$TARGET
python3 -B "$A/logic.py" "$MAPPED" "$VIEWS" "$AUDIT"
```

The seven memory overlays check source digests. One synchronous logical bank replaces each payload array and its sampled output. Disabled reads hold state. An address mux resolves single-port reads versus writes. Distinct-address 1R1W operation is preserved for SMEM, TMEM and mask groups. Cache tags, asynchronous register files, pipeline state and the selectors stay in logic. A change in shapes, SRAM contract or hierarchy requires review.

Yosys slang preserves the instance hierarchy. The two synthesis stages, DFF mapping and ABC use the same recipe. Reconcile every primitive and memory leaf against area.json. Treat unknown area messages only for the enumerated OB4RAM leaves as deferred model costs. Any other unknown cell fails the independent sum. The optional direct-data fanout tree uses a verified noninverting ASAP7 buffer. The common graph checker in [buffer.py](../sky130/buffer.py) verifies that collapsing the added edges restores the original SHA-256. No SKY130 cell, delay or cost enters the evaluation. Check actual load and slew violations even after buffering.

### Workload and activity

Run in fresh checkouts alongside the [paired E12 replay](../../e12-kernel-performance/folded/README.md). Use its full `out` as `REFERENCE`. For the sixteen-row full-head CSA case, set `CSA64=1` and pass `--csa64` to compare.py. Keep the default four-row eight-head diagnostics in their own directory.

```bash
LOGICAL_BANKS=1 JOBS=4 "$E/activity/run.sh"
python3 -B "$E/activity/compare.py" activity "$REFERENCE" activity/counts.json > "$RAW"
python3 -B "$A/events.py" "$RAW" > "$EVENTS"
python3 -B "$A/wires.py" "$REFERENCE" > "$WIRES"
python3 -B "$A/budget.py" "$MODEL" "$EVENTS" "$LEDGER" --wires "$WIRES"
python3 -B "$A/crossovers.py" "$MODEL" "$EVENTS" "$LEDGER/crossovers.csv" --wires "$WIRES"
```

Check the full launch log, input hashes, reference checks and decompressed output hashes. Track every enabled read, write, written bit and live export. A split uses eight bank activations. Scalar compaction and live exports are disjoint. Reject an idle private request. `events.py --check STRIPED_JSON` also compares normalized enables with a separately verified width-striped replay. For an existing separate-stripe input, `--striped` uses exactly one depth select and the number of width pieces per word. The old monitor lacks a written-bit count, so charge full-width writes except half-word metadata, and label the bound and inferred export count. Do not use the packed historical format for this conversion.

Use `BUILD_JOBS` to limit simultaneous C++ compilations independently of replay concurrency. The logical harness preserves the full held TMEM and pre-mux K slot outputs in the optimized Verilator model. Compare the observed read-data pin counts with the width times the number of instantiated banks, separately for every role. A missing alias leaves that output on propagated or default activity.

`wires.py` verifies the retained E12 images, recovers the initial DDR digest and checks the serialized and mixed histories. It counts positive bit transitions of the Q and K payloads per core in actual issue order, starting at zero, including masked K tails and carrying the last held vector into the next request. Pass both E12 output directories for a combined suite. Scale only the two charged distribution terms by their reconstructed rises per bit per slice read divided by the scenario charge probability. The uniform_wires case retains the original circuit assumption. Other internal wires and storage event prices keep their individual scenario factors. The Q and K transitions omit glitches and do not determine routed capacitance.

Save each successful activity.txt.gz as `TOKENS-MODE.txt.gz`. Use an empty working directory per arm to combine samples and timing. Set `MEMORY_LIMIT` and `SWAP_LIMIT` for OpenSTA separately. Run the following from the new directory with the paths from above.

```bash
PERIOD_PS=5000 "$A/cluster.sh" "$MAPPED" "$VIEWS" "$MODEL" "$SAMPLES"/*.txt.gz
```

Use a sample directory containing only Native samples for the Native netlist and only idle, serial and mixed samples for the enabled netlist. For an isolated engine check, set `SAMPLE_PREFIX='gen_core[0].core.u_async_subsystem_top.gen_fold.engine.'` on that invocation only. Verify a multi-sample report against the same activity imported in a fresh process before reusing a timing session. If the pin sets differ, separate the runs.

The graph is buffered and rechecked before timing. The pin index uses the original graph. It covers direct output pins, explicit bank read aliases and a single verified QN-to-inverter edge where possible. Invert duty only on the inferred QN companion. Preserve transitions and use adjacent settled edges inside each sample window. Use the intersection of matching bus names and widths and require the same SAIF pin structure for repeated annotations. Record selected and imported counts, unknown activity, missing black-box outputs, leakage, clock load and defaults. Unobserved pins use propagation and tool defaults. Sampled RTL does not model glitches.

The interface Liberty has only timing arcs and pin loads. Read delay uses nominal modeled access. Setup, slew, pin capacitance and output loading are declared assumptions. The logic estimate includes load switching, internal power and leakage. The model prices array events, local wires, clocked captures and standby separately. Enable the sensitivity for ungated captures by replacing the active capture clock term once. Account for the ideal source's clock pin capacitance once. There is no routed clock tree. The wire and clock scenario adds one digital switching term and one clock load term.

### Integrated analysis

Supply `budget.py --logic CONFIG` to enable cluster totals. The JSON contains a `seq` path to the matching sequential Liberty and `native` and `folded` objects. Each object has `mapped`, `load` and `power` report directory paths. The last two may be the same cluster.sh report directory. Store source hashes and commands together. The subtotal for custom circuits includes only the modeled replacement banks. Arithmetic and the mapped selector remain charged once in logic.

Compare ordinary, packed, short K, nearby Q, separated rank/ID and rank-byte-gated digital controls before charging the custom Q, rank and combined variants. The final gated digital control is the baseline for incremental CIM. Include bitline isolation as an optimistic sensitivity. A negative crossover price means that a free target event alone cannot compensate for the other costs. Use complete-pair time and energy. Amortized EDP divides each by the number of completed requests before multiplication. It does not estimate single-request latency under overlap.

Evaluate common clocks independently of the period bound. Report the raw, nominal pre-layout period separately from the sensitivity bound. The latter takes the maximum of that period, source-specific macro read changes, write bounds and the global period plus the Q transport allowance. Applying the allowance to the global path is conservative when that path lies outside Q. Recheck setup, hold and electrical constraints. A failing check or unknown boundary leaves the frequency as a scenario. Use the [fixed-service replay](../service/README.md) when comparing different clocks. Keep off-chip energy separate.

### Focused controls

- **Bank interface.** Use a checkout of [LambdaPDK FakeRAM7](https://github.com/siliconcompiler/lambdapdk/tree/2589cc8875f5377e6ddbb69612abec5781f3997e/lambdapdk/asap7/libs/fakeram7). Run `python3 -B "$A/fakeram.py" "$LAMBDA" "$TEST"`. Copy the files listed in models.f to the test directory and run `bash "$A/check-fakeram.sh"` there. The behavioral check removes rejected specify syntax and gives the second true-dual-port process its own loop variable. Test disabled hold, all logical rows, masks and simultaneous accesses. Record repeated power signatures. Never use FakeRAM power numbers as model inputs.
- **Engine paths.** Prepare an empty engine directory with the buffered netlist.v, top and area.json. Generate reports/interface.lib with `python3 -B "$A/interface.py" . reports --costs "$MODEL/costs.json"`. Run `"$A/blocks.sh"` to re-link preserved hierarchies. These standalone reports have different port loads from a cluster. Default activity is diagnostic only.
- **Local FP4.** Run `"$A/check-dot.sh" "$SCORER_RTL" "$BLOCK_REPORTS" "$VIEWS"` in a fresh directory. The probe converts the actual used Liberty functions into zero-delay simulation cells. It compares each cycle with the frozen RTL and an integer oracle. Use the two controlled K sequences to measure settled output activity, with query programming outside the measured interval. Add one modeled Q array and the external local clock load when comparing variants.
- **Calibration.** Supply a local JSON with `bitcells` entries containing name and cell_um2, model vdd, and a `dual` entry with name, vdd, area_um2, read_ps, read_pj and write_pj from a [published 512×64 2RW test](https://www-vlsi.es.kit.ac.jp/thesis/papers/pdfs/JSSC-22-0279.R2.pdf#page=9). Keep source URLs and test conditions. Run `python3 -B "$A/calibrate.py" "$MODEL/costs.json" "$REFERENCES" "$CHECK"`. Pass `--stress "$CHECK/dual-stress.json"` to budget.py for the separate dual-port sensitivity. Publish all residuals, voltage assumptions and missing references. A topology or precision mismatch prevents direct energy calibration from peak CIM throughput.
