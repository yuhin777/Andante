# V2 module timing screens

Use these screens to rank specific structural changes before commissioning two fresh continuous cluster maps. They do not establish a processor clock. All cell mapping and STA run on the RTX 5080. Stage and audit locally. Store every input bundle, launch record, map and measurement in a distinct ignored E13 results directory in the main checkout.

## Inputs and boundaries

- Python 3.10 or newer. Run the stage commands from the Git checkout containing the candidate. Set `archive` to the **absolute** path of the existing main checkout's `experiments/level3-rtl/e13-ppa/results/20261214-v2-timing-closure`. This dependency is intentional. The Git checkout alone has neither the prepared Vortex FPU nor the pinned technology flow.
- Preserve `inputs-t4/`, `tools-t4/`, both `SHA256SUMS` files and, for a coupled test, `t4-ARM-prepare-a/cross.v.gz`. The scripts pin the manifests and compressed cluster graphs. The sealed helpers implement the slang front end, technology identity checks, cell accounting, graph transformations, OpenSTA report templates and release verification. Use the existing ORFS image by immutable digest. A copied input directory is sufficient on the server.
- T4 is the default. Use `--revision SHA` for a committed replacement or `--worktree` for an in-progress snapshot. Both preserve the hashed source ordering, defines, support files and generated FPU. A worktree HEAD alone cannot identify a dirty snapshot. Check the actual hashes in `screen.json` and `release.json`. Only the module parameters and measurement scripts in this bundle apply. Inherited cluster metadata does not validate the module.
- The Native and Andante arms use the same synthesis configuration apart from `ENABLE_FOLD`. SIMT uses hart 1, the shared PEs and the production FP tags. Pass `--attention` explicitly for the paired workload profile. The Router uses the production Vector, K32 and Direct Fetch settings. Use `--only-router` to overlay just that file against T4. The script rejects a changed package for this mode.
- The primary screen uses the archived RVT TT views, ideal wires and clock, a 2000 ps period, 50 ps setup uncertainty, 100/0 ps max/min input and output delay, 20 ps input transition and 3.898 fF on every primary output. Synchronous reset stays timed. No path exceptions. The default continuous single-module map uses the archived ABC fast recipe with no mapper clock target. Optional `--mode clean_load` separately tests load-aware mapping on both controls using a BUFx2 driver and a 3.898 fF output model. Hold the mapping mode constant across an RTL comparison.
- The module harness charges local and receiver BUFx4 trees. Both transformations require exact predecessor recovery. No cluster-specific IRAM or FPU driver list is applied. `--keep-repaired` also saves the post-repair graph. Otherwise the archive contains the raw graph, transformation records and hashes. Keep standalone subtree costs separate from cluster totals.
- Every `stress_*` timing query is a **secondary** boundary sensitivity. It applies observed T4 values uniformly to a bus and includes conservative external load on aliased output ports. The query group includes Vector valid. Inspect the separate Window payload query. A missing path can be the intended result of a register cut. Confirm the new sequential endpoint. A null sample by itself does not establish coverage.
- Electrical violations report pins. Repeated loads and aliases require tracing to distinct driver nets. Library limits are separate from the supplementary uniform transition and fanout stress. Audit both high and low excursions against the actual delay-table axes. Also inspect unresolved constraints, clock coverage, output-pin timing warnings and mapped cell usage.

## Reproduce a module comparison

Choose a new empty local destination and an unused managed run ID for each run. Check reservations, memory, CPU affinity and active work before dispatch. The examples assume the `remote-servers` helper and an existing copy of the image.

```sh
scripts="$PWD/experiments/level3-rtl/e13-ppa/v2"
python3 -B "$scripts/module_screen.py" stage "$archive" "$input" router native --revision "$revision" --only-router
remote_cli="$HOME/.codex/skills/remote-servers/scripts/remote_gpu.py"
image=sha256:e4e71714221bbabba09242c03d3c093af07f6231d4a76de17ecc6408061c6802
(cd "$input" && python3 "$remote_cli" --host 5080 sync --run-id "$id" *)
python3 "$remote_cli" --host 5080 run --run-id "$id" --cpus "$cpus" --memory-gb "$memory" \
    --image "$image" --output reports -- python3 -B module_screen.py run
python3 "$remote_cli" --host 5080 status --run-id "$id"
python3 "$remote_cli" --host 5080 fetch --run-id "$id" --to "$destination/$id"
```

Fetch after terminal success. Check the verified archive and all stderr and STA logs. Preserve failed launches under their original IDs. For a fixed-method T4 control omit `--revision` and `--only-router`. For the corresponding SIMT stage use the same launch procedure with a new bundle and ID.

```sh
python3 -B "$scripts/module_screen.py" stage "$archive" "$simt_input" simt native --revision "$revision" --attention \
    --request-peer "$destination/$router_id/artifacts/reports"
```

The optional Native request experiment performs another STA of the same repaired SIMT graph. Only the wide request bus connects to the exact rebuilt Router. This removes the artificial module boundary on all copies of the command while preserving real driver fanout. Every other module port remains independent except the shared clock. Inspect the same request bit in the primary and connected reports and check all electrical results. This cut does not include the extra Folded observation of request fields. It cannot validate the whole feedback loop.

## Check a shared divider

Use the same launch and audit commands with a new ID and the stage command below. The arm argument selects the shared T4 package only. The script preserves the patched preprocessed Vortex source and fixes the five isolation controls. All runs use the same sequential latency as the corresponding Vortex width requires.

```sh
python3 -B "$scripts/module_screen.py" stage "$archive" "$divider_input" divider native
```

- `wide` maps the full 64-bit leaf at latency 32. `single` maps the 32-bit leaf at latency 17 for diagnosis. No numeric, latency or protocol equivalence is implied.
- `tied` connects the 64-bit leaf to a wrapper driving format bit 0 low. `tied_inline` requests flattening only across that boundary. Inspect the map log and remaining hierarchy to check constant propagation. Neither variant models the full SIMT request source or every attached receiver.
- `wide_sized` runs the same unrestricted 64-bit leaf with the separate `clean_load` mapper. All other controls use the fixed fast map. Compare the actual endpoint, path depth, electrical limits and characterization range along with area.

## Calibrate the coupled Router path

Use a separate input directory and run `python3 -B router_link.py run` in place of the module runner. The reports must be collected beneath distinct managed run directories.

```sh
python3 -B "$scripts/router_link.py" stage "$archive" "$coupled_input" native \
    "$destination/$t4_router_id/artifacts/reports" "$destination/$router_id/artifacts/reports"
```

For bandwidth-limited hosts, add `--xz` to compress the reference graph inputs during staging. This leaves the decompressed Verilog unchanged.

The reference extracts the actual core 0 Router and complete mapped MMA engine hierarchy from the repaired T4 graph. The harness preserves the named query, hazard and MMA links. Direct Vector command and Barrier valid loads outside the cut use the exact standard cells and receiving pins with independent side inputs. The external ports after these cells use the same screen constraints. No downstream cancellation, peer core, actual TMA receiver, SMEM, IRAM, complete Barrier or SRAM timing is represented. The other arms and newer engine changes require separate tests.

Compare the actual first path, input polarity, launch, load, slew and arrival at the query driver, live hazard and Barrier-valid drivers to the matching cluster report. Check that the queried groups exist before comparing. The same-graph target is at most 10 ps mismatch. Compare the independent T4 remap against that extraction before comparing the candidate. Its signed bias cannot be assumed constant on new topology. The candidate must also pass an integrated holdout before the method can be used to predict cluster improvements. Report the limiting path among all observed groups and any family the harness misses.

## Promote to continuous cluster evaluation

A top-level parameter change, new owners or a different cancellation path can change folded constants, port aliases and hierarchy specialization. Use two fresh maps with the same method, bank census, actual service, FPU recipe and candidate RTL. Do not splice an isolated hart into both cores. Reserve one whole-cluster STA at a time on 5080. Retain maps and repaired graphs on the same host during analysis and archive all outputs. Never infer a clock from the reciprocal of a nominal macro latency or a path prefix.

The historical driver recipe binds specific cells and wires in the historical IRAM and FPU. A matching hierarchy name does not imply a matching load. Reusing a fixed list after instruction capture may buffer light outputs and miss the new high-fanout sources. Use the following process to qualify a new repair method.

1. Run the same local and receiver transforms without a frozen isolation list. Preserve the raw and intermediate graph hashes. Use the actual linked arm, including macro pins, for an electrical survey.
2. Resolve each violating pin back to a unique nonclock driver across aliases and module ports. For delay tables, inspect input transition and output load separately. Never derive the candidate list from synthetic repeated output capacitance in the isolated harness.
3. In a copy of the graph, insert a charged noninverting isolation cell only where the original driver can drive its input and its output can drive the actual load. Match by qualified scope, source net, cell and output pin, checking the exact graph digest. Split heavier groups at their receivers. Preserve all clocks, polarities, logic functions, state and every data sink. Stop for review on stale or ambiguous sites. Collapsing every new branch must reproduce the previous Verilog byte for byte.
4. Recheck all repaired drivers, branch fanout, table excursions, min and max timing and unconstrained endpoints. Include every extra cell in the area ledger. Recheck coupled path families and any new global worst path. Fix short paths with measured implementation changes. Keep the original minimum delays. Treat the new repair policy as an independent control, with its own paired comparison.

## Stage and run the continuous two-pass control

Use [cluster_stage.py](cluster_stage.py) with the same closure archive.
It copies sealed files, verifies the support hashes and all seven storage
bindings, then checks that only Folded differs between the two scripts.
For a reviewed cache revision it also reconstructs the archived binding
byte for byte before connecting both address inputs to the shared row.
Capacity, byte masks, write and read enables, macro timing and logical
ports remain unchanged. The new source set comes from a committed descendant
of T4. A modified binding or FPU preparation recipe needs its own review.

```sh
python3 -B "$scripts/cluster_stage.py" "$archive" "$stage" "$revision"
(cd "$stage" && sha256sum -c SHA256SUMS && python3 -B cluster_screen.py native)
```

Use a separate, newly staged directory per arm in the pinned container
on the RTX 5080 host. Run the commands below there. Inspect actual cell
count, free disk, memory headroom and competing jobs before admission.
Set `cell_limit` from the host budget and measured memory per linked cell.
A separate Python process for each phase releases the preceding heap.

```sh
set -eu
sha256sum -c SHA256SUMS
python3 -B cluster_screen.py "$arm" --phase map
python3 -B cluster_screen.py "$arm" --phase prepare
python3 -B cluster_screen.py "$arm" --phase sta --max-cells "$cell_limit"
```

Retain `reports/`, `graphs/` and `cross.v.gz` and check the hashes in
`reports/census.json`. Preserve the working directory on failure.
The two buffer passes charge every added cell. Both must recover their
predecessor netlist exactly after collapsing the new trees. This method
omits the T4 isolation list. An absolute comparison with an isolated
control also contains that methodology difference.

The screen changes the archived 5000 ps clock to 2000 ps and requests
the first 100 paths for both setup and hold. It retains the uncertainty,
library checks and interface constraints. It adds I/O paths, per-bank-family setup
queries and an IRAM to SMEM query. A legitimate empty targeted query can
follow removal of a dependency. Investigate all empty global checks,
unconstrained endpoints, extrapolations, setup, hold and electrical
failures before making a frequency claim.

## Verify transferred runs

Run `python3 -B "$scripts/audit_screen.py" "$archive" "$audit_output" "$destination/$id"` after fetch. Additional managed output directories may follow. The audit also needs `preflight/axes.json` and `t4-native-receiver-a/reports/technology.json` in the same closure archive. It checks the transferred hashes, reference tools and library, graph ledger and reported arcs. The JSON preserves warnings, constraints diagnostics, electrical failures, and the number and location of out-of-range observations on each reported path. Empty samples identify unreported paths. Pairwise visible data arcs cannot cover unreported paths, setup surfaces or an uncharacterized macro. Review the raw evidence before ranking a change.

## Interpret the inline divider control

Yosys can recursively flatten the selected probe's entire divider hierarchy. Check `area.json` for remaining submodules. The inline comparison changes the mapping boundary throughout the divider and enables constant propagation. It cannot separate the contribution of those effects. Keep the unrestricted and tied hierarchical controls, verify the patched arithmetic and stage contract, and compare a fully integrated graph before adopting this mapping.

## Check Window store completion

Stage each revision with `module_screen.py stage "$archive" "$input" window native --revision "$revision" --keep-repaired` and run the standard module screen. The Window has no arm-dependent parameters. Compare both directions of the unchanged interface under identical loading. Inspect grant readiness and dependency permission into publication and the asynchronous X offer. In the split implementation those four combinational queries should be empty. Require paths from acknowledgement inputs to both outputs, from dependency permission to register data and from the full unfiltered reports. Inspect any missing witness before attributing a change to RTL. The isolated timing excludes the upstream Tensor dependency and downstream X arbitration and register file. Never add these cut delays to infer a cluster frequency.

See the [commit and L1D workflow](tracker_screen.md) for a linked control cut with the archived SRAM receivers.

## Audit a continuous cluster

For a managed run staged as a single tarball, compare the actual clock
script and report scope, including expanded graph hashes when available.

```sh
python3 -B "$scripts/cluster_audit.py" "$archive" "$bundle" "$run" "$output"
```

Use `--reports-only` for an early read before downloading large graphs,
area text and mapping logs. This verifies downloaded reports and the
recorded graph digests. The output lists each omitted file. Repeat after
retrieval to check the graph contents. Only the archived C5 control uses
`--historical-5ns`. Compare fixed-graph setup slack at a common clock
period and inspect minimum delay independently. The captured path cohort
is a ranked sample, not a count of every violating endpoint.

The mapping recipe is unchanged. Any nominal period carried by the raw
mapping ledger is distinct from the clock used by OpenSTA. Verify
`reports/screen.tcl` before interpreting slack. Review electrical
violations, library table coverage, power, physical timing and SRAM
model uncertainty separately.

See the [SMEM return calibration](smem_screen.md) to trace the paired
operand slots and downstream FP4 logic.

For hosts with sufficient headroom, [cluster_pair.sh](cluster_pair.sh)
can overlap the two independent maps inside one reservation. Archive
the clean stage as a tarball and synchronize it with the launcher and
both SHA256 hashes. Require measured memory headroom for two concurrent
map and preparation processes or the largest single STA, whichever is
larger. Keep the sequential workflow above when capacity is tight.

```sh
sha256sum -c bundle.sha256
bash cluster_pair.sh cluster.tgz "$cell_limit"
```

Declare `reports`, `graphs` and `cross.v.gz` under both `native/` and
`andante/` as outputs. Both preparations must complete before the two
serial STA invocations. No gates, intermediate netlists or timing
graphs are shared. Audit both arms independently with `--arm native`
and `--arm andante` using the same bundle and managed record.

The [optional electrical diagnostic](root_repair.md) traces primitives
through hierarchy aliases on a sealed graph. It requires explicit site
review and preserves the timing contract. Run `python3 -B root_repair_test.py`
for parser, polarity and byte restoration tests before preparing a trial.
