# Historical SKY130 experiment for folded OpenBPU4

**Archived flow.** Use [ASAP7 and Modified NeuroSim](asap7/README.md) for the architectural comparison. The following instructions preserve the earlier experiments for reference. Keep physical checkpoints and power results separate from the current evaluation.

Use the two-core cluster in [the common production file list](../../../rtl/openbpu4/baseline/files.f). The folded build keeps the two native dot lanes per core and all eight SIMT lanes. Each core adds one two-row engine with four query slices. Both builds select a 128 KiB shared L2, a 512-bit AXI data bus and the same completion rules. The legacy Indexer stays disabled. Only the technology overlay adds SRAM instances. It does not add read latency or change the RV64 programs.

## Inputs and isolation

Use Linux, Bash, Python 3.11 or newer, Docker, the E12 RV64 toolchain, Verilator and Icarus Verilog. Set `VORTEX_SOURCE` as for the [baseline](../../../integration/openbpu4/baseline/README.md). Use the same ORFS image digest for both configurations and record its image ID, Yosys and OpenROAD revisions, the platform file hashes, the Vortex hash and the source archive. The mapping requires an ORFS install with the Yosys slang plugin, SKY130 HD and three matching 1RW1R OpenRAM views. The scripts use the ORFS layout under `/OpenROAD-flow-scripts`. Pin `ORFS_IMAGE` to the tested local image ID. The standard-cell TT view and macro TT views are at 1.8 V, 25 °C.

Run each build in a **fresh** checkout or an unpacked source capsule on an assigned CPU set. Keep generated inputs, reports and all outputs outside version control. Archive the command and overlays used in each run. For the source paths below start at the repository root.

```bash
e=experiments/level3-rtl/e13-ppa
python3 "$e/memory/bind.py" --out build/bound
"$e/memory/check.sh" "$VIEWS" build/check
"$e/memory/check-packed.sh" "$VIEWS" build/check-packed
JOBS=2 OB4_BUILD="$PWD/build/regression" "$e/memory/regress.sh"
JOBS=2 OB4_BUILD="$PWD/build/regression-packed" "$e/memory/regress.sh" --packed
```

`VIEWS` is a copy of `flow/platforms/sky130ram` from that image. The adapter checks source fingerprints and replaces only the listed storage bodies. Use the unmodified OpenRAM timed models to test the port contract, the generated cycle models for replay, and the Liberty, LEF and GDS views for physical work. Keep inferred asynchronous storage in standard-cell accounting.

- Port 0 writes by byte mask and port 1 reads. OpenRAM captures a request at the rising edge and launches the output at the falling edge. Preserve the prior logical word across a disabled read. Read-to-use timing includes a half-cycle path.
- The default mapping gives each logical bank its own bit and depth slices. With `--packed`, opposite K slots use different physical rows of one 1R1W array. A read needs a full slot and a commit needs an empty slot. Two adjacent candidate banks use independent byte lanes. A split reads both halves at the same address. Scalar operations select one half. The hold register for the unselected neighbor must survive the operation.
- Check physical cell names, counts, capacities, logical bit counts, masks, read timing, and macro sizes against the exact LEF and Liberty files. Never pair a packed activity profile with an unpacked netlist.

## Cluster mapping and routing

```bash
"$e/sky130/run.sh" native
# In a separate checkout with the same inputs
"$e/sky130/run.sh" folded
```

Use `engine` or `control` for standalone screens. `PACKED=1` enables the alternate private mapping. Mapping retains hierarchy, disables the expensive generic sharing pass and writes the coarse RTLIL, technology-mapped netlist, mapped design checks and area by module. The SkyWater cell total from Yosys **excludes** black-box SRAM costs. Add macro area exactly once using the verified census. The cluster timing pass stops after timing and electrical checks. Only standalone blocks run the optional default-activity power diagnostic. Use the matched SAIF flow below for cluster power. Run `"$e/sky130/census.sh"` on the unbound cluster. Set `COARSE` to its `reports/coarse` directory and collect the three mapping directories under the indicated names.

```bash
python3 "$e/memory/inventory.py" --views "$VIEWS" --out audit --coarse "$COARSE" \
    --native native/area.json --folded folded/area.json --engine engine/area.json
```

Use `--packed` for the alternate folded and engine reports. Run `python3 "$e/sky130/hierarchy.py" folded/area.json "$LIBERTY" audit/memory.json` to price every leaf against the standard-cell Liberty and macro audit. Module area includes children. Subtract child areas before summing a non-overlapping decomposition. For an isolated STA breakdown, copy `area.json` and `netlist.v.gz` from an engine run to an empty ORFS working directory and run `sky130/modules.sh`. Square brackets in four module type names are normalized on a timing-only copy. The instance pins and wiring are unchanged.

Optional `MAP_MUX4=1` covers complete 4:1 trees in the SIMT and L2 modules, leaving the other cones to ABC. Run `sky130/check-mux.sh` inside ORFS before this trial. It proves a whole selector against the actual library function. Compare the two clusters with identical settings. `MAP_ONLY=1` separates synthesis from memory-intensive STA. `EMIT_LAYOUT=1` additionally emits a tie-cell and buffer copy for layout, avoiding a second Verilog import in Yosys. Its separate area report is a physical preparation step. Purge unused public aliases before buffer insertion on this copy. Check the mapped design before and after insertion. Adding sinks for unused alias bits can create undriven buffer inputs.

Run `sky130/layout.sh` **inside the same image** in a new directory containing the script, `obstacles.py`, `constraints.sdc`, `top` and the selected netlist. Supply `layout.v.gz` when emitted, or `netlist.v.gz` for local tie insertion. The default target is ORFS `finish`. Do not substitute a standalone clock or block outline for a cluster measurement. The macro overlay keeps pins and nearby obstructions, conservatively combining small internal geometry away from pins. Audit the original views and supply connectivity before any signoff. Check congestion, hold, setup, capacitance, slew, antenna, detailed routing and extracted parasitics separately. One nominal corner without foundry DRC and LVS is insufficient for fabrication.

## Activity and performance

Reproduce the [paired E12 experiments](../e12-kernel-performance/folded/README.md) first. Then run `JOBS=4 "$e/activity/run.sh"` in a new checkout at the same source revision. Use `PACKED=1` to repeat the binding comparison. `CSA64=1` selects the two 16-row requests with 64 attention heads at 32 Ki and needs the expanded E12 harness. Keep the default two-length, four-row diagnostic separate.

```bash
python3 "$e/activity/compare.py" activity "$REFERENCE" audit/memory.json >checked.json
```

`REFERENCE` is the appropriate E12 `out` directory. For the matrix add `--csa64` to both the comparison and the final screen. Match complete output hashes and launch/trace records before accepting activity. The comparison also rehashes raw observations, checks actual clocks on every macro, and requires no private accesses in the idle case.

Inside ORFS, stage the mapped `area.json`, `netlist.v.gz`, `top` and the matching compressed activity files named `TOKENS-MODE.txt.gz` in a clean directory. Native takes the native samples. The enabled cluster takes idle, serial and mixed samples. Run `activity/power.sh` with `PERIOD_PS` and the same option settings for each arm. If `BUFFER=1`, insert data fanout trees before linking and include the additional area and power. Each branch must be reversible to the original netlist digest. Clock distribution is outside this transform. Use the exact mapped names and hierarchy of that build.

```bash
python3 "$e/activity/screen.py" audit/memory.json checked.json "$REFERENCE/summary.csv" \
    --native native native-power --folded folded folded-power >screen.csv
```

For a split run, `power.sh prepare` builds SAIF without instantiating OpenSTA. Stage `power/`, `top`, `netlist.v`, `area.json`, `pins.tsv`, the sampled `*.txt.gz` inputs and the generated `*.saif` files together. Run `power.sh analyze` on the timing worker with the same period. Check `power/inputs.sha256` before timing. Always keep the starting inputs alongside those files. Check the annotated count and engine clock rule violations separately.

The collector counts every macro enable. It separately samples adjacent, settled RTL values before active edges in pseudorandom windows. Each full 4,096-cycle stratum contributes eight adjacent pairs. The final stratum can contribute fewer. Never count transitions across a gap. SAIF retains the observed duty and transition density at the chosen core period. Exclude verification counters, assertion history and behavioral RAM contents. Translate direct named connections to mapped driver pins, checking imported coverage. Propagated/default activity on unmatched logic, sparse pulses, unobserved glitches, missing interconnect and clock-tree power limit the estimates. OpenRAM clock-power entries in these views do not distinguish access and disabled modes. Count the literal internal term once. Do not add a per-access price to that same term.

The screen uses two completed requests per interval, four or sixteen rows per request. Time includes setup, code loads, computation, memory service and the final join. Report throughput and amortized request energy, energy-delay, area efficiency and rows/J. The optional dynamic and external-bit sensitivities are assumed factors. They do not establish an absolute board or chip energy. Use the [fixed-service replay](service/README.md) before comparing distinct core frequencies. For any requested CIM scenario specify the actual displaced arrays, logic, timing, periphery and interconnect. Keep it separate from the digital SRAM implementation.

## Isolated candidate and key memory inputs

The general data fanout pass does not reach through module boundaries. To test the repeated candidate mask, key address and candidate data loads, first run a standalone engine activity case in ORFS. Supply the matching engine `top`, `area.json` and `netlist.v.gz` and the **enabled** cluster activity samples from the same memory binding. Set `e` to the absolute path of this experiment directory in the image. Use a separate working directory per variant.

```bash
PREFIX='gen_core[0].core.u_async_subsystem_top.gen_fold.engine.' BUFFER=1 "$e/activity/power.sh"
"$e/sky130/engine_sweep.sh" --data --keys
```

The mask branches apply only to paired candidates. Omit `--data` to leave the write data and selector address wiring alone. Omit `--keys` to keep the original key line drivers. The script checks topology and exact byte recovery, reports the extra cell count, checks separate launch edges at each ideal-clock period and reruns power at the original SAIF period with the original pin names. Price the extra noninverting buffers at the same Liberty area as in `power/buffers.json`. Add this term once to the engine estimate. The standalone top can lose activity names aliased to cluster inputs. Never substitute these results for cluster power, or use just the same-edge minimum when a falling-edge SRAM launch feeds a rising-edge register.
