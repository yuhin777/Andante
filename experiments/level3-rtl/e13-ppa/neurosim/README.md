# E13 Modified NeuroSim adapter

Use this adapter for an architectural estimate of the synchronous memories in the two-core cluster. The estimate combines NeuroSim SRAM circuit results, explicit banking and wiring assumptions, and **separately synthesized digital logic**. It does not characterize a memory compiler, a routed design or silicon.

## Reproduce

Use Python 3.10 or newer, a C++17 compiler selected by `CXX`, and a fresh output directory outside the checkout. Run the following from the repository root.

```bash
N=experiments/level3-rtl/e13-ppa/neurosim
python3 "$N/model.py" --out "$OUT" --sweep
python3 "$N/test_model.py" "$OUT"
```

The first command downloads only files listed in [source.json](source.json) from immutable GitHub URLs. For an offline build, add `--source "$NEUROSIM"` pointing to the pinned `Inference_pytorch/NeuroSIM` directory containing `Buffer.cpp`. Both paths verify every SHA-256 before compiling. [build.py](build.py) applies exact substitutions to a temporary copy. It configures 7 nm SRAM before node-dependent initialization, initializes the column count, disables aggregate cycle and validation factors and fixes the inverter column count in the row decoder. The supplied files stay unmodified. `build.json` records original and modified hashes, adapter hashes, substitutions, compiler and arguments.

To inspect a single bank, supply logical depth and width and optionally mat shape, `--dual` for 1R1W or `--mask` for write-granule bits. Use a separate output directory for each experiment.

```bash
python3 "$N/model.py" --out "$ONE" --primitive 512 64 --mat-rows 256 --mat-cols 64 --dual
python3 "$N/model.py" --out "$TWO" --primitive 512 64 --mat-rows 256 --mat-cols 128 --dual --post-mux 2
```

The second example reads all 128 physical columns, multiplexes after sensing, and enables one half on a logical write. It is a comparison probe. Concurrent reads and writes to different words on the same physical row would require collision characterization. The cluster banks never rely on that configuration. Mat dimensions range from 16 to 256 rows and 8 to 256 columns. Non-power-of-two row dimensions require a single depth tile. The sweep and all cluster cases use one addressed row per access.

The sweep also includes `primitives.512x64_2rw_mux2`, a capacity and port-count comparison for the [7 nm 2RW test chip, Table II](https://www-vlsi.es.kit.ac.jp/thesis/papers/pdfs/JSSC-22-0279.R2.pdf#page=8). It keeps the 256×128 dual-access core and both differential bitline pairs, doubles sense amplifiers, write drivers, output muxes and half-word enables, and charges independent CE/WE, input and output captures. The principal costs are per port per operation. `two_active_pj` reports simultaneous operations on different rows under additivity. This proxy uses post-sense multiplexing and lacks the measured chip's adaptive wordline pulse and same-row disturbance handling. It uses the same NeuroSim model settings as the architectural banks. `terminal_probe` adds estimated switching of precharge gates, equalization, sense enables and peripheral drains as an energy-only diagnostic. Do not add these probe results to a bank subtotal. No measured value is used to tune a circuit.

## Circuit and bank accounting

[circuit.cpp](circuit.cpp) uses the upstream 7 nm conventional LSTP model at 300 K. Use `tech.featureSize` for cells. The wire-width parameter has a different meaning. Instantiate one SRAM `Buffer` per unique mat geometry and obtain area, asynchronous loaded delay and per-activation energy from decoder, precharger, sense amplifier and write driver. The adapter calculates sense area and load explicitly. It adds Elmore bitline discharge, two cross-coupled inverter leakage estimates plus access devices, full wordline energy and storage-node flip energy. `mats.json` retains SI units, including both literal and dimensionally consistent wire resistance. [banks.py](banks.py) converts to µm², ps, pJ and µW.

Each 1RW mat has a 6T core. The 1R1W estimate assumes an 8T cell with a second differential access pair, widened pitch, two decoders and prechargers, separate read sense and write driver and an extra storage-node drain load. Only distinct addressed rows are legal. No unpriced port or second array copy is assumed. Activation from a rising-edge command includes gated input captures and read-hold latches at DFF-equivalent cost. Sense completion updates a latch inside the same cycle. Disabled reads retain the prior result. The model uses loaded RC, NAND2 and inverter proxies for bank controls, write masks, depth muxes and local transport. Per-port additivity, device stability, masked write margin, clock gating, interconnect and timing are assumptions. The model contains no extracted wiring or characterized setup and hold arcs.

The low, nominal and high settings in `CASES` vary pitch, recharge energy, switching, leakage, route spacing, wire distance and write settling. They are coupled scenarios. `sensitivities.json` isolates selected parameters while retaining nominal values elsewhere, including matched local distances and ideal bank wiring. It also reports a separate 17-row single-port key option to distinguish depth rounding from packing.

### Digital and local-compute variants

| Per-engine replacement | Array organization and operations |
| --- | --- |
| `optimized_key` | Replace both alternating slots with one dual-port 34-row array. Activate row `{slot,line}` with 17 populated rows in each decoder half and keep two independent read holds. |
| `optimized_query` | Keep one 128×128 array per slice. Move digital product inputs closer to its read latch. |
| `q_cim` | Within each of four 128×128 slices distribute eight 128×16 mats, each with a separate decoder, local sensing and four adjacent signed E2M1 lanes. Feed one common address to all eight. Account for K input, local Q delivery, quad and partial wires. |
| `optimized_candidate` | Each of eight 640×51 banks uses five depth tiles. Separate 32 rank columns from 19 ID columns. Read rank only for a split and ID only on live export. |
| `optimized_segmented_candidate` | The original `candidate_cim` record, preserved verbatim. Four independently decoded 8-column groups allow ordinary digital SRAM to activate one rank byte per split. Give these savings to the digital control. |
| `selected_candidate_cim` | Add 3-to-8 lane decode, bypass, control distribution, per-column precharge and sense enables, and selective output holds to that segmented control. Split activates one sense and one precharge enable per bank within an 8-column wordline. Scalar copy, append and retained writes enable full bypass. Export touches only the ID mat. |

Q-CIM is a distributed digital compute-in-memory organization with a local SRAM read in each product group. It uses no analog summation, free arithmetic, stock integer DCIM adder tree or added serial pulses. Keep all product, reduction, activity, K registers, scale paths, half-dot stages and control in the mapped subtotal. The four registered steps and one issue per cycle are conditional on the actual stage timing. A digital design with the same placement earns the same wire savings. Retain digital rank-bit selection, branch decisions, mask feedback, popcount, compaction and the separate 1R1W mask bank in all candidate alternatives. Only the observed record fields must be fresh during split and export. Scalar compaction refreshes the complete record. Independently verify any physical implementation against the RTL before using it as hardware.

### Conditional rank-column circuit

In `selected_candidate_cim`, three low rank bits and a split-mode control are captured with the address. The upper two bits select a byte as in the digital control. Each lane enable is full bypass OR (split AND decoded lane). A fanout-four distribution tree reaches every rank mat. An AND2 gates each precharger, sense amplifier and held rank output. [The circuit ledger](banks.py) uses NeuroSim NAND2 and DFF primitives for area, leakage, control switching and control delay. It retains the digital depth mux, internal route, full wordline and the external mapped rank selector. Drive the address and rank controls together on the issuing edge. Consume the selected bit with that group's mask one edge later. Do not advance the rank bit before the last outstanding group is consumed. Restore all column enables before a scalar operation. The ID-only path bypasses this extra control.

A disabled precharge command alone cannot prevent read disturb or later recharge of other bitlines on the selected wordline. The default therefore carries the entire byte's recharge energy, including an allowance for subsequent restoration. `sensitivities.json` exposes `isolated_candidate_cim[case]` with an ideal one-eighth recharge term. This optimistic bound assumes effective isolation at no additional cost. Neither scenario establishes bitline bias, column integrity, margin or recovery time. A real implementation must demonstrate safe inactive columns and meet the conditional response delay for split, copy and export. Keep a separate ordinary digital reference even if a compiler can provide the same column controls.

## Costs and event interface

`costs.json` schema 1 has `scenarios.low`, `scenarios.nominal` and `scenarios.high`. Each includes `sram.ROLE` and its alternative records, or `primitive` for an isolated bank. `--sweep` adds `primitives`. Each entry describes **one physical bank implementing the stated logical interface**. Multiply area and leakage by `count` once for shared cluster roles or per engine for private roles. Use the actual enabled instance count. Keep the common L2 once. Substitute entire bank totals. Do not add a digital credit for equivalent arithmetic or rank logic that remains mapped.

- Multiply accepted reads by `read_pj`. Use `writes × write_fixed_pj + enabled_bits × write_per_bit_pj` for masked writes. If bit counts are missing, `write_pj` assumes `write_bits` enabled per event, a half-word for metadata and full word elsewhere. Only driver and cell flips depend on the number enabled.
- For each split group use eight `split_read_pj` events, one mask read and one mask write in a completed pipeline. Subtract those eight candidate reads and each live export from total reads before pricing the remaining full-record copy reads. Multiply nonpadding accepted exports by `export_read_pj`. Use actual mask writes on an aborted drain. Never multiply aggregate bank counters by the instance count again.
- `events.EVENT.components_pj` includes the gated capture clock. For an ungated sensitivity, subtract `included_capture_clock_pj` per event and add `ungated_internal_clock_pj` per bank per cycle. Price external clock trees and macro pin loads separately. Convert standby to pJ as `leakage_uw × elapsed_microseconds`.
- `read_ps`, `write_ps`, `split_read_ps` and `export_read_ps` are conditional internal service bounds. Connect read delay to the actual downstream stage, check write recovery and include external setup, slew, load and clock uncertainty. `other_stage_wire_ps` bounds a separate Q datapath wire contribution. A failing stage needs a feasible clock or a new schedule.

The tests exercise model formulas, ledger dimensions, independent signed arithmetic and bank behavior. They are separate from RTL simulation, mapped timing and end-to-end trace validation.

## Attribution

The [NeuroSim DCIM V1.0 source](https://github.com/neurosim/NeuroSim/tree/38eedf926fc1a712df3627f36bb82b097ba6b9cb) carries Arizona State University and Prof. Shimeng Yu notices. Credit the [Georgia Tech team](https://github.com/neurosim/NeuroSim/blob/38eedf926fc1a712df3627f36bb82b097ba6b9cb/README.md) and [J. Lee, A. Lu, W. Li and S. Yu, IEEE TCAS-I, 2024](https://ieeexplore.ieee.org/abstract/document/10443264). The upstream noncommercial terms include [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Preserve upstream notices, attribution, conditions and disclaimer with redistributed source or binary materials, and identify changes. No upstream sources, patched copies or binaries are included here.
