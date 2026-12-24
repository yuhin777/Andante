# OpenBPU4 ASIC screens

Use [E7](../../experiments/level3-rtl/e7-asic/README.md) for the two-core ASIC comparison.
The characterized candidate and mask memories apply only to C2.
Staging defines `OB4_FROZEN_C2` for mapping and simulation and records
`selector: frozen-c2` in `build.json`. The [streaming Indexer](../../doc/openbpu4/streaming.md)
needs its own memory characterization and bindings before any PPA study.

Run the staging commands at the repository root with Python 3.10 or newer.
Each job uses a new absolute directory outside the source tree. Keep generated
sources, device models, activity, logs and reports in the local run archive.
A fresh job consumes the current [RTL manifest](../rtl/files.f), the
[shared FPU recipe](../tools/prepare-fpu.sh) and the specified technology inputs.

The source can be a checkout with local edits or a standalone export.
`build.json` records the source root's own Git commit when available.
Its `head` is `null` for exports, including copies inside another repository,
or when Git metadata cannot be read. Use the manifest and original/bound RTL
hashes in `build.json` together with `inputs.json` to identify the actual
design. Automatic Vortex FPU preparation uses Git. For a Git-free job use a
trusted prebuilt FPU and its SHA-256 as described below.

## Prepare the models and jobs

The [Modified NeuroSim adapter](neurosim/) pins upstream sources by commit and
SHA-256 in [source.json](neurosim/source.json). Use an offline copy of the
listed NeuroSIM directory as `NEUROSIM` or replace `--source "$NEUROSIM"`
with `--download`. Set `VORTEX_SOURCE` to a local Vortex clone if available.
The adapter verifies every source before patching and compiling a temporary
copy with a C++17 compiler. Keep the upstream license and notices with the
materials. Run new PPA studies in the designated ASIC environment.

```sh
asic="$PWD/openbpu4/asic"
JOBS=$(mktemp -d)
python3 -B -m unittest discover -s "$asic" -v
python3 -B "$asic/memory.py" "$JOBS/models" --source "$NEUROSIM"
for arm in native andante; do
    python3 -B "$asic/flow.py" stage "$JOBS/$arm" cluster "$arm" \
        --banks "$JOBS/models/banks.json" --period-ps 3333
    (cd "$JOBS/$arm" && python3 -B flow.py verify)
done
python3 -B "$asic/flow.py" stage "$JOBS/barrier" barrier shared --period-ps 2000
```

For a retained campaign replace the scratch `JOBS` directory with a fresh
absolute archive path. To reuse a prepared arithmetic unit, pass
`--fpu PATH --fpu-sha256 EXPECTED` with the digest from the trusted preparation.
Compare the staged source and FPU hashes across both arms. A change in the
sampling fragments removed by [bind.py](bind.py) requires a binding review.
Check the associated enables, collision rules and output hold behavior whenever
their producer changes. Unrelated edits to the rest of a module are allowed.

| Target | Arm argument | Bank model |
| --- | --- | --- |
| cluster, smem, l2, tensor | native or andante | required |
| router, simt | native or andante | unused |
| barrier, tracker, vector | shared | unused |
| l1d | shared | required |
| engine, score, k64, slice | andante | required |

The two-core cluster has two native dot positions per core, a 128 KiB L2, the
attention profile, K32, Direct Fetch and Vector. Its `ENABLE_FOLD` parameter
selects the arm. For standalone `tensor`, use `native` for the original K64
lanes or `andante` for the interface to the shared lanes (`SHARE_FP4=1`).
In Andante the two K64 lanes belong to `score`, inside `engine`. Each `k64`
contains two `slice` instances. Each slice binds one 128 × 128-bit Q bank
and retains the independent K load, four-product registers, D16 sums and
activity logic. Use `cluster` for the complete cost and cross-module paths.

Both arms have 110 shared payload banks and one L2 Tag bank. Native uses
111 banks. Andante adds 16 per core for a cluster total of 143. L1D tags,
valid bits, replacement state, SIMT register files and all unbound storage
remain mapped logic.

The two-core L2 uses a single 512 × 196 synchronous Tag bank. A read
returns four 49-bit tags. Each write mask bit selects one entire way.
The port accepts either a read or a write on a rising edge. Its output
must retain the last row during **both writes and idle cycles**, including
while a request waits for a response slot or a free MSHR. Verify this
[contract](../../doc/openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#tag-port-and-installation)
before substituting a macro. Regenerate the bank model with the `l2tag`
entry for current cluster and L2 jobs.

Each engine has four Q banks, one metadata bank,
two K slots, eight 640 × 51-bit candidate banks and one 320 × 16-bit mask
bank. Each 1RW candidate bank stores the 32-bit rank and 19-bit ID in a
single word. A split reads all eight banks. Copy and live export read the
selected bank. Charge the full 51-bit access in each case. The 1R1W mask
bank reads group j while updating group j−1. Query rows merge serially.

The [Top-K bank](../rtl/folded/openbpu4_cim_topk_bank.sv) keeps the same
compute interface in both ASIC views. The binding replaces only the array
and its synchronous read register. Synthesis uses one `OB4RAM_candidate`
macro per instance and maps the local rank-bit selection and branch masks
to standard cells. The selector owns the mask SRAM. Use the generated
`reports/banks.tcl` for macro paths through the bank instances.

The functional bank model checks port collisions. The synthesis view emits
the corresponding macro pins. To lint the staged functional view, use
`-f files.f` with the top and parameters in `build.json`. Define
`SYNTHESIS` for the black-box view.

## Map and time

Transfer the whole job directory. Run inside it on the ASIC host. Use the
ORFS image digest in [technology.py](technology.py) or an extracted installation
selected by the absolute `OB4_ORFS` path. The tool audit checks the five RVT TT
NLDM libraries and their units and records the executable hashes. Keep one
cluster job per reservation.

```sh
python3 -B flow.py verify
python3 -B flow.py map
python3 -B flow.py sta
```

`run` executes both steps. Keep `reports/`, `work/`, `inputs.json` and the
staged inputs together. Mapping uses Yosys/slang, the full hierarchy,
`dfflibmap` and `abc -fast`. Two BUFx4 passes cover local and receiver loads
with a branch limit of eight. Each pass verifies byte-exact source recovery.
Both buffer populations contribute area. For a matched unbuffered control
supply `--raw` at staging.

### Size the paired K selector

For the standalone `score andante` target, add `--tune-keys` to the
[staging command](flow.py). Run `flow.py run` in the new job. The option
requires both default buffer passes. The [selector pass](key_select.py)
uses two inverters in place of two non-inverting stages on private K
control branches. Each internal tap must feed only its listed children.
The high K load driver also feeds the scale registers and uses a larger
NOR3. The RTL, clock constraint and number of registers stay unchanged.

Keep `work/buffered.v` and `reports/key_select.json` with the timing and
power evidence. The latter records each changed cell and both netlist
digests. The buffer area includes all added distribution stages, including
inverters. Compare total lane energy across maps since power reports
classify inverters as logic. Check transition, capacitance, pulse and
timing reports after sizing. The standalone option has no effect on
cluster mapping or the FPGA build.

### Produce the final cluster netlists

Use the same buffered map and closure procedure below on each arm. After
closure follow the [paired cluster recipe](frozen/README.md) for both
designs. It keeps the original Native graph unchanged and sizes the paired
selector on the shared scorer. Both clusters use the same continuously
running clock. Use the same netlist for timing, area and event replay.
No dedicated clock-gating cells are inserted.

### Complete a buffered cluster screen

After `sta` or `run`, run the following command inside the original job
directory. Use a fresh destination for each trial. The command keeps the
baseline intact and runs STA again at the **same staged period**.

```sh
python3 -B flow.py close "$PWD-closed"
```

To schedule graph work and memory-intensive STA separately, use these two
commands in place of the command above.

```sh
python3 -B flow.py close "$PWD-closed" --prepare-only
(cd "$PWD-closed" && python3 -B flow.py check-closure)
```

- `sta` seals the mapping summary and timing evidence in `reports/sta.json`.
  Both the summary and the build bind the netlist, bank views, technology
  files and constraints. Keep the whole job, including `inputs.json`.
- [Discovery](repair_checks.py) uses library violations and above-grid
  data arcs in the detailed reports. The separate uniform stress screen
  cannot trigger a repair. [Trace](repair_graph.py) joins bit aliases and
  hierarchical ports, then identifies the actual driver and every sink.
  A fresh mapping may have different names and loads.
- [Selection](repair.py) considers a single combinational Y output with a
  characterized BUFx6f load. Exclude clocks, top ports, constants, SRAM and
  ambiguous drivers. Bound both stages over rise/fall minimum and maximum
  loads and adjacent table knots, using every input slew row. A rejected
  site stays visible in the plan. Review any remaining violations.
- For a falling or rising hold failure on `ddr_bytes_i`, require matching
  endpoint sets in all four queries and prove both direct DFF D connections
  on the graph. Insert one INVxp67 and one INVx1 ahead of the two branches
  only for each failing bit. Other bits remain aliases. The flow rejects
  unexpected topology and already patched inputs.
- The destination has its own `work/netlist.v` and `reports/summary.json`.
  `reports/repair.json` records the observations, exclusions, selected sites,
  cell types, hold evidence and byte-exact reversal proof. `repair_um2` is
  separate from the initial two buffer passes and included once in
  `combined_um2`. `check-closure` compares the four endpoint sets to the
  baseline and writes `reports/closure.json`. Residual setup, hold, pulse,
  electrical, bank service or printed upper-range failures fail the screen.
  Inspect zero margins, lower-grid extrapolation and stress separately.
  Printed paths sample only part of the graph. Use routed clocks and nets
  for physical closure.
- Do not relabel a baseline SAIF with the new hash. Generate a new trace or
  independently prove graph contraction, map every counter and verify a
  direct replay before reusing activity. Account for the inverted high time,
  the extra input pins, and changes in slew, loads, internal and static power.

For an existing pre-receipt archive, restore the exact build, unmodified
mapping and original STA reports in a scratch directory. Independently
verify the mapping archive hash against the STA job inputs and check all
report hashes against the trusted run manifests. Use the **current**
`flow.py` by absolute path for both commands. Supply `--receipt-sha256`
to `close` only for this case. Its value is SHA-256 of UTF-8
`json.dumps(repair.receipt(reports), sort_keys=True)` from the independently
verified report set, including the mapping summary. If provenance is
incomplete, repeat `sta` on the verified baseline map instead. Successful
preparation alone establishes no timing or power result.

OpenSTA uses picoseconds and femtofarads. Check [constraints.tcl](constraints.tcl)
for the 100/0 ps max/min I/O delays, 20 ps non-clock input transition,
3.898 fF output loads and 50 ps setup uncertainty. Reset remains timed.
The ideal clock has a separate 20 ps transition to match the P0 library
lookup. STA, power and pre-CTS placement read the same constraints. The
default 3333 ps period leaves the independent memory service contract unchanged.

Check worst slack, WNS and TNS in `sta.log`, the separate register and I/O
reports, unconstrained endpoints, timing-table bounds, pulse and recovery
checks and electrical violations. Each cluster run queries IRAM-to-SMEM
paths and the DDR size bus for both setup and hold. DDR reports require
every bit to reach both cores, with matching endpoint sets across rising
and falling transitions and path modes. Inspect actual slacks separately.
The uniform stress limits are applied after the library checks. The primary
timing graph has ideal nets and clock latency. A standalone module cannot
establish the cluster frequency.

The SRAM proxy uses 7 nm, 0.70 V and 300 K. ASAP7 logic uses RVT TT, 0.70 V
and 25 °C. The model scenarios `--case low|nominal|high` vary circuit and wire
assumptions. Each timing-only SRAM cell has a fixed rising-edge read delay
including modeled delivery, 50 ps setup, 0 ps hold, 1 fF input capacitance and
20 ps output transition. These scalar assumptions lack slew/load dependence
and an independent fast hold corner. Review `bank_service_over_period` in
`reports/summary.json` for independent read and write feasibility. Treat a
nonempty list as a failed service screen. Keep the model wire partition
separate from extracted routing. The area summary adds charged cells and each
censused bank exactly once.

## Activity and physical checks

From the mapped job, `python3 -B flow.py power TRACE.saif SCOPE NETLIST_SHA256`
requires a gate-level SAIF trace from that exact final netlist. Use the hash
recorded at activity generation. The command checks graph identity and rejects
zero annotated pins. Compare `coverage.rpt` and `annotated.rpt` against the
expected pins, clock period, toggle counts, duty cycles and measured window.
Inspect unknowns, unannotated activity and per-cell totals. The report covers
mapped logic only. Unsupported RTL name matching, hidden activity defaults and
incomplete windows can invalidate a power comparison.

For one physical bank, [memory.energy_pj](memory.py) checks reads, writes,
written bits and concurrent service. It reports read, write and standby pJ
over a window of cycles at a period in ps. Standby uses µW × ps / 1e6.
Event costs include local capture. The query price removes the separately
accounted key, quad and partial transport estimates from the read event.
Charge those wires from their own activity or physical evidence once. Keep
any unmodeled clock, glitch and interconnect costs explicit. The scripts do
not automatically combine logic and memory into end-to-end energy.

For logic-only targets run `python3 -B flow.py physical` after mapping to
screen placement, CTS, hold repair and global routing in OpenROAD. Inspect
pin feasibility, congestion and electrical reports. SRAM-bearing targets
need reviewed macro LEFs and a wire partition before physical assessment.
The generated global-route netlist and SPEF belong to a separate graph.

## SRAM circuit tools

Use a separate clean working directory for each experiment. Provide licensed
ASAP7 160803 HSPICE model cards named `TT.pm`, `SS.pm` and `FF.pm`, ngspice
with OSDI support at `./ngspice` and BSIM-CMG 107 at `./bsimcmg.osdi`.
[spice/cards.py](spice/cards.py) verifies the source cards and translates
model selection without refitting device parameters. Preserve tool hashes,
model versions, solver options and input vectors. Keep Python assertions on.
Run the following commands in the corresponding job directories with the
absolute `asic` path above and the reserved CPU count `N`. The drivers reject
existing campaign ledgers and case directories to protect earlier evidence.

- Run `python3 -B "$asic/spice/cards.py"` for DC and FO4 sanity.
- Create `reports/` and run `python3 -B "$asic/column/suite.py" "$N"` for
  differential and full-swing 6T column sweeps. Append `light` for the small
  load sweep. Review convergence, retention, recovery and sampled voltages.
- Create `raw/` and a `cases.json` array of keyword arguments to
  [decoder.design](decoder/decode.py), for example
  `[{"arch":"mono","old":0,"new":127,"op":"read"}]`. Run
  `python3 -B "$asic/decoder/decode.py" "$N"`. Other organizations are
  `twin` and `mirror`. Inspect every record for errors and pulse validity.
- For paired accesses, supply `controls.json` keyed by organization, then
  `r` and `w`, then `wl`, `pc`, `en`, `ph` and `pb` as decoder waveform
  samples in [ps, V] order. Create `reports/`, run
  `python3 -B "$asic/column/chain.py" "$N"` and summarize with
  `python3 -B "$asic/column/check_chain.py" reports/data.jsonl`.

These schematic experiments use a 3333 ps stimulus and report circuit energy
in fJ. Reconcile driver and load boundaries before using circuit prices.
They provide no statistical yield or foundry sign-off guarantee.
