# Compare complete cluster requests and recurring launches

Use the [E7 driver](../../../e7-asic/README.md) for the complete two-core comparison.
It applies the physical clock loads to the activity ledger before reporting
power. The manual commands below document the underlying replay and its
original clock assumptions.

Use this recipe for the synchronous L2, shared FP4 two-core cluster.
It takes a verified ACT-B request pair for each design, prices two
overlapping windows and continues the same gate state into idle. Use
the [cluster model and pricing assumptions](README.md) for all windows.

## Inputs and controls

Start in this directory. Use Python 3.11 or later with assertions enabled,
C++17, GNU sort and the [pinned ASIC environment](../../../../../openbpu4/asic/README.md).
Keep absolute paths to the following inputs.

- `CAP_N` and `CAP_A` are validated, continuous full captures. Each directory
  contains `cluster.bin.gz`, `ports.json`, `result.json`, `ledger.json`,
  `markers.tsv`, `host.log` and `reference.json`. The comparison requires
  matching `active_revision`, `input` and `service` digests in the two
  capture references. Verify the workload, inputs, output oracle
  (`oracle.log`), RTL revision and capture manifests before reuse. For the
  E7 comparison match CSA 24 Ki, D128, H16, R4, both requests and the
  absolute service schedule. Timing markers alone cannot prove numerical
  correctness or input identity.
- `MAP_N` and `MAP_A` hold the corresponding STA-qualified repaired maps.
  Each needs `inputs.json`, `build.json`, `reports/summary.json`,
  `reports/repair.json`, `work/netlist.v` and `bound/banks.json` in the
  original job layout. Retain the STA and closure
  evidence externally. Both maps must use the same bank model.
- `STA_SHA` is the OpenSTA binary digest from the trusted technology
  record. `OUT` is a new local directory outside tracked source. Keep
  commands, source revision, tool and input digests with the run record.

The supported ABI has four reset samples, a 3333 ps core period and
5000 ps external slots. A sparse record starts with a little-endian
16-bit count followed by sorted pairs of a 16-bit word index and 32-bit
nonzero XOR delta. Concatenate the individually word-padded drive,
observed and mask vectors, least significant word first. Decode from
zero and apply the mask only for comparison. Keep invalid payload bits.

## Run one replay per design

```bash
set -eu
mkdir "$OUT"
cmp "$MAP_N/bound/banks.json" "$MAP_A/bound/banks.json"

replay_arm() {
    local arm="$1" capture="$2" map="$3"
    local events="$OUT/$arm-events" prices="$OUT/$arm-prices"
    local raw="$OUT/$arm-saif" timing="$OUT/$arm-timing"
    python3 -B actb.py "$capture" "$map" "$events"
    mkdir "$prices" "$raw"
    for window in pair stage idle; do
        python3 -B price.py "$events/pins.json" "$map/bound/banks.json" \
            "$map/work/netlist.v" "$events/$window/activity.tc" \
            "$events/$window/measure.json" "$raw/$window" \
            --sta-sha256 "$STA_SHA" --width @3520000
    done
    python3 -B ff_timing.py "$map/work/netlist.v" "$events/tables" \
        "$events/pair/activity.tc" "$raw/pair/energy.json" "$timing"
    for window in pair stage idle; do
        python3 -B ff_power.py "$raw/$window/energy.json" \
            "$events/$window/activity.tc" "$timing" "$raw/pair/work/SEQ.lib" \
            "$prices/$window" --window "$window" --detail
    done
}
replay_arm native "$CAP_N" "$MAP_N"
replay_arm andante "$CAP_A" "$MAP_A"

python3 -B compare.py \
    --native "$OUT/native-events" "$OUT/native-prices" \
    --andante "$OUT/andante-events" "$OUT/andante-prices" \
    --banks "$MAP_N/bound/banks.json" --output "$OUT/comparison"
```

`actb.py` writes `windows.json` after all checks and receiver passes
succeed. Each window has separate `activity.tc`, `banks.tsv`,
`receivers.tsv` and `measure.json`. Reuse completed event directories
when rerunning pricing or comparison. Use a new destination for each
attempt. Each arm uses three independent OpenSTA controls, one shared extraction
of FF electrical context, and three [edge-based reductions](ff-power.md).
The correction uses the original activity order and uncompressed counts.
Keep each raw price immutable. A matched campaign with those inputs needs
only the last two commands per arm, followed by the comparison.
Use `compare.py --saif-only` with both raw price directories only to
reproduce the original control. A mixed comparison fails.

## Window definitions

| Output | Native | Andante | Request denominator |
| --- | --- | --- | --- |
| `pair_measurement` | A and B | Scan A, Mixed, Attend B | Two completed requests |
| `steady_estimate` | B | Mixed, Main A plus Index B | One request equivalent |
| `idle` | Drained after B | Drained after Attend B | None |

All bounds are half-open pre-edge sample indices. `windows.py` checks
launch markers against host JOIN records, the admission ledger and
capture metadata. The pair starts at host tick zero and ends after the
last status read. The second launch starts at its host start and ends
at `status_end`, including clear, preload, service waits, synchronization
and completion polling. Add the reset length to convert ticks to samples.
Mixed spans parts of two requests. Its cost estimates a recurring
pipeline interval and cannot establish single-request latency.

The solver starts at sample zero with seed zero. `--stage FIRST LIMIT DIR`
takes two counter snapshots, removes the unelapsed high-time contribution
and subtracts the prefix. This includes the incoming transition at FIRST.
Pending flops, SRAM responses and memory contents continue across cuts.
The solver checks primary inputs independently. The wrapper checks IRAM
preloads and L2 Tag events against the selected launches.

`--idle RESET_SAMPLES WARMUP SPAN DIR` continues after the last captured
edge. The clock runs and platform reset stays deasserted. The host
holds run and preload inactive. This asserts the normal run-qualified
local core reset. DONE exposes latched core and engine idle flags.
Check those flags, cache drains, error status, outstanding AXI counts,
the absence of valid traffic and actual bank activity. Keep
inactive payloads and advance READY with the same absolute service phase.
Both IRAMs still read every tick. Other banks must remain disabled.
`--warmup` controls settling ticks excluded from the baseline. Each of
three successive blocks spans `--idle-steps` ticks, a positive multiple
of the 175000-tick READY period. The engine requires identical per-net
transitions, high counts and per-bank events across all three blocks,
stable qualified outputs, no flop transitions in measured blocks and
no pending changes at each boundary. Keep `idle/stability.tsv` and price
one verified block. Exclude platform reset and partially idle launches.

## Accounting and interpretation

Following [Virgo, ASPLOS 2025, p. 11 and Sections 6.1.2 and 6.2](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf#page=11),
subtract each design's own fully idle power over the exact duration of
each running window. The boundary here is the complete E7 cluster.
The ideal-net model excludes off-chip energy, clock distribution,
wire RC and glitches. The clock-pin charge and enabled SRAM accesses
remain present during idle.

- Total power includes dynamic power (cell internal, switched loads and
  memory events) and leakage (cells and SRAM standby). Idle power also
  includes both terms. Active power is `P_total - P_idle`.
- With mW and ms, `E_active = E_total - P_idle * time_ms` in µJ.
  Divide each energy by the request denominator. Efficiency in requests/J
  is `1e6 / energy_uJ_per_request`. Use the independent stage counts for
  the recurring estimate. Never scale pair activity by a time fraction.
- Keep signed active differences, including changes in state-dependent
  leakage and internal power. Investigate negative values using the
  corresponding terms, clock and enable counts and idle proof. Ratios
  requiring positive energy are blank for nonpositive inputs. Active
  energy measures the increment above parked operation. It cannot
  predict the energy of hardware with clock gating inserted.

`idle.csv` gives clock-running power and energy for one verified idle block.
`systems.csv` and `modules.csv` give both conventions, idle shares and
per-request costs. `ledgers.json` retains window provenance and the
physical terms per owner. The SIMT owner includes its register file.
Vector and TMEM are separate from Tensor. The scorer owns the shared
FP4 lanes even during native MMA on Andante. Combine Tensor and scorer
when interpreting shared arithmetic. The selector owns Top-K storage.
Each physical cost occurs once. The nominal bank model excludes wires
already charged through receivers.

`savings.csv` uses Native minus Andante per request. Savings percentages
divide by Native energy. Efficiency ratios divide Native energy by
Andante energy. With idle powers `pN, pA` and durations per request
`tN, tA`, the baseline contribution splits exactly into a duration effect
`(pN + pA) * (tN - tA) / 2` and an idle-power effect
`(pN - pA) * (tN + tA) / 2`. Adding the active difference recovers the
total difference.

## Local regression

```sh
python3 -B check_graph.py
python3 -B check_event.py
python3 -B check_windows.py
SEQ_LIB="$OUT/native-saif/pair/work/SEQ.lib" \
    python3 -B -m unittest check_markers check_ledger check_power check_ff
```

With both verified campaign directories available, run
`python3 -B check_archive.py "$ACTB" "$ACTIVE"`. This optional read-only
check expects a complete ACT-B archive and its linked idle extension,
each with `SHA256SUMS`, job evidence under `results/` and reference
ledgers under `analysis/`. It verifies the manifests, reconstructs cuts,
checks activity digests and repeated idle blocks, rebuilds the six
historical SAIF ledgers and compares the signed CSV fields. It runs neither gate
simulation nor OpenSTA. Keep all measured outputs, traces, priced
files, logs and reports in the local [E7 archive](../../../e7-asic/README.md).
