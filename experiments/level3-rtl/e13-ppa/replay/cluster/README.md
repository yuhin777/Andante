# Replay captured cluster activity

These programs consume a trusted, pre-edge simulator trace and the
matching buffered structural Verilog. They preserve hierarchy during
parsing, resolve aliases and assign a compact index to each driver.
[The dense solver](../gates.cpp) remains the reference for the small
Folded boundary. The event solver visits affected logic in topological
order and applies register and memory changes on the next sample.

Use the [E7 driver](../../../e7-asic/README.md) to compare Baseline and Andante.
It combines the [ACT-B windows](actb.md#window-definitions) with the
physical clock loads. The manual procedures below describe the underlying
replay. Keep historical traces bound to their original configuration.

## Shared FP4 configuration

Build a fresh graph and capture for each arm. With synchronous L2 tags,
the Native and Andante clusters contain 111 and 143 SRAMs respectively.
The [E6 report](../../../e12-kernel-performance/report.py) includes
42 additional records for arrays with asynchronous read ports. Match
rows with `async_ports == 0` to `banks.tsv` as a multiset over the same measured interval.
Use the E6 conservation checks on complete, drained launches.

| E6 role | Mapped SRAM role |
| --- | --- |
| `l1_data`, `l2_data`, `l2tag` | `l1d`, `l2`, `l2tag` |
| `fold_q`, `fold_meta`, `fold_k` | `query`, `metadata`, `key` |
| `fold_candidate`, `fold_mask` | `candidate`, `masks` |
| `iram`, `smem`, `tmem` | Same names |

Each enabled hart has two shared K64 lanes under
`gen_fold.engine.scorer.g_lane`. Each lane contains two D32 query
banks. Andante reads each query half once per pair of adjacent keys.
The earlier single-key implementation read the low pair at issue and the
high pair five ticks later. Native beats use the arithmetic without reading query
or metadata SRAM. The scorer's physical energy therefore includes both
owners. Count each mapped gate once and keep the combined Tensor and
scorer cost when comparing arms. A breakdown by operation needs
owner-qualified activity.

## Inputs

* Use the unmodified `work/netlist.v` and `bound/banks.json` of a
  [verified cluster map](../../../../../openbpu4/asic/README.md). Check
  the buffered netlist SHA-256 against `reports/summary.json`, and the
  bank model against its staged digest. Only the pinned Yosys structural
  dialect and single-output mapped cells are supported. Unsupported
  syntax, unknowns driving a live input, clock rewiring, orphan inputs,
  multiple drivers and combinational cycles must fail.
* Use the bank catalog from the matching map. Register-based L2 tags
  leave 110 Native or 142 Andante SRAMs. A synchronous Tag adds one
  `OB4RAM_l2tag` to either arm. Its 512 rows each hold four 49-bit
  ways. The four mask pins select those ways from least to most
  significant. All other macros keep their byte-mask pin layout.
  Each enabled hart has four 128-bit query banks, two 512-bit key
  banks, eight 51-bit candidate banks and one 16-bit mask bank, all
  written as complete words. The last candidate mask pin covers three
  bits. One 64-bit metadata bank accepts mask `0x0f` or `0xf0` per
  write. IRAM writes full words. TMEM enables whole 32-bit cells.
  L1D, L2 data and SMEM support byte writes.
* Provide a JSON manifest with `inputs` and `outputs`. Each is an
  ordered array of `[name, bit_width]` pairs, with the clock omitted.
  The first named field occupies the most significant bits. The cluster
  port widths are 975 input and 4,214 output bits in total. The Folded
  case has 1,626 and 691. The same manifest and trace fields work with
  [the Folded generator](../README.md). For cluster use a passive
  snapshot from the original service harness. Capture both harts,
  reset edges, program preload, host waits and every launch without
  stitching together independent programs.
* By default supply ASCII hex records, one per edge, with three space-separated
  unsigned fields in the order `drive`, `expected & mask` and `mask`.
  Observe the low phase immediately before rising-edge evaluation.
  Keep all driven bits, including invalid payloads. Suppress comparison
  during reset. For AXI transactions qualify addresses and data by VALID
  even under stall, and qualify write data by byte strobe. Preserve the
  raw trace, model images, initial state, line count, comparison bit
  count, pin order and trace digest independently. For a verified
  ACT-B sparse XOR capture use `--xor` with the uncompressed trace.
  Preserve the original capture and Tag command checks.
* The interval `[BEGIN, END)` excludes only the intended warm-up.
  Always start the solver at sample zero. It includes the transition
  into BEGIN. Require `0 < BEGIN < END <= SAMPLES`. The seed is zero
  or one for unspecified register outputs and memory contents. Neither
  seed proves physical power-up behavior. The first reset edge must
  accept no transactions.

## Build and run

Start in this directory and use a fresh absolute `OUT` outside tracked
source. Supply absolute paths `NETLIST`, `BANKS`, `MANIFEST` and `TRACE`,
and integer sample bounds as above. Use the pinned ASIC environment
with Python 3.11 or later, C++17, POSIX file mapping and assertions
enabled. Run the small checks locally before processing large graphs.

```sh
python3 -B check_graph.py
python3 -B check_event.py

mkdir "$OUT"
for unit in graph event sinks; do
    "${CXX:-c++}" -std=c++17 -O3 "$unit.cpp" -o "$OUT/$unit"
done
python3 -B tables.py "$MANIFEST" "$BANKS" "$OUT/tables"
cd "$OUT"
top=openbpu4_cluster_top
./graph "$NETLIST" tables/cells.txt tables/pins.txt tables/banks.txt "$top" graph.txt
./event graph.txt "$TRACE" activity.txt 0 "$SAMPLES" "$BEGIN" "$END" banks.tsv
./sinks "$NETLIST" tables/cells.txt tables/pins.txt tables/banks.txt "$top" \
    repeat.txt activity.txt "$((END-BEGIN))" >receivers.tsv
cmp graph.txt repeat.txt
cmp graph.txt.counts repeat.txt.counts
```

For a Folded unit test use `openbpu4_fold_boundary` and the corresponding
port manifest. Compact net IDs differ from a Yosys flat JSON export.
Never substitute a counter file from a different numbering. Keep
the exact hashes of the source, tables, graph, activity and commands.
The full-cluster capture and its independent numerical oracle are
external inputs to these tools.

## Required cross-checks

1. Compare `graph.txt.counts` to the map inventory by type. Include both
   buffer passes and count each memory leaf once. Check the physical
   port geometry. Match expected checked bits and the complete PI
   transition and high counts to the capture using the same edge rule.
2. `activity.txt` holds a transition count and number of high samples
   for each graph ID. The reserved clock ID has no sampled square wave.
   `banks.tsv` lists role, reads, writes, enabled bits written and
   simultaneous read/write events for each physical bank. Disabled
   reads retain the previous output. Separate-address SMEM, TMEM and
   mask banks may read and write distinct rows together. Check all
   available role counts against independent observers. Keep partial
   writes when billing per-bit cost.
   In the synchronous Tag design each installation writes exactly one
   way. Read data holds on writes and idle edges. The graph repeats the
   nine address bits for the common read/write address, which receives
   one physical load per bit. Require one `l2tag` event row, 49 enabled
   bits per write and zero simultaneous accesses.
3. `receivers.tsv` records receiver kind, receiver, pin, driver class,
   pin count, summed transitions and summed high samples. Count clocks
   separately at two transitions per interval, with high time marked
   unavailable. Single-address SRAMs have only one physical address bus.
   Verify the sink census against the authenticated Liberty inputs,
   SRAM views and external ports. Aliased output bits each keep their
   own external load.
4. These are settled counts. They do not include cell internal power,
   leakage, real interconnect, clock distribution, pulse propagation or
   glitch energy. Pin-load energy must not be added again where the
   power tool already accounts for that load. A matching prefix cannot
   establish full-request power or gate coverage outside its interval.

## Reuse activity after mapped repairs

Run `python3 -B check_transfer.py "$OUT/tables"` from this source
directory. The test compares direct event replay with graph contraction
for two seeds, repeated module scopes, paired DDR delays and fanout
isolation. It also injects structural and activity errors. Use `--save`
with a new directory to inspect the miniature design.

Treat the original capture and its map as immutable. Record a trusted
JSON receipt with `netlist`, `graph`, `tc_sha256`, `bank_sha256` and
`sinks_sha256` (lowercase SHA-256 of uncompressed bytes), `steps`
(END minus BEGIN), `flops`, `comb` and `banks`. The last three fields
are the last three integers in the graph header. Match all of these
against the completed replay before using the receiver ledger.

Compile `transfer.cpp` with the same flags as `graph.cpp`. In `OUT`,
use the original netlist, the independently authenticated repaired map
and a fresh prefix. `SRC` points to this source directory.

```sh
STEPS=$((END-BEGIN))
pins=(tables/cells.txt tables/pins.txt tables/banks.txt "$top")
./transfer "$NETLIST" "$FIXED" "${pins[@]}" activity.txt "$STEPS" fixed
./sinks "$FIXED" "${pins[@]}" fixed.check fixed.tc "$STEPS" > fixed.tsv
cmp fixed.check fixed.graph
cmp fixed.check.counts fixed.graph.counts
python3 -B "$SRC/verify_transfer.py" "$NETLIST" "$FIXED" activity.txt \
  original.json banks.tsv fixed --post-sha256 "$FIXED_SHA" \
  --pre-sinks receivers.tsv --post-sinks fixed.tsv > transfer.json
```

Gate identity follows the structural instance walk. The only recognized
insertions are the repair generator's root isolation buffers and paired
DDR inverters. A changed functional instance, sink, clock, bank, order,
polarity or unsupported repair invalidates reuse. Rebuild all counts on
the post graph, complement dwell for an inverted output and keep the
original bank events. Compare a representative prefix from reset using
`--post-tc` and `--post-banks` with independently replayed post-map files.
A buffer changes its driver's load. Reprice the new graph even if the
counter proof succeeds. This proof applies only to synchronous settled
activity and says nothing about pulses or physical delays.

## Price a settled standard-cell trajectory

Use the pinned ASIC tool image and a fresh output directory. Supply a
receipt as above for the **same** map and counter file. For transferred
data use `post_netlist`, `post_graph` and `post_tc` in the three
corresponding receipt fields. Recompute the inventory from `fixed.graph`.
`STA_SHA` is the qualified binary hash in the original technology record.
The host needs GNU sort. Set `--top openbpu4_fold_boundary` for Folded
inputs. An ordinary integer width partitions compact driver IDs. A width
beginning with `@` limits a weighted count of context and target cells.
It is a resource heuristic and has no electrical meaning. When the first
coarse block exceeds the limit, the projector searches within that block
for a smaller group of targets. It stops with the target identifier and
required count if a single cone still exceeds the limit. Increase the
budget only if the host can fit the complete cone and its receivers.

```sh
python3 -B "$SRC/price.py" "$MANIFEST" "$BANKS" "$FIXED" fixed.tc \
  fixed.json "$OUT/priced" --sta-sha256 "$STA_SHA" --width @3520000
```

Use `--project-only` to inspect the graph, cell ownership, output
loads and SAIF without running OpenSTA. Use `--keep-parts` to retain
the large intermediates after successful pricing. The default keeps
hashes and removes each completed temporary part in the new destination.

For each target gate, preserve the transitive input cone up to primary
inputs, synchronous SRAM outputs or register Q. Preserve real receiver
pins on off-cone gates and add all SRAM and cluster-output loads. Only
target cells enter the bill. The reducer checks disjoint IDs, recovered
cell census and exact SAIF pin-name coverage including replicas. Scopes
are specialized module names. Repeated unspecialized names aggregate
when grouped by name.

The model uses 3333 ps, 0.70 V, 20 ps ideal clock and input slew, 1 fF
per SRAM input and 3.898 fF per external output. Treat the results as
an ideal-net scenario. For ACT-B, `price.py` produces the raw SAIF control.
Complete the [FF edge correction](ff-power.md) on every window before
using internal and leakage energy from the corrected `energy.json`.
Charge switching once from the complete receiver inventory including
clock pins at two transitions per tick. Cross-check its non-clock standard
inputs against `input_switch_uJ`. Do not also add `sta_output_switch_uJ`
or another clock charge. Price SRAM internal events and standby once
outside this ledger. Omit delivery terms already covered by receiver
loads. Keep off-chip service, wire RC, clock distribution and glitch
sensitivity explicit and separate.
