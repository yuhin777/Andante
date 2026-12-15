# Replay captured cluster activity

These programs consume a trusted, pre-edge simulator trace and the
matching buffered structural Verilog. They preserve hierarchy during
parsing, resolve aliases and assign a compact index to each driver.
[The dense solver](../gates.cpp) remains the reference for the small
Folded boundary. The event solver visits affected logic in topological
order and applies register and memory changes on the next sample.

## Inputs

* Use the unmodified `work/netlist.v` and `bound/banks.json` of a
  [verified cluster map](../../../../../openbpu4/asic/README.md). Check
  the buffered netlist SHA-256 against `reports/summary.json`, and the
  bank model against its staged digest. Only the pinned Yosys structural
  dialect and single-output mapped cells are supported. Unsupported
  syntax, unknowns driving a live input, clock rewiring, orphan inputs,
  multiple drivers and combinational cycles must fail.
* Provide a JSON manifest with `inputs` and `outputs`. Each is an
  ordered array of `[name, bit_width]` pairs, with the clock omitted.
  The first named field occupies the most significant bits. The cluster
  port widths are 975 input and 4,214 output bits in total. The Folded
  case has 1,626 and 691. The same manifest and trace fields work with
  [the Folded generator](../README.md). For cluster use a passive
  snapshot from the original service harness. Capture both harts,
  reset edges, program preload, host waits and every launch without
  stitching together independent programs.
* Supply ASCII hex records, one per edge, with three space-separated
  unsigned fields in the order `drive`, `expected & mask` and `mask`.
  Observe the low phase immediately before rising-edge evaluation.
  Keep all driven bits, including invalid payloads. Suppress comparison
  during reset. For AXI transactions qualify addresses and data by VALID
  even under stall, and qualify write data by byte strobe. Preserve the
  raw trace, model images, initial state, line count, comparison bit
  count, pin order and trace digest independently.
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
