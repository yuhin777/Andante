# E7. SM120 design-space exploration

Use the [unified RTX 5090 study](../hybrid/csa/) for the paper workload, shared controls and local results.

Keep design-space sweep definitions and result aggregation here. Reference the [model revision](../../../model/README.md) used in E4 and E5, and record the parameter overrides for each sweep point.

Record each supported workload shape and resource setting alongside its timing, bottleneck, and any applicable precision or selection-quality result. Identify representative design points for RTL.

## Digital SRAM-CIM

[Andante-SM120](../../../doc/andante-sm120/README.md) computes MXFP4 products and signed group sums in query SRAM on every SM. A second SRAM-CIM partitions 32 candidates per access and counts live rank bits for exact Top-k on all five cached-prefill workloads. A full row stalls the scorer. The amount of work depends on the stream of scores. This study connects the [arithmetic and selection contracts](../../../doc/andante-sm120/datapath.md) to the [throughput model](../../../doc/andante-sm120/sram-cim-ppa.md) using explicit post-seed append counts.

Run from the checkout root with Python 3.10+, Verilator 5, Make and a C++17 compiler. Use a fresh local result directory in `RUN`. The native arithmetic check requires a CUDA toolkit and an SM120a GPU.

```sh
sel=experiments/level2-sm120/e07-design-space/sram-cim
bash "$sel/run.sh" "$RUN/replay" --native
PYTHONPATH=. python3 -B "$sel/check.py" "$RUN/replay"
```

- [run.sh](sram-cim/run.sh) lints and simulates the [Q macro slice](sram-cim/q_slice.sv) and [controller](sram-cim/shortlist.sv) with its [candidate SRAM-CIM](sram-cim/record_cim.sv) separately. Omit `--native` for standalone RTL tests. The slice covers every nibble pair, individual positions, stalls, resets, cancelled sums and address reuse. The selector covers both budgets, each final-group length after poisoning unused lanes, long common prefixes, signed zeros, large IDs, ties, interleaved rows, backpressure and resets during split, decision, copy and export.
- [native.cu](sram-cim/native.cu) uses two dependent native MXFP4 K64 instructions as the reference. Compare both FP32 boundaries against a grouped integer implementation, then compare the ordered weighted scores. Include cancellation and disjoint operands. The file contains synthetic finite data with distinct signed head weights. Eight query rows per [profile](sram-cim/profiles.h) share 524,288 keys. The CUDA model represents the numerical operations. It has no physical array timing.
- The replay file contains eight arrays of 524,288 binary32 scores per profile. [shortlist_test.cpp](sram-cim/shortlist_test.cpp) drives the last eight rows at each frontier. A full sort checks IDs. A heap predicts the moments at which the RAM fills. [check.py](sram-cim/check.py) independently checks every exported admission count and joins the final-tile counts with the cycle logs.
- For the [logic screen](sram-cim/map.sh) run `bash "$sel/map.sh" "$RUN/map"` in an OpenROAD-flow-scripts environment. The script uses Yosys, ABC and OpenSTA with Nangate45 typical cells and an ideal 2 ns clock. Override `LIBERTY`, `DRIVER` and `STA` for another setup. Check that one [record macro](sram-cim/record_cim.sv) remains as a black box. Only controller register paths are timed. The array, masks, population counter, latch and local comparison are excluded.

## Request throughput

Set `E5` to the audited [operator confirmation](../e05-operator/prefill/native/protocol.md) directory containing `calibration.json`, `scored/by-input.csv` and its referenced raw runs. Stage the resulting service and admissions files with the source for remote simulation.

```sh
PYTHONPATH=. python3 -B "$sel/ceiling.py" --collect "$E5" --out "$RUN/services.json"
make -C model/sm120/runtime -j2 test
python3 -B -m unittest discover -s model/sm120/tests -t . -v
PYTHONPATH=. python3 -B "$sel/ceiling.py" --inputs "$RUN/services.json" \
    --admissions "$RUN/replay/admissions.csv" --out "$RUN/schedule.csv"
```

Use the measured steady native policy at the recorded batch. Use single-request medians for preparation, conversion and the attention consumer. Keep all three input offsets at each length. The [driver](sram-cim/ceiling.py) repeats one native-checked set of eight synthetic queries across 128 tiles, applying the exact per-row bound at each position. The three native offsets share the same selector trace. The score sample is independent of the E5 hidden rows. Compare paired ratios before aggregating offsets.

The [v3 scheduler](../../../model/sm120/runtime/prefill.hpp) extends the v2 header after `consumer_spill pack` with `prepare_cycles prepare_bytes producers`. Pack size counts adjacent tiles from one request. All 170 engines are eligible. Keep each request's 128 tiles together in issue order and fill free sites from the next request. Require all 128 publications before starting its native grid. Native preparation and attention serialize with each other and can overlap independent scans. Recycle a request only after its final consumer retires. Earlier protocol versions remain available for archived studies.

### Scheduling and traffic assumptions

All cases use four warm and 32 measured populations. Hold native durations in microseconds while varying the local engine clock. Scale the input latency in clocks to preserve absolute service time. Reserve 136 sector credits. Model direct writes into four slots, four load edges per key, a 48-edge scorer tail and all selection pauses. Add a 32 µs submission and bookkeeping budget after taking the resource floors. Report the modeled interval alongside serialized execution and the case with preparation outside the overlap window.

Count every [logical traffic offer](../../../model/sm120/prefill.py) on L2. Include GLM expansion and tail, separate windows, head passes and CSA LSE. Offer preparation traffic at half the reference external rate over the reference setup duration. Charge all bytes externally except for two locality assumptions. On ERNIE, Kimi and Mistral 37.5% of index-key bytes reach DRAM. On ERNIE and Kimi 40% of main KV visits reach DRAM. These fractions assume reuse by neighboring scans and adjacent head CTAs. No cache tag simulation establishes them.

| Case | Change from the nominal input |
| --- | --- |
| nominal | 2,000 MHz scenario, calibrated link rates and sampled post-seed appends |
| relaxed, half_rate, fast_clock | 1,500, 1,000 and 2,407 MHz respectively |
| cold | Charge every key and every main KV visit externally |
| pressure | 1,500 MHz, 90% link service, 5% longer native stages and the high native throughput estimate |
| scalar | Use the preceding scalar selector timing at the same nominal clock and admissions |
| split2 | Space Top-k group issues two clocks apart, retaining both response stages |
| descending | No post-seed writes |
| all_pass | Every candidate admitted, as for all ties or a rising stream |

`peak_scans` and `mean_scans` measure resident scan bodies including stops, excluding publication. `engine_us` is the steady residency floor including publication. `stop_cycles` and `drain_cycles` sum the full and final merge costs over a request. `attainment` uses the ideal at the stated frequency. For the [matched Top-k comparison](../../../doc/andante-sm120/sram-cim-ppa.md#top-k-controls), divide scalar service time by nominal service time for each profile, length and offset. Keep this ratio distinct from speedup over the native GPU. These are fixed-concurrency synthetic projections. Retain adverse cases. Report no physical speedup or energy attribution without a matched implementation.
