# E7. SM120 design-space exploration

Use the [unified RTX 5090 study](../hybrid/csa/) for the paper workload, shared controls and local results.

Keep design-space sweep definitions and result aggregation here. Reference the [model revision](../../../model/README.md) used in E4 and E5, and record the parameter overrides for each sweep point.

Record each supported workload shape and resource setting alongside its timing, bottleneck, and any applicable precision or selection-quality result. Identify representative design points for RTL.

## Digital SRAM-CIM

[Andante-SM120](../../../doc/andante-sm120/README.md) computes MXFP4 products and signed group sums in query SRAM on every SM. A second SRAM-CIM partitions 32 candidates per access and counts live rank bits for exact Top-k on all five cached-prefill workloads. A row reaching k+480 stops new launches of 16-key groups. In-flight results continue through the scorer. The amount of work depends on the stream of scores. This study connects the [arithmetic and selection contracts](../../../doc/andante-sm120/datapath.md) to the [throughput model](../../../doc/andante-sm120/sram-cim-ppa.md) using exact merge lengths at group boundaries.

Run from the checkout root with Python 3.10+, Verilator 5, Make and a C++17 compiler. Use a fresh local result directory in `RUN`. The native arithmetic check requires a CUDA toolkit and an SM120a GPU.

```sh
sel=experiments/level2-sm120/e07-design-space/sram-cim
bash "$sel/run.sh" "$RUN/replay" --native
PYTHONPATH=. python3 -B "$sel/check.py" "$RUN/replay"
```

- [run.sh](sram-cim/run.sh) lints and simulates the [Q macro slice](sram-cim/q_slice.sv) and [controller](sram-cim/shortlist.sv) with its [candidate SRAM-CIM](sram-cim/record_cim.sv) separately. Omit `--native` for standalone RTL tests. The slice covers every nibble pair, individual positions, stalls, resets, cancelled sums and address reuse. The selector covers both budgets, crossing the stop threshold on a launch edge, accepting in-flight results through the full reserve, simultaneous row merges, end priority, each final-group length after poisoning unused lanes, long common prefixes, signed zeros, large IDs, ties, interleaved rows, backpressure and resets during split, decision, copy and export.
- [native.cu](sram-cim/native.cu) uses two dependent native MXFP4 K64 instructions as the reference. Compare both FP32 boundaries against a grouped integer implementation, then compare the ordered weighted scores. Include cancellation and disjoint operands. The file contains synthetic finite data with distinct signed head weights. Eight query rows per [profile](sram-cim/profiles.h) share 524,288 keys. The CUDA model represents the numerical operations. It has no physical array timing.
- The replay file contains eight arrays of 524,288 binary32 scores per profile. [shortlist_test.cpp](sram-cim/shortlist_test.cpp) drives the last eight rows at each frontier. A full sort checks IDs. A heap predicts the lengths at each pause and at end. The RTL driver compresses the idle scorer clocks and takes the stop decision before the last three H32 or two H64 results per row. The [Python check](sram-cim/check.py) matches actual merge counts, pause counts, cycle totals and tails against RTL. It also checks every entry of `admissions.csv`, the archived full-row control. The grouped model reads `scores.bin` directly because changing when the cutoff advances changes subsequent admissions.
- For the [logic screen](sram-cim/map.sh) run `bash "$sel/map.sh" "$RUN/map"` in an OpenROAD-flow-scripts environment. The script uses Yosys, ABC and OpenSTA with Nangate45 typical cells and an ideal 2 ns clock. Override `LIBERTY`, `DRIVER` and `STA` for another setup. Check that one [record macro](sram-cim/record_cim.sv) remains as a black box. Only controller register paths are timed. The array, masks, population counter, latch and local comparison are excluded.

## Selected 512 Ki comparison

Use [compare.py](sram-cim/compare.py) to run the nominal [Andante-SM120 schedule](#request-throughput) for DeepSeek CSA, ERNIE and Kimi at eight active requests. These examples were selected after inspecting an earlier sweep. Each request appends 1,024 causal BF16 rows to a private 523,264-token prefix. Count work through the final latent output and required CSA LSE. Exclude initial prefix construction and output projection.

From the checkout root, set `E5` to the corrected, audited [RTX 5090 confirmation](../e05-operator/prefill/native/protocol.md) directory. Use a fresh `RUN` for outputs and the [checked replay](#digital-sram-cim) in `$RUN/replay`. The selected simulation needs only `scores.bin` from that replay. It uses the existing C++17 runtime and Python 3.10+ standard library.

```sh
sel=experiments/level2-sm120/e07-design-space/sram-cim
export PYTHONPATH=.
python3 -B "$sel/test_compare.py"
python3 -B "$sel/compare.py" --e5 "$E5" --replay "$RUN/replay" \
    --save-schedule "$RUN/selected.csv"
python3 -B "$sel/compare.py" --e5 "$E5" --schedule "$RUN/selected.csv" --csv
```

For a separate simulation host, run `ceiling.py --collect` as shown [below](#request-throughput). Transfer the resulting services and replay and replace `--e5 "$E5"` with `--inputs "$RUN/services.json"`. Regenerate older services to include the native index median and steady policy. The representative clock still uses all 45 confirmation records. Only the nine nominal cases are scheduled.

For each profile and offset (200000, 300000, 400000), use the separate medians of 21 marked B=1 serial samples. Let P, I and A denote `first_qk_us`, `index_us` and `map_attention_us`. Use the measured B=8 pipeline rate over the 32-epoch completion window as the denominator for both comparisons.

```text
native estimate (rows/s) = 1,024 × 10⁶ / (P + I + A)
measured rate (rows/s)   = median(completed rows × 10⁶ / window_us)
Andante rate (rows/s)    = 1,024 × 10⁶ / estimated_us
speedup                  = Andante rate / measured rate
```

The indexer replaces I. Charge recurring conversion once alongside P and reuse A from the same offset. The simulator includes the resource limits and dispatch allowance in `estimated_us`. The command rejects missing or duplicate cases and any absolute native error above 5%. This retrospective check applies only to the native estimate.

The table reports median rates in thousands of completed rows/s, maximum absolute native error and the median of the three **paired speedups**. Use `--csv` for rates in rows/s, stage times in µs and signed and absolute errors per offset. The `--schedule` option also accepts a full E7 schedule. It checks inputs, clock, traffic and resource limits without replaying scores. Rerun `--replay` after a change to timing, calibration or score data. All three offsets use the same synthetic score streams per profile. These projections assume the [shared clock and traffic fractions](#scheduling-and-traffic-assumptions).

## Request throughput

Set `E5` to the audited [operator confirmation](../e05-operator/prefill/native/protocol.md) directory containing `calibration.json`, `scored/by-input.csv` and its referenced raw runs. Stage the resulting service file and the replay directory with the source for remote simulation.

```sh
PYTHONPATH=. python3 -B "$sel/test_ceiling.py"
PYTHONPATH=. python3 -B "$sel/ceiling.py" --collect "$E5" --out "$RUN/services.json"
make -C model/sm120/runtime -j2 test
python3 -B -m unittest discover -s model/sm120/tests -t . -v
PYTHONPATH=. python3 -B "$sel/ceiling.py" --inputs "$RUN/services.json" \
    --replay "$RUN/replay" --out "$RUN/schedule.csv"
```

Use the measured steady native policy at the recorded batch. Use single-request medians for preparation, conversion and the attention consumer. Keep all three input offsets at each length. The [driver](sram-cim/ceiling.py) repeats one native-checked set of eight synthetic queries across 128 tiles, applying the exact per-row bound at each position. The three native offsets share the same selector trace. The score sample is independent of the E5 hidden rows. Compare paired ratios before aggregating offsets.

The [v4 scheduler](../../../model/sm120/runtime/prefill.hpp) adds `join_cycles` after the v3 fields `prepare_cycles prepare_bytes producers`. Use 170 producers and one pack of 128 tiles per request. Each producer becomes free after its own ID writes retire. The last writer starts a single request completion event. A native grid begins only after that event and main inputs are ready. Permit refill from a second prepared request during the first request's scans and join. Native preparation and attention serialize with each other. Recycle a request after its final consumer retires. The [functional reference](../../../model/sm120/frontend/dma.py) covers cancellation and failure while the throughput model assumes success.

The [group replay](../../../model/sm120/frontend/prefill.py) samples one continuous prefix per profile up to the last group of each tile. The five mappings place all per-row tails within that group. Each earlier pause counts every row at or above the watermark after the pipeline drains. Capture the final residuals separately for each frontier. The driver rejects extra DMA gaps that could move a crossing ahead of launch. Such points require replay at the delayed issue times.

### Scheduling and traffic assumptions

The nominal indexer runs at the representative RTX 5090 SM clock. For each E5 confirmation record, `--collect` takes `after["clocks.sm"]` from the measured common-batch case and saves it as `sm_mhz`. Use the median of all 45 snapshots for every workload and matched comparison. Regenerate older service files with `--collect` to include these snapshots. The model assumes that the added hardware can sustain this clock without reducing native throughput. The snapshots sample a dynamic clock and provide no timing guarantee for the SRAM-CIM arrays.

Keep `board.mhz` as the time base for calibrated delays. Convert launch, L2 and DRAM latency to indexer cycles with `ceil(reference_cycles × indexer_mhz / board.mhz)`. Keep the measured native times and link rates in µs and GB/s unless a scenario explicitly changes them.

All cases use four warm and 32 measured populations. Reserve 136 sector credits. Model direct writes into four slots, four load edges per key, a 48-edge scorer tail per stop or end, one command and eight row checks, all actual merges and ID export. With latency L in local clocks, reserve L for the last data acknowledgement and L+1 once per request for launch completion. Launch bookkeeping uses reserved service. It generates no separate tile status traffic. Add a 32 µs submission and bookkeeping budget after taking the resource floors. Report the modeled interval alongside serialized execution and the case with preparation outside the overlap window.

Count every [logical traffic offer](../../../model/sm120/prefill.py) on L2. Include GLM expansion and tail, separate windows, head passes and CSA LSE. Offer preparation traffic at half the reference external rate over the reference setup duration. Charge all bytes externally except for two locality assumptions. On ERNIE, Kimi and Mistral 37.5% of index-key bytes reach DRAM. On ERNIE and Kimi 40% of main KV visits reach DRAM. These fractions assume reuse by neighboring scans and adjacent head CTAs. No cache tag simulation establishes them.

| Case | Change from the nominal input |
| --- | --- |
| nominal | Representative SM clock, calibrated link rates, sampled group stops and one request join |
| relaxed, half_rate, fast_clock | Fixed controls at 1,500, 1,000 and 2,407 MHz respectively. The historical labels preserve CSV compatibility. |
| cold | Charge every key and every main KV visit externally |
| pressure | 1,500 MHz, 90% link service, 5% longer native stages and the high native throughput estimate |
| previous | [Full-row freeze](https://github.com/yuhin777/Andante/blob/0f5c6577b4da86de5f9c7dba948d63d2b246acff/doc/andante-sm120/sram-cim.md) and v3 per-tile publication at the nominal clock |
| group_only | Change the previous path to group stops, retaining v3 publication |
| scalar | Use scalar merge timing at the nominal clock with the same group admissions |
| split2 | Space Top-k group issues two clocks apart, retaining both response stages |
| descending | No post-seed writes |
| all_pass | Every candidate admitted, as for all ties or a rising stream |

`peak_scans` and `mean_scans` measure scan bodies including stops. `engine_us` includes final drain, export and writer retirement. The request join holds no engine. `joins` counts completed events including warm-up. `pauses` counts nonfinal group stops per request. `stop_cycles` includes each pause's tail, command, checks and merges. The previous control uses its original full-merge cost. `drain_cycles` counts final merges only. Compare previous, group_only and nominal at matching offsets to separate the two changes. `attainment` uses the ideal at the stated frequency. For the [matched Top-k comparison](../../../doc/andante-sm120/sram-cim-ppa.md#top-k-controls), divide scalar service time by nominal service time for each profile, length and offset. Keep this ratio distinct from speedup over the native GPU. These are fixed-concurrency synthetic projections. Retain adverse cases. Report no physical speedup or energy attribution without a matched implementation.
