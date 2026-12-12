# E7. SM120 design-space exploration

Use the [unified RTX 5090 study](../hybrid/csa/) for the paper workload, shared controls and local results.

Keep design-space sweep definitions and result aggregation here. Reference the [model revision](../../../model/README.md) used in E4 and E5, and record the parameter overrides for each sweep point.

Record each supported workload shape and resource setting alongside its timing, bottleneck, and any applicable precision or selection-quality result. Identify representative design points for RTL.

## SRAM in-memory Top-K

[Andante-SM120](../../../doc/andante-sm120/README.md) uses one SRAM-based BCAM on every SM for prefix membership. Five workloads share the same Top-512 and Top-2048 datapath. The [bank comparison](../../../doc/andante-sm120/sram-cim-ppa.md) and the request scheduler answer different questions. Both bank types receive the same time budget in the model.

Use a fresh `RUN` directory outside the source tree. Run the following commands from the repository root with Python 3.10+ and assertions enabled.

### Threshold checks and native score replay

Use Verilator 5, Make and a C++17 compiler. The native replay also requires a CUDA toolkit and GPU supporting SM120a.

```sh
sel=experiments/level2-sm120/e07-design-space/sram-cim
python3 -B "$sel/check.py"
bash "$sel/run.sh" "$RUN/native" --native
python3 -B "$sel/check.py" "$RUN/native/cam.log"
python3 -B "$sel/check.py" "$RUN/native/sram.log" --flat 6 --mask-pair 2.5 --ram-pair 3
```

[run.sh](sram-cim/run.sh) lints and builds [radix_match.sv](sram-cim/radix_match.sv) twice. The [BCAM](sram-cim/match_bank.sv) registers 32 independent matches. The [ordinary SRAM](sram-cim/rank_bank.sv) returns 160 bits for external comparison. The script requires identical logs. Omit `--native` to run only the generated rank cases, or use `--scores FILE` to replay an existing stream. Set `JOBS` to change build parallelism.

The [native oracle](sram-cim/native.cu) compares two operand orientations at both K64 boundaries and checks ordered FP32 scores. The stream contains five arrays of 524,288 little-endian binary32 scores in [profile order](sram-cim/profiles.h). Each uses its own signed head weights, including the two H32 token scans. Replay the last suffix row at each of the three context lengths per profile. The [testbench](sram-cim/verify.cpp) predicts line accesses and checks cutoff, tie skip and software-compacted IDs against a full sort. Cases include every run size from 1 to 1,280 for both budgets, all eight first-run boundaries, poisoned padding, repeated ties, signed zero, stale records, stalls, reset and same-edge restart.

[check.py](sram-cim/check.py) checks storage, concurrent row ownership, first legal spare reuse and the five-phase packer calendar with known survivor masks. Given a replay log it also audits coverage and event bounds. N counts source lines, P packed mask groups, D digit reads and C search/write pairs. The four limits are break-even search-plus-write costs in plane-read units against flat ranks, packed planes, gated planes and ordinary SRAM. The CLI costs are hypothetical. Only the threshold stage and the behavioral bank interfaces have RTL here.

### Logic mapping

Use an OpenROAD-flow-scripts environment with Yosys, ABC and OpenSTA.

```sh
bash "$sel/map.sh" "$RUN/map"
```

[map.sh](sram-cim/map.sh) maps the logic around exactly one black-box bank, checks the retained instance and reports register-to-register setup under an ideal 1 ns clock. Defaults use the Nangate45 typical library and OpenSTA under `/OpenROAD-flow-scripts`. Override `LIBERTY`, `DRIVER` and `STA` together for another setup. Keep netlists and logs local. The screen excludes memory timing, physical wires and the rest of the engine.

### Request throughput

Set `E5` to the local, audited [operator confirmation](../e05-operator/prefill/native/protocol.md) directory containing `calibration.json`, `scored/by-input.csv` and its referenced raw runs. The [driver](sram-cim/ceiling.py) checks the join across five profiles, three lengths and three input offsets, including verified B=1 and matched steady cases. Stage only the resulting local service file with the source for remote model runs.

```sh
PYTHONPATH=. python3 -B "$sel/ceiling.py" --collect "$E5" --out "$RUN/services.json"
make -C model/sm120/runtime -j2 test
python3 -B -m unittest discover -s model/sm120/tests -t . -v
PYTHONPATH=. python3 -B "$sel/ceiling.py" --inputs "$RUN/services.json" --out "$RUN/schedule.csv"
```

The native interval uses the frozen steady policy at the recorded batch. Use B=1 medians for preparation plus recurring conversion and for mapping plus attention. Retain all three offsets per accelerated point. The five-profile sweep uses four warm and 32 measured populations of requests at each of nine scenarios. These are fixed-concurrency predictions on synthetic operator inputs. A common saturation point still needs verification.

The [v3 schedule](../../../model/sm120/runtime/prefill.hpp) extends the v2 header after `consumer_spill pack` with `prepare_cycles prepare_bytes producers`. Pack size counts adjacent tiles from one request. With `request_local=True`, `ready_rows=1024` and `fit_solo_waves=True`, all tiles of one request must publish before its native grid starts. A request has 128 eight-row tiles or 256 four-row control tiles. A pack may span producer waves. Preparation and a whole consumer grid serialize with each other. Both can overlap independent scans. Recycle each request only after its final consumer retires. Versions 1 and 2 retain the earlier schedules.

### Scheduling and traffic assumptions

Each SM can launch a tile. Favor consecutive tiles of one request so identical key lines can meet in L2. Preserve independent completion and fill unused SMs from the next prepared request. Order ERNIE's four and Kimi's three head CTAs by row to bring repeated KV reads together. Treat all other consumer behavior and arithmetic as common to both paths. The service duration remains the archived B=1 duration unless a scenario states otherwise. Measure the same optimized consumer on both arms before making deployment claims.

For W useful engine clocks and a native service budget S in µs, set the software issue limit to `min(170, 8 × ceil(1.05 W / (2,407 × S × 8)))`. This gives a small lead over the target native interval, rounding up to batches of eight producers. S is the median of preparation, conversion and attention totals across the three offsets of a given shape. Freeze the limit across scenarios except for unrestricted issue. The service inputs inform this policy, so the study is exploratory. A hardware implementation needs no workload table, site mask or rate estimator.

Use [the workload-specific traffic counts](../../../model/sm120/prefill.py) for the full L2 offer. Count every head pass, GLM tail and separate window. The nominal scenario charges 37.5% of index-key traffic externally for ERNIE, Kimi and Mistral and 40% of repeated KV bytes for ERNIE and Kimi. Charge all remaining traffic externally. The scheduler uses a request-weighted fraction per client and retains the cold DMA latency. This is a locality target. The model does not simulate cache tags, coalescing or inter-SM skew.

| Scenario | Assumptions |
| --- | --- |
| nominal | 2,407 MHz, full calibrated link rates, 160 sector credits, preparation offers half the reference external bandwidth at its solo service rate |
| unpaced | Permit all 170 producers, regardless of concurrent native work |
| cold | Charge every key and every KV pass externally |
| pair, quad | Set the three token profiles' external key shares to 50% and 25% respectively |
| pressure | 2,220 MHz, 90% link rates, 5% longer native stages and the high native throughput estimate |
| busy | Preparation offers the full reference external bandwidth |
| fast | Reduce ERNIE and Kimi mapping plus attention service by 25%. Subtract the same absolute time from the native interval |
| four_rows | Use four-row tiles and 320 credits with nine H32 or five H64 key slots to test extra history traffic |

Apply steady resource floors to the finite-window intervals, then add a 32 µs per-request allowance for submission and bookkeeping. See the [two ceilings](../../../doc/andante-sm120/sram-cim-ppa.md#throughput-ceiling). The main attainment is relative to all 170 producers with ideal overlap. No scenario assigns a throughput bonus to the location of the equality gates.

- `peak_scans` and `mean_scans` count scan bodies resident during the measured window, including memory stalls. The mean integrates active scans over elapsed model time before floors and the extra dispatch allowance. The metric excludes publication and does not imply full dot issue on every cycle.
- `slots` counts peak outstanding tiles including warmup. `correction_us` is the steady floor adjustment.
- `serial_us` permits all SMs to work on one request at a time without overlapping the stages. `separate_setup_us` moves preparation outside the overlap window. Report these alongside the native interval, the overlapped estimate and the full-external stress test.
