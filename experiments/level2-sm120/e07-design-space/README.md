# E7. SM120 design-space exploration

Use the [unified RTX 5090 study](../hybrid/csa/) for the paper workload, shared controls and local results.

Keep design-space sweep definitions and result aggregation here. Reference the [model revision](../../../model/README.md) used in E4 and E5, and record the parameter overrides for each sweep point.

Record each supported workload shape and resource setting alongside its timing, bottleneck, and any applicable precision or selection-quality result. Identify representative design points for RTL.

## SRAM in-memory Top-K

[Andante-SM120](../../../doc/andante-sm120/README.md) uses one SRAM-based BCAM per equipped SM for prefix membership. Its two clients share the same Top-512 engine. The [bank comparison](../../../doc/andante-sm120/sram-cim-ppa.md) and the request scheduler answer different questions. Both bank types receive the same time budget in the model.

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

The [native oracle](sram-cim/native.cu) compares two operand orientations at both K64 boundaries and checks ordered FP32 scores. The stream holds two arrays of 131,072 little-endian binary32 scores for one synthetic query each at H=32 and H=64. Replay the last suffix row at each of the three context lengths per profile. The [testbench](sram-cim/verify.cpp) predicts line accesses and checks cutoff, tie skip and software-compacted IDs against a full sort. Cases include every run size from 1 to 512, shortened first runs, poisoned padding, repeated ties, signed zero, stale records, stalls, reset and same-edge restart.

[check.py](sram-cim/check.py) checks storage, first reuse and the five-phase packer calendar with known survivor masks. Given a replay log it also audits coverage and event bounds. N counts source lines, P packed mask groups, D digit reads and C search/write pairs. The four limits are break-even search-plus-write costs in plane-read units against flat ranks, packed planes, gated planes and ordinary SRAM. The CLI costs are hypothetical. Only the threshold stage and the behavioral bank interfaces have RTL here.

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

The native interval uses the frozen steady policy at the recorded batch. Use B=1 medians for preparation plus recurring conversion and for mapping plus attention. Retain all three offsets per accelerated point. The two-profile sweep uses four warm and 32 measured populations of requests. These are fixed-concurrency predictions on synthetic operator inputs. A common saturation point still needs verification.

The [v3 schedule](../../../model/sm120/runtime/prefill.hpp) extends the v2 header after `consumer_spill pack` with `prepare_cycles prepare_bytes producers`. Pack size counts adjacent tiles from one request. With `request_local=True`, `ready_rows=1024` and `fit_solo_waves=True`, all 128 tiles must publish before their native grid starts. A pack may span producer waves. Preparation and a whole consumer grid serialize with each other. Both can overlap independent scans. Recycle each request only after its final consumer retires. Versions 1 and 2 retain the earlier schedules.

| Scenario | Difference from nominal |
| --- | --- |
| nominal | 2,407 MHz, full calibrated links, preparation offers half the reference external bandwidth during its solo service, [profile-specific issue limits](../../../doc/andante-sm120/README.md#scheduling-for-throughput) |
| light, busy | Preparation offers one quarter or all of the reference bandwidth |
| pressure | 2,220 MHz, 90% link rates, 5% longer native stages and the high native throughput estimate |
| consumer | 20% longer consumer service with the original reference ceiling |
| uncapped | One producer on each of 170 SMs |
| half | Half the nominal active producer count at each point |

Charge the full index and gather offers externally. Add a scenario allowance of 32 µs per request after applying steady-state resource floors to finite-window intervals. See the [ceiling definition](../../../doc/andante-sm120/sram-cim-ppa.md#throughput-ceiling) for the all-SM reference. `correction_us` records the floor adjustment. `slots` counts peak outstanding tiles. `serial_us` uses the same issue cap as the corresponding overlap case. The uncapped serial control can use all 128 tiles of one request. `separate_setup_us` puts preparation outside the overlap window. Report the native, serial, separate and overlapped intervals together. None of the scenarios assumes faster arithmetic from in-memory matching.
