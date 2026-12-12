# E7. SM120 design-space exploration

Use the [unified RTX 5090 study](../hybrid/csa/) for the paper workload, shared controls and local results.

Keep design-space sweep definitions and result aggregation here. Reference the [model revision](../../../model/README.md) used in E4 and E5, and record the parameter overrides for each sweep point.

Record each supported workload shape and resource setting alongside its timing, bottleneck, and any applicable precision or selection-quality result. Identify representative design points for RTL.

## SRAM in-memory Top-K

The [architecture](../../../doc/andante-sm120/sram-cim.md) keeps the SM120 scorer and performs prefix equality in a small SRAM-based BCAM. The [comparison plan](../../../doc/andante-sm120/sram-cim-ppa.md) defines the ordinary controls and what requires a physical macro. The experiment is standalone. Give each run a fresh output directory outside the source tree.

### Threshold checks

Use Python 3.9+ with assertions enabled for the schedule checks. For RTL use Verilator 5, a C++ compiler and Make. From the repository root run

```sh
cd experiments/level2-sm120/e07-design-space/sram-cim
scratch=$(mktemp -d)
python3 -B check.py
bash run.sh "$scratch/rtl"
```

[run.sh](sram-cim/run.sh) lints and builds [radix_match.sv](sram-cim/radix_match.sv) with two values of `USE_CAM`. The [BCAM](sram-cim/match_bank.sv) registers 32 independent matches. The [SRAM](sram-cim/rank_bank.sv) registers 160 bits and the controller compares them after bank selection. The script requires identical test logs. Change `JOBS` to set build parallelism.

The [testbench](sram-cim/verify.cpp) predicts each line access from the numerical cutoff, checks the threshold and tie count and compares software-compacted IDs with a full sort. It covers every run size from 1 through 768 for both budgets, poisoned padding lanes, signed zeros, stale records, long and random stalls, reset during service and same-edge completion and restart. The rank plane can change its response during a pause. The controller must capture any pending read once.

### Native score replay

From the same directory on an SM120a GPU with a supporting CUDA toolkit, run

```sh
bash run.sh "$scratch/native" --native
python3 -B check.py "$scratch/native/cam.log"
python3 -B check.py "$scratch/native/cam.log" --flat 6 --mask-pair 2.5 --ram-pair 3
```

The [native oracle](sram-cim/native.cu) compares two native operand orientations at the low and final K64 boundaries and checks the ordered FP32 scores. It writes one synthetic query per head count and a shared key history. To reuse this stream on a CPU, pass `--scores "$scratch/native/scores.bin"` in place of `--native` with a fresh output directory. The file contains two consecutive arrays of 524,288 little-endian binary32 scores for H=32 and H=64 on a little-endian host.

Both builds replay the final suffix row at each of the three target lengths for all five profiles, with the shortened first run, then check empty, short, exact-budget and capped cases. Replays report N source lines, P packed mask groups, D plane reads and C search/write pairs summed over completed merges. [check.py](sram-cim/check.py) audits the case set, geometry and event bounds. Its four columns give the maximum search-plus-write energy in plane-read units against flat storage, packed planes, gated planes and matched ordinary SRAM. Arguments set hypothetical access costs. Only the threshold pipeline is RTL. The replay omits hardware score generation, compaction, publication and attention.

### Logic mapping

In an OpenROAD-flow-scripts environment with Yosys and ABC, run from the same source directory

```sh
bash map.sh "$scratch/map"
```

[map.sh](sram-cim/map.sh) defaults to the Nangate45 typical library under `/OpenROAD-flow-scripts`. Set `LIBERTY` to select another file. The script loads both bank interfaces as black boxes, checks that four banks of the selected type remain and maps the surrounding logic. Keep the netlists and logs local. Use characterized banks and post-route timing and power before making physical comparisons.
