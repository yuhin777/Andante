# E7. SM120 design-space exploration

Use the [unified RTX 5090 study](../hybrid/csa/) for the paper workload, shared controls and local results.

Keep design-space sweep definitions and result aggregation here. Reference the [model revision](../../../model/README.md) used in E4 and E5, and record the parameter overrides for each sweep point.

Record each supported workload shape and resource setting alongside its timing, bottleneck, and any applicable precision or selection-quality result. Identify representative design points for RTL.

## Q-stationary SRAM-CIM checks

The [SM120 design](../../../doc/andante-sm120/qcim.md) shares the PR #56 interface. These checks are independent of the CSA simulator. See [comparison units and assumptions](../../../doc/andante-sm120/qcim-comparison.md). Use Python 3.9+ with assertions enabled and C `fmaf` available from the host process.

```sh
cd experiments/level2-sm120/e07-design-space/qcim
python3 -B check_score.py
python3 -B check_selector.py
python3 -B compare.py
python3 -B compare.py --latency 1024 --plane 1.5 --program 2 --replay 0.25 --cim-area 3 --rank-area 1.2
```

- `check_score.py` tests packed E2M1 arithmetic on exactly representable fixtures, aliased maps, masking, sensitive FP32 cases, adder reservations and pacer timing.
- `check_selector.py` checks physical mask addresses, prefix selection against numerical sorting, tie order, short runs, partial lines, slot reuse, traffic and service formulas. It does not simulate a stalled hardware pipeline.
- `compare.py` checks input port reservations and prints the area threshold and each profile at 128, 256 and 512 Ki. The slash-separated columns give old/new refill windows in clocks and optimistic rate caps. Scan cycles are summed over tiles, not elapsed GPU time. K payload, removed Q reads and rank accesses are bytes per request. The last column is the remaining energy budget per active issue in units of one flat 128 B access. The selector ID traffic cancels in this calculation. The command-line costs are hypothetical.

For the optional SM120 arithmetic oracle, run from the same directory on a compatible GPU with CUDA and a scratch directory.

```sh
scratch=$(mktemp -d)
nvcc -gencode=arch=compute_120a,code=sm_120a -std=c++17 -O2 native.cu -o "$scratch/native"
"$scratch/native" "$scratch/scores.bin"
python3 -B check_native.py "$scratch/scores.bin"
```

The CUDA probe checks low and final native K64 bits for both matrix orientations, then compares the ordered reduction paths. It writes little-endian FP32 scores for one synthetic query at H = 32 and one at H = 64. The replay applies the five final-row bounds, checks plane selection against full sorting, and exercises short, empty and capped prefixes. Profiles with the same head count share the same score stream. This tests a mapping of native arithmetic. It cannot validate a custom macro, real-model attention outputs, RTL timing or physical energy. Keep scratch data and logs out of Git.
