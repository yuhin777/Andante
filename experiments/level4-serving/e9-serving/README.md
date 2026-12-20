# E9. Serving Latency Sensitivity

Estimate how faster sparse attention in prefill changes time to first
token (TTFT) and time per output token (TPOT) under a fixed scheduling
policy. Use DeepSeek-V3.2-Exp-16L64E, a 2,048-token iteration budget,
128 Ki prompts and 128 generated tokens. The assumed speedup applies
to the eligible indexer, glue and attention time. It does not scale the
whole model or transfer a kernel or FPGA result directly to serving.

## Rebuild the archived report

Use Python 3 with pandas and Matplotlib. From the repository root,
set `MAIN` to the main checkout with the local records. Choose a new
directory with an existing parent. The driver copies the collected
timestamps and counters before rebuilding the tables and figure.

```bash
set -euo pipefail
level=experiments/level4-serving
driver="$PWD/$level/e9-serving/run.sh"
mkdir -p "$PWD/build"
bash "$driver" report "$PWD/build/e9-report" "${MAIN:?Set MAIN}/$level/e15-prefill-sensitivity/results/e15-mixed"
```

## Run the simulator

Use the [pinned LLMServingSim environment](../e15-prefill-sensitivity/README.md#replay)
with its analytical ASTRA-Sim backend. Set `driver` as above, switch to
the simulator root and use fresh output paths outside that checkout.

```bash
cd "${SIM:?Set SIM}"
bash "$driver" mixed "${RUN:?Set RUN}/e9-mixed"
bash "$driver" pure "$RUN/e9-pure"
```

The [driver](run.sh) keeps burst and PAWS arrivals separate. Compare the
stock and 1.00× outputs before interpreting factors of 1.05, 1.11, 1.18
and 1.25. Use marginal allocation in mixed iterations as the main estimate.
Show proportional allocation and pure-prefill-only scaling as controls.
The pure run adds 4 Ki and 16 Ki prompts. Keep the
[attribution rules](../e15-prefill-sensitivity/README.md#mixed-iteration-replay)
with the reported TTFT and TPOT.
