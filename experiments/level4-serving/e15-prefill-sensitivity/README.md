# Serving replay and attribution details

Use [E9 · Serving Latency Sensitivity](../e9-serving/README.md) for current
commands. This reference preserves archive ID **E15**, the original scripts
and the historical `E15` shell variable.

The 128K experiment asks how first-token and output-token latency change if the prefill sparse path runs faster, including when prefill and decode share an iteration. It compares three attribution rules on the same DeepSeek-V3.2-Exp-16L64E profile and scheduler. The original pure-prefill study supplies the shorter 4K and 16K controls.

## Context coverage

Each 128K request starts with an empty cache and consumes 131,072 prompt tokens before generating 128 output tokens. The 2,048-token iteration budget splits the prompt across at least 64 iterations. Each indexer lookup uses the accumulated history. The checkpoint supports 163,840 positions; the historical profile samples prefill history through 131,072 and decode history through 163,830. The 4K and 16K cases provide shorter controls. A 256K serving point requires a longer-context checkpoint and an appropriate timing profile. [Model configuration](https://github.com/casys-kaist/llmservingsim/blob/4c7f0ad9bf72dbcb216fcb901117447fe8faa44a/configs/model/deepseek-ai/DeepSeek-V3.2-Exp-16L64E.json) · [Profile bundle](https://github.com/casys-kaist/llmservingsim/tree/4c7f0ad9bf72dbcb216fcb901117447fe8faa44a/profiler/perf/RTXPRO6000/deepseek-ai/DeepSeek-V3.2-Exp-16L64E/fp8/tp1)

## Mixed-iteration replay

Keep the 2,048-token budget, block size, deployment and cache policy fixed. The original stream contains 256 requests with 128 output tokens, arriving in bursts of eight. The second stream uses the request count, arrival spacing and output length of PAWS Table VI: ten requests, one per second, each generating 512 tokens. Both streams start with empty KV caches and 131,072-token prompts. PAWS used Qwen3-30B-A3B with TP2/EP2. Our DSA checkpoint uses TP1/EP1. [PAWS §VI-F, Tables V–VI](https://engineering.purdue.edu/tgrogers/publication/shen-micro-2026/shen-micro-2026.pdf#page=12)

For each mixed iteration, read **M** from the emitted trace for each indexer, indexer-glue and MLA attention component. Query **P** for the same prefill requests alone and **D** for the same decode requests alone. Both projections retain each selected request's query length and KV history. Use the pinned simulator's capped attention or uncapped indexer key, decode history skew, and graph-padded token count for glue. The historical table shares timing per component across the 16 layers; apply the lookup to each occurrence in the trace.

| Method | Eligible part A of M | Interpretation |
| --- | --- | --- |
| Pure prefill only | 0 | Historical control with mixed time fixed |
| Mixed, marginal | max(0, M − D) | Main estimate, reserving standalone decode cost up to the whole mixed duration |
| Mixed, proportional | M × P / (P + D) | Alternative estimate, allocating joint time in proportion to standalone costs |

Set the new component duration to **M − A + A/s** for assumed speedup *s*. Round the allocation and scaled eligible duration to integer nanoseconds. All methods scale the full target component in pure prefill and preserve every decode-only duration at a given shape. The two estimates make different assumptions about sharing and overlap; their spread describes sensitivity to that choice. They do not measure the prefill contribution of a fused kernel directly.

From the configured simulator checkout described below, set `E15` to this experiment’s absolute directory and `OUT` to an empty output directory, then run the following in Bash. Each point runs the original online scheduler and ASTRA-Sim backend.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1
python3 "$E15/verify_mixed.py" "$OUT/projection-check"
for stream in bursts paws; do
    set --
    if [[ "$stream" == paws ]]; then set -- --paws-arrivals; fi
    python3 "$E15/replay.py" 131072 stock "$OUT/mixed/$stream/pure/stock" "$@"
    for method in pure marginal proportional; do
        for factor in 100 105 111 118 125; do
            python3 "$E15/replay.py" 131072 "$factor" "$OUT/mixed/$stream/$method/$factor" \
                --method "$method" "$@"
        done
    done
done
python3 "$E15/analyze_mixed.py" "$OUT/mixed-report" --collect "$OUT/mixed"
```

To regenerate the summary and figure from the collected request timestamps and phase counters, run `python3 "$E15/analyze_mixed.py" "$OUT/mixed-report"`.

## Replay

Use an isolated remote Linux checkout of [LLMServingSim](https://github.com/casys-kaist/llmservingsim/tree/4c7f0ad9bf72dbcb216fcb901117447fe8faa44a). Check out commit `4c7f0ad9bf72dbcb216fcb901117447fe8faa44a` with its submodules, install the upstream simulator dependencies and build the analytical ASTRA-Sim backend. The [upstream setup guide](https://llmservingsim.ai/docs/getting-started/installation) describes the environment. Run the commands below from the simulator root. Set `E15` to this experiment's absolute directory and `OUT` to an empty output directory.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1
example=RTXPRO6000/DeepSeek-V3.2-Exp-16L64E
reference=bench/examples/$example/outputs/sim.csv
bash bench/examples/run.sh "$example"
git show "HEAD:$reference" | cmp - "$reference"

for length in 4096 16384 131072; do
    for factor in stock 100 105 111 118 125; do
        python3 "$E15/replay.py" "$length" "$factor" "$OUT/runs/$length/$factor"
    done
done
python3 "$E15/analyze.py" "$OUT/report" --collect "$OUT/runs"
```

The stock control runs the original upstream timing path. The other runs adjust trace rows before Chakra graph conversion and ASTRA-Sim execution. Each run has its own live scheduler and request queue. The collector requires byte-identical stock and 1.00× simulator CSVs for each length. It also checks target duration changes, all three phase types and token conservation. To regenerate the latency CSV and PNG directly from the collected timestamps, run `python3 "$E15/analyze.py" "$OUT/report"`.

## Timing boundary

The historical vLLM 0.28 catalog emits three consecutive modeled components per layer from scoring through attention output: `indexer` (scoring and selection), `indexer_glue` (indexer copies and reshapes), and `attention` (MLA over the selected history). For each of the 16 layers in a pure-prefill iteration, divide each duration by the factor and round once to nanoseconds. Projection, normalization, RoPE, quantization, the output projection and the rest of the model keep their original timings. The baseline denominator sums all emitted GPU compute durations in each pure-prefill iteration, including preparation and MoE. The single-rank trace serializes these components. This is a model interval; the historical table does not retain hardware timestamps for a cross-component overlap audit. [Pinned architecture catalog](https://github.com/casys-kaist/llmservingsim/blob/4c7f0ad9bf72dbcb216fcb901117447fe8faa44a/profiler/models/deepseek_v32.yaml)

The historical pure-prefill control preserves mixed durations and records their totals separately. The mixed-iteration study above uses two explicit models to estimate the eligible contribution. The V3.2 DSA workload uses token-level selection; V4 CSA and its compression stages have a different workload boundary.
