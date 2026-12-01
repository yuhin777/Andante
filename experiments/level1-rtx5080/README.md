# RTX 5080 sparse attention experiments

E1 and E2 share a full-batch cached-prefill fixture. Cross batch sizes 1 and 32 with final contexts of 32K, 64K, 128K, 256K, 512K and 1M and chunks of 1K or 2K new tokens per request. K denotes 1,024 tokens. Each query selects 512 compressed entries and reads a 128-token local window. The single-layer workload uses seeded BF16 weights and synthetic inputs with DeepSeek-V4-Flash CSA dimensions.

| Experiment | Measurement |
| --- | --- |
| [E1](e01-full-batch/README.md) | Complete operator and stage timings from hidden-state projection through sparse attention output |
| [E2](e02-contention/README.md) | Isolated and concurrent indexer and attention branches, device-level overlap, and same-SM contention |
| [E3](e03-microarchitecture/README.md) | Instruction and memory probes for SM120 model calibration |

## Run the full-batch matrix

Activate the pinned E1 CUDA environment on the RTX 5080. From this directory, run the commands below. The largest shape runs first. Each E2 shape consumes its validated E1 fixture. Keep the generated timings, traces and figures in local output directories.

```sh
bash run_matrix.sh data/matrix
bash export_matrix.sh data/matrix
python e01-full-batch/figures/plot_prefill.py data/matrix/summary.csv data/matrix/figures
```

Reserve the E1 single-request, 128K final context with 1K new queries and the E2 gather/MMA 1:2 case for [E4 validation](../level2-sm120/e04-validation/README.md).
