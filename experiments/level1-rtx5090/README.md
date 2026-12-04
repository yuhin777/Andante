# RTX 5090 sparse attention experiments

E1 and E2 share a full-batch cached-prefill fixture. Cross batch sizes 1 and 32 with final contexts of 32K, 64K, 128K, 256K, 512K and 1M and chunks of 1K or 2K new tokens per request. K denotes 1,024 tokens. Each query selects 512 compressed entries and reads a 128-token local window. The single-layer workload uses seeded BF16 weights and synthetic inputs with DeepSeek-V4-Flash CSA dimensions.

| Experiment | Measurement |
| --- | --- |
| [E1](e01-full-batch/README.md) | Complete operator and stage timings from hidden-state projection through sparse attention output |
| [E2](e02-contention/README.md) | Isolated and concurrent indexer and attention branches, device-level overlap, and same-SM contention |
| [E3](e03-microarchitecture/README.md) | Instruction and memory probes for SM120 model calibration |

## Run the full-batch matrix

Activate the pinned E1 CUDA environment on the RTX 5090. From this directory, run the commands below. The largest shape runs first. Each E2 shape consumes its validated E1 fixture. Keep the generated timings, traces and figures in local output directories.

```sh
bash run_matrix.sh data/matrix
bash export_matrix.sh data/matrix
python e01-full-batch/figures/plot_prefill.py data/matrix/summary.csv data/matrix/figures
```

Reserve the E1 single-request, 128K final context with 1K new queries and the E2 gather/MMA 1:2 case for [E4 validation](../level2-sm120/e04-validation/README.md).

## Completed runs

- [24-shape E1 + E2 prefill matrix (`andante-level1-matrix-5090-20261204T083000Z`)](results/andante-level1-matrix-5090-20261204T083000Z.md)
- [E1 4-shape 128-query characterization (`andante-e1-char-5090-20261204T081234Z`)](e01-full-batch/results/andante-e1-char-5090-20261204T081234Z.md)
- [E1 16-shape 4K–256K context sweep (`andante-e1-sweep-5090-20261204T081711Z`)](e01-full-batch/results/andante-e1-sweep-5090-20261204T081711Z.md)
- [E2 170-SM production overlap & stress contention (`andante-e2-stress-5090-20261204T080546Z`)](e02-contention/results/andante-e2-stress-5090-20261204T080546Z.md)
- [E3 SM120 calibration & long-context probes (`andante-e3-5090-20261204T080432Z`)](e03-microarchitecture/results/andante-e3-5090-20261204T080432Z.md)
