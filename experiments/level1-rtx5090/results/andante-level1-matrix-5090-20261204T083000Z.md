# E1 + E2 · andante-level1-matrix-5090-20261204T083000Z

![Full-batch cached-prefill stage breakdown and indexer share on the RTX 5090](../e01-full-batch/figures/prefill-matrix.png)

[Publication PDF](../e01-full-batch/figures/prefill-matrix.pdf) · [Plot source](../e01-full-batch/figures/plot_prefill.py) · [Matrix summary CSV](prefill-matrix/summary.csv) · [Paired overlap CSV](prefill-matrix/overlap.csv)

All **24 of 24** full-batch cached-prefill shapes (`B ∈ {1, 32} × H ∈ {32K, 64K, 128K, 256K, 512K, 1M} × Q ∈ {1,024, 2,048}`) completed both E1 and E2 natively on the 32 GiB RTX 5090 without host paging or capacity overflow. Peak PyTorch CUDA reservation reached **18.77 GiB** at `B32 / 1M / Q2048` (`352.957 ms` uninstrumented median), well within the **31.84 GiB** (`32,607 MiB`) board capacity. Across the 32× context span from 32K to 1M tokens, per-query preparation (**0.710–0.867 µs**) and dual-cache sparse attention (**0.728–0.816 µs**) remained flat while MXFP4 index scoring and Top-512 selection grew by up to **28.6×**, rising from **8.67%** of complete operator time at `B32 / 32K / Q1024` to **72.59%** (**3.928 µs/query**) at `B32 / 1M / Q2048`. Concurrent E2 streams (`AB` / `BA`) saved up to **12.73%** wall time at `B1 / 128K / Q1024`, where residual SMs on the 170-SM GPU overlapped the two kernels across distinct SMs, but saved **< 1%** (`-0.08%` to `0.96%`) across every `B32` shape once both branches saturated the device.

| Run context | Value |
| --- | --- |
| Question and design pair | E1 + E2 24-shape prefill matrix: how do full-batch cached-prefill stage costs, memory footprint, and cross-stream indexer/attention overlap scale up to batch 32, 1M-token context, and 2K-token chunks on a 170-SM, 32 GiB RTX 5090? |
| Source and tools | Andante branch `experiments/level1-rtx5090` (base `1c72dd1`), FlashInfer `4f3c43cf9029a5028fb0b8e039e91f75b44d6fee`, PyTorch `2.13.0+cu130`, Triton `3.7.1`, Python `3.13.5`, CUDA `13.2` (`V13.2.86`), Nsight Systems `2024.6.2.225` (`trace_matrix.py` updated to read `k.graphNodeId >> 32` for `nsys` `2024.6.2` SQLite schemas) |
| Platform | NVIDIA GeForce RTX 5090 (`GPU-dea2fec4-7fe0-203f-c63c-aac692ed22c0`), 170 SMs, compute capability 12.0, `102,400` B shared memory/SM, 96 MiB L2, `32,607` MiB (`31.843` GiB) board memory, driver `595.84` |
| Workload | One TP1 DeepSeek-V4-Flash CSA layer, `B ∈ {1, 32}`, `H ∈ {32K, 64K, 128K, 256K, 512K, 1,024K}` (`K = 1,024`), `Q ∈ {1,024, 2,048}` new queries/request, compact local-window pool, Top-512 + 128 SWA window, seed `713` (independent model RNG `1,000,713`) |
| Inputs from earlier runs | Extends the 128-query [characterization](../e01-full-batch/results/andante-e1-char-5090-20261204T081234Z.md) and [context sweep](../e01-full-batch/results/andante-e1-sweep-5090-20261204T081711Z.md) to production 1K/2K chunked-prefill sizes; reserves `b1-h128k-q1024` for E4 validation and supplies `b1-h256k-q1024` to [E3 long-context probes](../e03-microarchitecture/results/andante-e3-5090-20261204T080432Z.md) |
| Reproduction | From `experiments/level1-rtx5090`: `bash run_matrix.sh results/prefill-matrix`, `bash export_matrix.sh results/prefill-matrix`, and `python e01-full-batch/figures/plot_prefill.py results/prefill-matrix/summary.csv e01-full-batch/figures` |

## Results

### E1 full-batch prefill stage timings and memory residency

`run_matrix.sh` validated and timed the largest point (`b32-h1024k-q2048`, 65,536 total new queries across 32 requests, each scanning up to 262,144 compressed keys) first before sweeping the remaining 23 shapes (`3,688 s` total GPU benchmark execution in `andante-level1-matrix-5090-20261204T083000Z`, followed by `30 s` SQLite export and summarization in `andante-level1-matrix-post-5090-20261204T094456Z`). Each shape recorded 21 uninstrumented full-graph replays (`full_ms`), 21 five-event stage-marked replays (`prepare`, `index`, `count_and_map`, `attention`), and an independent node-level `nsys` capture (`SKIP_NCU=1` policy: container `ERR_NVGPUCTRPERM` restricts `ncu` counters, which `run_matrix.sh` does not invoke).

| Shape (`B / H / Q`) | Peak reserved (GiB) | Uninstrumented full (ms) | Prepare (µs/q) | Indexer (µs/q) | Map (µs/q) | Attention (µs/q) | Indexer share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b1-h32k-q1024` | 0.66 | 1.913 | 0.850 | 0.196 | 0.006 | 0.816 | 10.51% |
| `b1-h64k-q1024` | 0.71 | 2.069 | 0.850 | 0.358 | 0.006 | 0.808 | 17.68% |
| **`b1-h128k-q1024` (E4 held out)** | **0.71** | **2.478** | **0.851** | **0.754** | **0.006** | **0.808** | **31.16%** |
| `b1-h256k-q1024` | 0.79 | 2.765 | 0.852 | 1.040 | 0.006 | 0.807 | 38.44% |
| `b1-h512k-q1024` | 0.86 | 3.694 | 0.861 | 1.987 | 0.006 | 0.812 | 54.18% |
| `b1-h1024k-q1024` | 0.93 | 5.462 | 0.867 | 3.766 | 0.006 | 0.816 | 69.04% |
| `b1-h32k-q2048` | 0.74 | 3.542 | 0.800 | 0.156 | 0.003 | 0.773 | 9.02% |
| `b1-h64k-q2048` | 0.74 | 3.813 | 0.801 | 0.296 | 0.003 | 0.768 | 15.85% |
| `b1-h128k-q2048` | 0.81 | 4.504 | 0.800 | 0.634 | 0.004 | 0.768 | 28.74% |
| `b1-h256k-q2048` | 1.03 | 5.294 | 0.803 | 1.029 | 0.003 | 0.767 | 39.55% |
| `b1-h512k-q2048` | 1.04 | 7.253 | 0.813 | 1.999 | 0.004 | 0.773 | 55.69% |
| `b1-h1024k-q2048` | 1.18 | 10.833 | 0.818 | 3.772 | 0.004 | 0.777 | 70.23% |
| `b32-h32k-q1024` | 7.17 | 51.692 | 0.712 | 0.137 | 0.003 | 0.730 | 8.67% |
| `b32-h64k-q1024` | 7.31 | 56.474 | 0.718 | 0.277 | 0.004 | 0.730 | 16.04% |
| `b32-h128k-q1024` | 7.62 | 66.399 | 0.718 | 0.580 | 0.004 | 0.733 | 28.51% |
| `b32-h256k-q1024` | 8.28 | 82.719 | 0.720 | 1.067 | 0.003 | 0.738 | 42.21% |
| `b32-h512k-q1024` | 9.56 | 115.545 | 0.726 | 2.063 | 0.003 | 0.747 | 58.26% |
| `b32-h1024k-q1024` | 12.13 | 175.418 | 0.728 | 3.891 | 0.003 | 0.756 | 72.36% |
| `b32-h32k-q2048` | 13.82 | 103.386 | 0.710 | 0.138 | 0.004 | 0.728 | 8.71% |
| `b32-h64k-q2048` | 13.97 | 112.571 | 0.714 | 0.275 | 0.004 | 0.729 | 15.97% |
| `b32-h128k-q2048` | 14.29 | 132.912 | 0.717 | 0.580 | 0.004 | 0.734 | 28.52% |
| `b32-h256k-q2048` | 14.94 | 166.044 | 0.720 | 1.072 | 0.004 | 0.741 | 42.25% |
| `b32-h512k-q2048` | 16.21 | 231.951 | 0.725 | 2.073 | 0.004 | 0.748 | 58.38% |
| **`b32-h1024k-q2048`** | **18.77** | **352.957** | **0.726** | **3.928** | **0.004** | **0.752** | **72.59%** |

At 1K and 2K new queries per request (`>= 512` 2-row resident CTAs even at `B1`), all 170 SMs are fully utilized across every length, eliminating the low-CTA B1 dip seen at 128 queries and producing near-linear indexer scaling from 128K (`0.580–0.754 µs/q`) through 256K (`1.029–1.072 µs/q`), 512K (`1.987–2.073 µs/q`), and 1M (`3.766–3.928 µs/q`). The indexer exceeds sparse attention starting at **256K** across every `(B, Q)` combination (`38.4%–42.2%` share) and exceeds all other stages combined from **512K** onward (`54.2%–72.6%` share).

### E2 concurrent branch overlap across the 24-shape matrix

For each shape, `e02-contention/matrix.py` ran 25 randomized repeats of isolated indexer (`A`), isolated sparse attention (`B`), and concurrent stream orders (`AB`, `BA`), plus a paired `nsys` capture (`48` total `AB`/`BA` records in [overlap.csv](prefill-matrix/overlap.csv)):

| Shape (`B / H / Q`) | `A` last (µs) | `B` last (µs) | `AB` last (µs) | `AB` saved | `BA` last (µs) | `BA` saved | `AB` overlap / forced cross-SM (µs) | `BA` overlap / forced cross-SM (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `b1-h32k-q1024` | 239.1 | 836.4 | 994.1 | 7.57% | 996.2 | 7.38% | 45.7 / 45.7 | 65.2 / 64.8 |
| `b1-h64k-q1024` | 409.2 | 834.0 | 1,126.9 | 9.36% | 1,133.9 | 8.79% | 85.0 / 85.0 | 63.6 / 62.6 |
| `b1-h128k-q1024` | 816.0 | 833.2 | 1,439.2 | **12.73%** | 1,543.5 | 6.41% | 184.8 / 184.8 | 64.8 / 63.8 |
| `b1-h256k-q1024` | 1,082.5 | 834.1 | 1,868.5 | 2.51% | 1,906.2 | 0.54% | 66.7 / 66.7 | 61.9 / 60.6 |
| `b1-h512k-q1024` | 2,035.5 | 835.8 | 2,827.8 | 1.52% | 2,860.1 | 0.39% | 68.2 / 68.2 | 62.6 / 62.1 |
| `b1-h1024k-q1024` | 3,874.1 | 855.1 | 4,669.5 | 1.26% | 4,715.6 | 0.29% | 69.5 / 69.5 | 63.1 / 62.7 |
| `b1-h32k-q2048` | 368.9 | 1,575.7 | 1,858.9 | 4.41% | 1,852.2 | 4.75% | 50.8 / 50.8 | 61.2 / 60.0 |
| `b1-h64k-q2048` | 662.7 | 1,571.2 | 2,112.3 | 5.44% | 2,110.3 | 5.53% | 89.1 / 89.1 | 60.3 / 59.2 |
| `b1-h128k-q2048` | 1,348.2 | 1,568.6 | 2,711.6 | 7.04% | 2,800.6 | 3.99% | 190.9 / 190.9 | 61.3 / 60.6 |
| `b1-h256k-q2048` | 2,144.0 | 1,584.7 | 3,684.7 | 1.18% | 3,711.0 | 0.48% | 65.0 / 65.0 | 61.6 / 60.4 |
| `b1-h512k-q2048` | 4,122.0 | 1,593.1 | 5,661.5 | 0.94% | 5,681.9 | 0.58% | 68.3 / 68.3 | 60.0 / 58.8 |
| `b1-h1024k-q2048` | 7,778.3 | 1,615.7 | 9,325.8 | 0.73% | 9,364.3 | 0.32% | 67.7 / 67.7 | 62.8 / 62.2 |
| `b32-h32k-q1024` | 4,312.2 | 24,028.4 | 28,069.6 | 0.96% | 28,287.0 | 0.19% | 97.2 / 97.2 | 63.2 / 60.6 |
| `b32-h64k-q1024` | 9,177.9 | 23,974.1 | 32,877.2 | 0.83% | 33,019.9 | 0.40% | 146.5 / 146.5 | 61.5 / 57.1 |
| `b32-h128k-q1024` | 19,154.7 | 24,064.2 | 42,867.9 | 0.81% | 43,064.8 | 0.36% | 266.2 / 266.2 | 62.3 / 57.6 |
| `b32-h256k-q1024` | 35,222.4 | 24,316.4 | 59,327.0 | 0.36% | 59,314.1 | 0.38% | 66.7 / 66.7 | 62.8 / 59.9 |
| `b32-h512k-q1024` | 67,780.5 | 24,606.3 | 92,002.3 | 0.42% | 92,080.7 | 0.33% | 68.9 / 68.9 | 64.3 / 60.9 |
| `b32-h1024k-q1024` | 126,943.4 | 24,696.2 | 151,469.8 | 0.11% | 151,481.0 | 0.10% | 72.2 / 72.2 | 65.2 / 60.4 |
| `b32-h32k-q2048` | 8,799.4 | 47,953.5 | 56,350.0 | 0.71% | 56,644.3 | 0.19% | 105.4 / 105.4 | 62.6 / 54.0 |
| `b32-h64k-q2048` | 18,218.4 | 47,777.4 | 66,049.1 | -0.08% | 65,884.6 | 0.17% | 193.9 / 193.9 | 63.0 / 57.2 |
| `b32-h128k-q2048` | 38,315.1 | 48,137.1 | 85,969.3 | 0.56% | 86,233.6 | 0.25% | 360.1 / 360.1 | 61.3 / 54.6 |
| `b32-h256k-q2048` | 70,548.8 | 48,723.6 | 119,113.7 | 0.13% | 119,118.7 | 0.13% | 67.8 / 67.8 | 63.0 / 54.7 |
| `b32-h512k-q2048` | 135,786.8 | 49,029.3 | 184,614.2 | 0.11% | 184,717.3 | 0.05% | 69.2 / 69.2 | 62.7 / 56.7 |
| `b32-h1024k-q2048` | 256,497.8 | 49,187.7 | 305,792.6 | -0.04% | 305,602.5 | 0.03% | 68.0 / 68.0 | 64.3 / 57.3 |

- **Wave-tail vs full-GPU saturation.** At `B1 / 32K–128K`, modest wave-tail overlap saves `3.99%–12.73%`. Once `H >= 256K` (multi-pass split-KV dispatches `9`, `44`, or `84` index kernels across all 170 SMs) or `B = 32` (thousands of CTAs per branch), software multi-streaming yields virtually zero end-to-end speedup (`<= 0.96%` across all `B32` shapes) because both branches compete for the same 170-SM pool.
- **Forced cross-SM overlap.** In all 24 `AB` traces, `100%` of device overlap (`45.7–360.1 µs`) satisfies `smem_A + smem_B > 102,400` B (`186,624` B combined), proving the overlapping CTAs execute on separate SMs. In `BA`, `86.2%–99.3%` (`54.0–64.8 µs` of `60.0–65.2 µs`) is likewise forced cross-SM, with the remaining `0.4–8.6 µs` coming from low-SMEM index helper kernels (`rows_kernel`, `tau_kernel`, `finalize_kernel`) overlapping the tail of attention.

### Numerical validation

Across all 24 shapes, **608,256** query rows (`311,427,072` selected Top-512 IDs) passed the independent FP64 dot-product + native-order FP32 head-reduction oracle, incoming MXFP4/DSv4 cache-packing checks, scalar page-table verification, and dense FP32 sparse-attention oracle with FP8 weight-rounding bounds. Request-zero `fixture_sha256` matched identically between `B1` and `B32` at every `(H, Q)` pair, and every E1 (`uninstrumented`, `marked`, `nsys`) and E2 (`AB`, `BA`) graph replay regenerated the exact validated per-request SHA-256 digests after buffer poisoning.

## Artifacts

- **Tracked summary tables and figures:** [summary.csv](prefill-matrix/summary.csv) · [overlap.csv](prefill-matrix/overlap.csv) · [prefill-matrix.pdf](../e01-full-batch/figures/prefill-matrix.pdf) · [prefill-matrix.png](../e01-full-batch/figures/prefill-matrix.png) · [plot_prefill.py](../e01-full-batch/figures/plot_prefill.py)
- **Local gitignored matrix outputs (`results/prefill-matrix/`):** `e1/b*.json` (24 validated E1 points), `e2/b*.json` (24 E2 sample sets), `profiles/{e1,e2}-b*.{nsys-rep,sqlite.gz}` (48 captures), `logs/b*.log`
- **Remote execution & local archive:** Remote container runs `/root/.local/share/remote-servers/runs/andante-level1-matrix-5090-20261204T083000Z` (`3,688 s` GPU execution) and `/root/.local/share/remote-servers/runs/andante-level1-matrix-post-5090-20261204T094456Z` (`30 s` SQLite export and summary), archived locally under `/Users/liuyuxuan/Grad/final/Andante-project/experiments-archive/level1-rtx5090-20261204/`
