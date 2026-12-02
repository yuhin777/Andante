# Calibrating the first FlashInfer attention query

The comparison uses seed 713, query zero, and the two CTAs that produce its 64 heads. The native and simulated executables contain the same production kernel PTX and cubin. On the RTX 5080, 21 cold-input kernel activities had a median duration of 62.026 µs and ranged from 61.737 to 62.345 µs. The graph issued a verified 192 MiB L2 sweep before each sample. All 32,768 native BF16 words matched the capture bitwise. Every simulation had six unequal words, zero outside tolerance, and maximum absolute error 0.0000610351562. [Timing method, per-launch intervals and numerical checks](attention/)

| Model revision | Change | Kernel cycles | Kernel time at 2,857 MHz (µs) | Error vs native |
| --- | --- | ---: | ---: | ---: |
| `632be9e` | Before ordinary-load dispatch/service overlap | 278,473 | 97.470 | +57.14% |
| `a8fe4d8` | Starting preset, with ordinary-load overlap | 241,930 | 84.680 | +36.52% |
| `d24a5b2` | Set scalar 32-bit return depth to 23 | 240,067 | 84.028 | +35.47% |
| `974a97d` | Set four-word vector return depth to 32, retaining scalar 23 | 239,994 | 84.002 | +35.43% |

Each depth was selected from a one-warp shared-memory address chase. The baseline returned successive scalar words six cycles slower than the native 28-cycle interval. The first calibration reduced the scalar depth from the inherited 29 to 23 and reproduced 28.00 cycles. The baseline vector interval of 36.72 cycles was 3.28 cycles shorter than native. Increasing only the vector depth by three stages produced 39.72 cycles against native 40.00. Both slopes reproduced across two adjacent chain-length intervals. The existing one-SM independent scalar, vector and matrix-load loops were repeated after each individual calibration. [Dependent-load measurements](latency/) · [Independent throughput](throughput/)

The 448-byte TMA diagnostic used independent producer and reader warps in a single CTA. The native and modeled mixed windows overlapped on their SM clocks. Following scalar calibration, copy-only was 15,051 modeled cycles versus 15,187 native. Load-only was 29,632 versus 16,770, and concurrent was 28,900 versus 16,520. The large excess persists with copies removed. These controls support retaining the existing arbiter for this experiment. The diagnostic uses warm source data and disjoint shared addresses. Individual bank contention or interference on the captured sparse addresses can differ. [Isolated, concurrent and serial controls](tma/)

The two return-depth changes removed 0.678 µs, or 3.0% of the initial 22.654 µs query gap. In the mixed microbenchmark the native compiler schedules eight loads before consuming their results, while the simulated PTX still interleaves dependent additions with loads. This is an observed scheduling difference in the probe. Its effect on the production kernel remains unmeasured. Synchronization, global-memory dependencies and TMA interactions with cold sparse inputs remain possible contributors. The query timing and sensitivity apply to the two CTAs run here. No full-grid attention was launched in this study.
