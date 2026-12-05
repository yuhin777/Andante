# Locked GEMM protocol

Use the FlashGPU-Sim publication's three captured SM120 TMA GEMMs below. M, N, K, code, tensors, grid and validation tolerances come from the original artifact. Use the unchanged M, N and K when estimating the replay budget. Budget each fresh process for 300 seconds, allowing a hard limit of 600 seconds. No shapes are resized. The wider case exercises eight times as many output columns as the narrow cases.

| M × N × K | Expected FP16 elements |
| --- | ---: |
| 1760 × 16 × 1760 | 28,160 |
| 3072 × 16 × 1024 | 49,152 |
| 2048 × 128 × 2048 | 262,144 |

Use the hardware cycle reference from the matching row of `datasets/e3_gemm/ncu-rep/summary.csv` in the [publication archive](https://zenodo.org/records/21537301).

Score one full-grid launch per fresh simulator process against the paper's original NCU measurement. Record both the kernel and whole-process cycle statistics when available and use the whole-simulator statistic used in the archived paper replay for its published-cycle comparison. Use the active counters for the separately labeled matched-boundary comparison. The authors' measured SM clock and each simulator's configured clock govern their respective duration conversions. Preserve each nominal preset for the separate stock-default comparison; the first two clock-sensitivity canaries use 2895:2895:2317:13801 MHz for the 3072 and 2048 cases. After release, evaluate the applied profile on all three frozen cases. The same clock tuple across revisions is a controlled intervention. Each launcher must report one validated FP16 output with exactly M × N checked elements. The artifact harness accepts absolute error ≤0.01 or relative error ≤0.001 using the maximum of the absolute expected and actual values.

Compare the released paper model, pinned public upstream, the integrated preset and the release-based board profile as separate identities. For a common reference h, express change as the candidate absolute percentage error minus the baseline absolute percentage error. Equal predictions imply exactly zero change for every positive h. For repeated matched hardware observations use the sample minimum and maximum as an empirical interval per case. A consistently positive change over the interval is degradation, a consistently negative one is improvement and a change of sign is unresolved. Check endpoints and any interior prediction where an absolute value changes sign. The authors published a single NCU value per case, without a repeat interval. Treat it as a point comparison. If rental counters are unavailable, report five independent kernel-activity timestamps per case separately, with their cache and clock conditions. Avoid imputing missing cycle counts from another board.

For the E3 comparison, use the published 2580:2580:2580:14001 MHz clock tuple on each simulator. [Official archive](https://zenodo.org/records/21537301)
