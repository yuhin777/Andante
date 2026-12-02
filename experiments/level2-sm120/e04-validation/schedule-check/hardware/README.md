# Native warp-scheduler counters for query zero

Nsight Compute profiled the same seed-713 FlashInfer kernel used by the two-CTA timing holdout. The native launch had 384 threads per CTA, 97,936 bytes of dynamic shared memory per CTA and two CTAs in total. All 32,768 BF16 outputs matched bitwise. The profiler replayed the kernel in five passes with cache control set to all and the device clock left under driver control. The independent 21-sample Nsight Systems timing record supplies the native duration of 62.026 µs. [Counter export](counters.csv) · [Profiler record](row.ncu-rep) · [Output and profiling log](application.log) · [Timing record](../../query-calibration/attention/README.md)

| Native hardware counter | Observed |
| --- | ---: |
| Executed warp instructions | 310,398 |
| Issued warp instructions | 310,398 |
| Barrier stall, percent of active warp cycles | 28.60% |
| Long scoreboard stall, percent of active warp cycles | 17.29% |
| Short scoreboard stall, percent of active warp cycles | 10.33% |
| Math pipe throttle, percent of active warp cycles | 12.87% |
| MIO throttle, percent of active warp cycles | 10.00% |

The baseline simulator recorded 346,476 selected warp-scheduler samples, 11.6% above the hardware executed-instruction count. The simulator schedules virtual PTX instructions, while the native count includes the machine instructions produced by ptxas. A permutation of the same PTX instructions preserves their count when execution takes the same path. Load movement can still alter when dependent warps can issue. The native scoreboard counters group hardware pipelines and use active warp cycles; the model attributes a blocked issue to a simulated producer. Comparing their percentages does not measure the fraction of elapsed time caused by each class. [Baseline simulator log](../../query-calibration/attention/results/v4-32/simulation.log.gz)

On ProArt, pass the existing query-zero replay executable and validated seed-713 capture to `bash profile.sh "$bin" "$capture" "$out"`. The script checks native runtime resolution, filters by the exact kernel family and records the BF16 test. [Executable and reference hashes](identity.sha256) · [Nsight Compute version](version.txt)

A separate Nsight Compute source-counter collection recorded the executed warp and predicated-on lane counts at each of the 3,720 native SASS PCs. Subtract the first instruction address to recover offsets relative to the kernel. For example, the word load at 0x76a0 and its first PRMT consumer at 0x7a50 each executed 160 times with all lanes active, as did the halfword load at 0x3a30 and its conversion at 0x3b10. The source-instrumented pass summed to 314,593 warp instructions; the hardware-counter pass measured 310,398. Each result is reported with its own collection method. [Per-PC source export](source.csv.gz) · [Source-counter report](source.ncu-rep) · [Checked output](source.log)
