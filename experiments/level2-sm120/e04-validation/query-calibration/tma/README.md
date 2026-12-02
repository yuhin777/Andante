# 448-byte TMA landing during ordinary shared loads

One CTA with 384 threads runs on one SM. Four producer warp leaders issue four disjoint 448-byte linear global-to-shared copies per group. Each producer waits on its own transaction barrier for all 1,792 bytes before it reuses those destinations. Eight other warps read a separate shared array. Each reader executes eight loops per group with eight contiguous, full-warp scalar loads per loop. At 15 groups the measured work totals 240 copies (107,520 B) and 7,680 warp loads (983,040 B). Two untimed copy groups per producer prime the two alternating source regions before every case. All four cases use the same executable, launch shape, initialization and output checks. [CUDA source](mix.cu) · [Archived SM120a executable](mix.gz)

| 15 groups, window in SM cycles | RTX 5080 | Baseline, production reorder settings | 23-cycle scalar setting, production reorder settings |
| --- | ---: | ---: | ---: |
| Copy only | 15,187 | 15,051 | 15,051 |
| Load only | 16,770 | 35,370 | 29,632 |
| Concurrent | 16,520 | 34,642 | 28,900 |
| Serial, CTA barrier between phases | 32,098 | 49,631 | 43,898 |
| Producers within concurrent case | 15,610 | 15,135 | 15,165 |
| Readers within concurrent case | 16,419 | 34,622 | 28,880 |

Both the physical GPU and the simulator overlap these streams. The 23-cycle scalar setting reduces the concurrent window by 16.6% and leaves the isolated copy duration unchanged. The remaining concurrent error is +74.9%, with a comparable +76.7% error in the load-only control. These measurements give no basis for changing mixed TMA/shared-service arbitration. They cover a 14 KiB hot source region, groups of four copies per producer and this particular scalar load rate. The warp clocks bracket issue, memory service and waits. They cannot resolve individual cycles during which a landing and a load contested a bank. [Complete measurements](summary.csv)

## Timing and functional checks

Each active warp records its own start, first group completion, penultimate group completion and final completion using the SM cycle counter. A reader clock depends on the sum of its loaded words. Each table interval spans the earliest relevant warp start through the latest relevant warp finish. In every concurrent sample, each producer completes its first and penultimate groups while all eight reader streams are active, and every reader completes its first group while all four producer streams are active. The serial runs put all four producer finishes before the earliest reader start. The host checks 1,792 final landing words and 384 lane sums in every mode. The simulator transaction count includes 32 priming copies per launch. [Clock, payload and count checks](summarize.py)

Native results are medians of 12 samples after four warmups for each length. The launcher rotates the four modes between samples. The 15-group native concurrent range was 16,277–16,994 cycles. These are direct on-SM cycle intervals. The sparse auxiliary GPU-clock poll covered the host process and included idle intervals. Each simulation used one process per group count, one sample per mode and one simulated SM. The seven-group comparison and both reorder-disabled runs appear in the CSV. On the 15-group load-only control, the reorder-disabled baseline and candidate measured 36,677 and 30,906 cycles. [Raw windows, configurations, identities and disassembly](evidence.tar.gz)

The embedded PTX places an addition using each loaded value between consecutive scalar loads. The native compiler schedules all eight LDS instructions ahead of the first consuming IADD3 and folds the reduction into four IADD3 instructions. Both production-setting runs generated a SASS guide. The emitted PTX schedules retain the load/add interleaving through the first seven loads. This makes the absolute load-only interval sensitive to the modeled return latency as well as the executed instruction schedule. It also limits extrapolation from this probe to the attention kernel. [Native disassembly and emitted simulator schedules](evidence.tar.gz)

## Reproduction

On ProArt, use the CUDA 13.2 compiler, runtime and disassembler. Set `PTXAS_CUDA_INSTALL_PATH` to the toolkit containing both ptxas and nvdisasm for the production-setting runs. The recorded runs used `$HOME/.local/share/remote-rtx5080/envs/andante-csa-sim-b3378cb/toolkit` for this setting. Supply corresponding baseline and candidate simulator checkouts and RTX 5080 preset directories. The historical run directory is `$HOME/work/e4-query-tmamix-20261202`.

```bash
mkdir "$work"
gzip -dc mix.gz > "$work/mix"
chmod +x "$work/mix"
bash run.sh native "$work"
bash run.sh sim "$work" "$baseline_sim" "$baseline_preset"
bash run.sh sim "$work" "$candidate_sim" "$candidate_preset" candidate
bash run.sh sim "$work" "$baseline_sim" "$baseline_preset" baseline-guide
bash run.sh sim "$work" "$candidate_sim" "$candidate_preset" candidate-guide
python3 summarize.py | diff -u summary.csv -
```

The last command verifies the archived measurements. To build from source, run `bash run.sh build "$work"` in place of extracting the executable, with nvdisasm on the path.
