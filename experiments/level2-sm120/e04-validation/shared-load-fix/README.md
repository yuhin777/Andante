# Ordinary shared-load throughput on the RTX 5080

The one-SM experiment measures independent full-warp shared loads, with the previous x4 matrix-load fix enabled in every run. Each SM processes 12 CTAs of 256 lanes. The eight independent load sites per loop return 128 B per scalar warp instruction or 512 B per vector or matrix instruction. For each access form, the archived and revised simulator runs use the same SM120a executable as its hardware reference. [CUDA probe](../matrix-load/attention_bandwidth.cu) · [Checked measurements](results/bandwidth.csv)

## Measurement

The slope divides the increase in per-SM payload between 128 and 256 loops by the increase in elapsed cycles. The 256-loop rate divides the entire payload by the entire interval, including setup and drain. Hardware uses a proportional 1,008-CTA grid on 84 SMs. The simulator uses a single SM, disables PTX reordering and counts core cycles directly.

| Access | Previous slope | Revised slope | Hardware slope | Previous, 256 loops | Revised, 256 loops | Hardware, 256 loops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar 32-bit | 25.61 | 64.02 | 61.98 | 25.50 | 63.30 | 59.82 |
| Vector of four 32-bit words | 39.37 | 127.95 | 146.38 | 39.31 | 127.09 | 122.78 |
| Matrix x4 | 128.01 | 128.01 | 127.29 | 127.13 | 127.13 | 126.73 |

All rates are payload B/SM-cycle. At 256 loops, the revised scalar and vector rates exceed the hardware rates by 5.82% and 3.52%, respectively. The x4 control took exactly 17,648, 54,582, 398,648 and 791,818 cycles at 4, 16, 128 and 256 loops in both models.

The scalar and vector hardware runs used ten warmed CUDA-event samples at each loop length and the median SM clock sampled during the last half-second of the process. Vector event medians were 166.160 µs at 128 loops and 286.176 µs at 256. Subtracting these noisy intervals yields 146.38 B/SM-cycle, above both the 256-loop rate of 122.78 and the independent E3 result of 127.63. The x4 hardware reference uses median kernel-activity durations with sampled clocks. E3 used 16 warps in one CTA, eight independent loads per loop and the on-SM cycle counter. E3 measured 64.00 B/SM-cycle for contiguous scalar loads. The E3 scalar and vector rates are calibration targets. [Hardware events and lane checks](results/native-events.log) · [Sampled clocks](results/native-clocks.csv.gz) · [x4 kernel-activity intervals](../matrix-load/native/results/summary.json)

The simulator comparison uses Andante model revision `cad35f7053c7e38d47e9ae95b6cf44a6262d0ba4` (identical model at `632be9ed734644dd39bdf350ccceed2069d00578`) and revised model revision `ed819fcb1053a96fb9c40148bdea2a460fcb46e9`. Both apply to FlashGPU-Sim `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd`. The simulator configurations differ by the new 64 B/cycle scalar-load option. Both keep the preceding matrix setting at 128 and the serial shared-client setting at 63. The verifier checks the executable digest, emitted PTX, all eight dynamic site counts and the 3,072-lane checksum for each comparison. It also compares all four x4 run intervals and all six short runs with the new option omitted against their archived cycle counts. [Previous runs](../matrix-fix/results/micro.tar.gz) · [Revised runs](results/preset-loads.tar.gz) · [Option omitted](results/matrix-only.tar.gz)

The [predicated-load checks](bank/) compare contiguous, broadcast, conflicting and masked lanes on the same scalar load. The corrected runtime also passed all eight cases in the upstream single-warp matrix load/store integration suite on ProArt. The integration log is retained under `$HOME/work/e4-ordinary-overlap-20261202/widths.f47yPQ/simulation.log`.

## Reproduction

Run from this directory on ProArt with the CUDA 13.2 toolkit. Use the patch and preset from Andante revision `a8fe4d8` to reproduce the recorded return latency. Set `sim` to the checkout built with the [model build script](../../../../model/build.sh), `preset` to the model's `rtx5080` directory and `work` to a scratch directory. Run `python3 verify.py` alone to regenerate the table from the included archives. The three compressed executables preserve the historical build identities. The simulator run archives include complete kernel logs, effective configurations, PTX, instruction statistics and SHA-256 identities of the executable, runtime and configuration.

```bash
mkdir -p "$work/bin"
for op in 0 1; do gzip -dc "results/bw$op.gz" > "$work/bin/bw$op"; done
gzip -dc ../matrix-load/native/results/bw2.gz > "$work/bin/bw2"
chmod +x "$work/bin/"bw{0,1,2}
bash run.sh "$sim" "$preset" "$work/bin" "$work/probe"
python3 verify.py "$work/probe" > "$work/recomputed.csv"
diff -u results/bandwidth.csv "$work/recomputed.csv"
```

The run directory on ProArt is `/home/lyx/work/e4-ordinary-bench-20261202/probe`. The native scalar and vector records are from ProArt managed run `csa-attention-bw-sass-1709`, which used the archived `bw0` and `bw1`. E3's native fixture is recorded at Andante revision `ae80b3c803a537cf59ba1961a9cbc0a3bfc94c0e`, in `experiments/level1-rtx5080/e03-microarchitecture/results/calibration.csv`.
