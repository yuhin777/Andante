# Independent shared-load throughput after return-latency calibration

| Model | Scalar | Four-word vector | Matrix x4 |
| --- | ---: | ---: | ---: |
| Baseline `a8fe4d8` | 64.0186 | 127.9486 | 128.0150 |
| Scalar depth 23 (`d24a5b2`) | 63.8458 | 127.9486 | 128.0150 |
| Scalar depth 23 and vector depth 32 (`974a97d`) | 63.8458 | 128.0417 | 128.0150 |

Values are payload bytes per SM core cycle, obtained by differencing the 128- and 256-loop runs on one modeled SM. Each case ran the same 12 CTAs and checked all 3,072 output lanes. The matrix probe reproduced both original cycle counts at each step. The maximum absolute change in steady throughput across the three probes was 0.27%. [Per-launch cycles, slope and absolute rates](results/rates.csv) · [Original hardware comparison](../../shared-load-fix/README.md)

Run `python3 verify.py` from this directory to reconstruct the table. The verifier uses the earlier microbenchmark reader to check each retained log, PTX instruction counts, numerical output and config identity. It compares PTX, executable identity, per-SM work and effective simulator options across all three revisions. To regenerate the raw records, use the three executables from the original hardware comparison and run the following separately for each calibration revision on ProArt with the CUDA 13.2 simulator toolkit.

```bash
bash run.sh "$sim" "$preset" "$bins" "$out"
```

The retained ProArt directories are `$HOME/work/e4-query-calibration-scalar23/throughput` and `$HOME/work/e4-query-calibration-v4-32/throughput`. [Scalar-stage archive](results/scalar23.tar.gz) · [Vector-stage archive](results/v4-32.tar.gz)
