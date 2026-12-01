# Predecessor smoke test

The original model, preset, and smoke runner are available together at Andante revision `827901d`. The current runner disables the matrix-load timing correction for this archived cycle comparison. The frozen 128-query anchor exercises the original joined software path before scaling the workload in E4. The first query is at raw position 11,000 and the indexer has 3,000 resident compressed keys. The five launches run indexer row metadata, resident score/selection, Triton valid count, Triton address mapping and FlashInfer dual-cache attention in order. FlashInfer is pinned to `4f3c43cf9029a5028fb0b8e039e91f75b44d6fee`. [FlashInfer source](https://github.com/flashinfer-ai/flashinfer/tree/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee)

The original native capture and application are retained on ProArt. The fixture manifest identifies the exact executable, captured modules, index inputs, attention inputs and native reference tensors. These two predecessor directories have the exported page tables, physical KV pools, query tensors, sorted slots and native BF16 outputs required to reproduce the old run independently of the new E4 capture. Point `fixture` to a new directory. Build the patched simulator on the RTX 5080 host and run from the Andante repository root. [Simulator build](../../../../model/README.md)

```bash
store="$HOME/.local/share/remote-rtx5080"
archive="$store/envs/andante-csa-isa-e2e"
mkdir -p "$fixture"
ln -s "$archive/bin/baseline" "$fixture/baseline"
ln -s "$archive/bin/anchor" "$fixture/modules"
ln -s "$archive/data/anchor" "$fixture/attention"
ln -s "$store/runs/csa-sm120-20261129T082233Z/artifacts/results/anchor.inputs" "$fixture/index"
export CUDA_INSTALL_PATH="$store/envs/andante-csa-sim-b3378cb/toolkit"
bash experiments/level2-sm120/e04-validation/smoke/run.sh "$sim" "$fixture" "$out"
```

`run.sh` checks the fixture hashes, runs with the frozen model preset and checks `simulation.log` against the predecessor's `stock-anchor-frozen` log. The comparison covers each kernel name and cycle count, four exact integer comparisons and the BF16 output test. It verifies the same 4,194,304 finite BF16 values under the original elementwise `0.005 + 0.03 × abs(reference)` limit and relative RMS below 0.05. Copy the four fixture entries with symlinks dereferenced to move them to another host. [Fixture SHA-256 hashes](fixture.sha256) · [Predecessor log excerpt](reference.txt)

## December 1 reproduction

On ProArt, a fresh build of the pinned model reproduced all five predecessor kernel cycle counts and exited with status 0. The joined path took 1,475,026 simulated core cycles. The indexer IDs and counts and both slot arrays matched exactly. Of 4,194,304 BF16 outputs, 1,718 differed bitwise, all passed the numerical limits, and the relative RMS error was `8.28564047e-5`. The simulator reported 1,293 seconds of host time using four OpenMP threads. The raw run directory on ProArt is `$HOME/work/andante-e4-sparse-20261201/smoke-joined128`. [Fresh simulation log](simulation.log.gz)

| SHA-256 subject | Digest |
| --- | --- |
| Model integration patch | `a1c47d84baa67c12aaec62c94af0f84c7cf614dd8ffa1f08426a8ccb5c521871` |
| Rebuilt simulator library used by the run | `97abc4854a9581fa4d0c7e2cfc9067ba4c928e6614a5e086a01298bbc45e5bfe` |
| Frozen `gpgpusim.config` | `d5285b9990b53105b1228b6d7b7e8b739087f2b4f352af98328ad73b967d9741` |
| Fresh uncompressed simulation log | `d2555806ab0d4b64f1d9aa482af65ad45c2859eb9bff3e1264e4adc81df01ec6` |

The corrected runtime from Andante revision `cad35f7` also reproduced the frozen comparison with matrix overlap disabled and two OpenMP threads. All five kernel cycle counts and all output checks matched the predecessor excerpt byte for byte, including 1,475,026 total cycles. The resulting `checks.txt` has SHA-256 `c16fdab9d812471350a2d1ea079d2265e83938ab3f0fe2b98cfd9f7a404aada6`. The run is retained on ProArt under `$HOME/work/e4-matrix-fix-smoke-20261201/final-checked`.
