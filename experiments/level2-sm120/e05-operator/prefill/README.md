# Native inputs for the SRAM-CIM model

Use the [native protocol](native/protocol.md) for the synthetic hidden-to-latent
operator, conversion charge and measured pipeline. The [layout test](native/layout.md)
and [resident graph checks](native/active.md) cover separate functional controls.

Set `E5` to the audited confirmation archive. The [E7 collector](../../e07-design-space/sram-cim/ceiling.py)
reads the following local inputs. Use the archived scoring table alongside the raw
runs. The native protocol alone produces `confirmation.json` without that table.

- `calibration.json` supplies the reference board, cycle delays and link rates.
- `scored/by-input.csv` identifies each profile, length, input offset, common batch, selected policy, throughput and conversion check.
- Each referenced `run.json` supplies verified single-request stages, steady completion windows, conversion samples and the post-run SM clock.

To reconstruct the board section from the frozen [E4 archive](../../e04-validation/),
set `MAIN` to the main checkout and `RUN` to a fresh local result directory.
The [reader](board.py) checks the frozen profile and probe digests and both link rates.

```sh
e=experiments/level2-sm120/e05-operator/prefill
python3 -B "$e/board.py" --experiments "$MAIN/experiments" --out "$RUN/calibration.json"
python3 -B "$e/test_board.py"
```

Use the [E7 commands](../../e07-design-space/README.md#selected-512-ki-comparison)
for simulation and comparison. The native measurements remain the denominator for speedup.
