# Native inputs for the SRAM-CIM model

Use the [native protocol](native/protocol.md) for the synthetic hidden-to-latent
operator, conversion charge and measured pipeline. The [layout test](native/layout.md)
and [resident graph checks](native/active.md) cover separate functional controls.

Set `E5` to the audited confirmation archive. The [E7 collector](../../e07-design-space/sram-cim/ceiling.py)
reads the following local inputs. Reuse an intact archive or run `evaluate.py`
with `--export-services` as in the protocol. Set `E5` to that campaign's output
directory. The export contains the columns needed for E7 and uses relative paths.

- `calibration.json` supplies the reference board, cycle delays and link rates.
- `scored/by-input.csv` identifies each profile, length, input offset, common batch, selected policy, throughput and conversion check.
- Each referenced `run.json` supplies verified single-request stages, steady completion windows, conversion samples and the post-run SM clock.

To reconstruct the board section from the frozen [E4 archive](../../e04-validation/),
set `CALIBRATION` to the directory containing `freeze.json`, `profile-rtx5090.json`
and `memory_calibration_residuals.csv`. Keep the probe run named by `freeze.json`
beside that directory with its `summary.json`. The historical run is
`20261210-stage1-calibration`. The [reader](board.py) checks the frozen profile
and probe digests and both link rates. Skip generation if reusing an archive
with its original `calibration.json`. Measurements are external inputs. For a new calibration, the
[archived profile fitter and protocol](https://github.com/yuhin777/Andante/tree/cd63bdb62124ca4bc15f3c563afa2068b32b64ba/experiments/level2-sm120/e04-validation/native/calibration)
describe the required probe splits and freeze records. Use the historical
fitter with its matching engine and record a separate calibration identity.

```sh
e=experiments/level2-sm120/e05-operator/prefill
python3 -B "$e/board.py" --calibration "$CALIBRATION" --out "$E5/calibration.json"
python3 -B "$e/test_board.py"
```

Use the [E7 commands](../../e07-design-space/README.md#selected-512-ki-comparison)
for simulation and comparison. The native measurements remain the denominator for speedup.
