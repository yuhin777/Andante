# E4. SM120 model validation against RTX 5080 and RTX 5090 measurements

Keep calibration drivers and held-out workload configurations here. Save measurements, traces and validation reports under `experiments/level2-sm120/e04-validation/results/<run-id>/` in the main checkout, including for runs launched in a PR worktree. Record the revision of the [shared model](../../../model/README.md) containing the simulator pin and calibrated SM120 configuration. Use [E3](../../level1-rtx5080/e03-microarchitecture/README.md) to fit parameters and the reserved E1/E2 cases to evaluate them.

Record instruction coverage and substitutions, reference index/output checks, and measured versus predicted cycles and slowdowns by shape. Identify the paths covered by E5.

Use the [RTX 5090 validation protocols](rtx5090/) for publication kernel replays, sparse-attention prefixes and instruction timing checks, and the [RTX 5080 validation protocol](rtx5080/) for board-level memory calibration, wave-boundary sparse attention (`q42`/`q43`), and prospective blind holdouts on the shared SM120 runtime.
