# Workload experiments

Use the [shared predictor](../../../model/hybrid/) from the checkout root.
Each workload owns its inputs, calibration split, native checks and scoring.
Select the procedure that matches the request.

| Workload | Prepare and validate | Prediction scope |
| --- | --- | --- |
| [Streaming copy](copy/) | Native CUDA probe, two calibration sizes and a held-out size | Logical read and write service for one kernel |
| [Cached sparse attention](csa/) | Frozen software inputs or the complete E4–E8 study | B0/B1 software and optional Andante schedules, ablations and sensitivity |

After preparation, both use `python3 -B -m model.hybrid predict REQUEST OUTPUT`.
FlashGPU-Sim is needed only to regenerate instruction evidence for a study
that uses it. Keep measurements, requests, predictions and reports under
the main checkout's local experiment results directories.

The original `run.py`, `calibration.py`, `replay.py` and `report.py` paths
forward to the corresponding CSA commands. New studies should use the
workload directories directly.
