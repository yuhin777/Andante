# RTX 5090 sparse attention calibration

The E3 and E5 labels below identify external FlashGPU-Sim workloads. E4 refers to the historical calibration archive. See the [Andante ID map](../../../../archive-ids.md).

Replay the original GQA and input RMSNorm in separate simulator processes with the released E5 clock tuple. The joint protocol includes the E3 GEMMs, production sparse attention and an independent case from each family.

[Single-kernel replay](table8-replay.sh) · [E5 verifier](table8-score.py) · [Joint validation](../rtx5090-joint/)
