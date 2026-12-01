# E4. SM120 model validation against RTX 5080 measurements

Keep the calibration drivers, held-out cases, and validation reports here. Record the revision of the [shared model](../../../model/README.md) containing the simulator pin and calibrated SM120 configuration. Use [E3](../../level1-rtx5080/e03-microarchitecture/README.md) to fit parameters and the [reserved E1/E2 cases](../../level1-rtx5080/README.md) to evaluate them. The reserved cases are the single-request, 128K-final-context E1 batch with 1,024 new queries and the E2 gather/MMA pairing with two MMA warps per gather warp.

Record instruction coverage and substitutions, reference index/output checks, and measured versus predicted cycles and slowdowns by shape. Identify the paths covered by E5.
