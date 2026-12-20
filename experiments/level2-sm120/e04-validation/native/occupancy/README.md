# SM120 CUDA occupancy probe

[probe.cu](probe.cu) records device attributes, kernel resource use, occupancy and
available dynamic shared memory on the physical RTX 5090. The [build](build.sh)
sweeps register caps alongside launch bounds and static shared memory.
Set `RUN` to a fresh scratch directory and `CUDA_HOME` to the toolkit root.

```sh
CUDA_HOME="$CUDA_HOME" OUT_DIR="$RUN/build" bash experiments/level2-sm120/e04-validation/native/occupancy/build.sh
"$RUN/build/probe" > "$RUN/probe.json"
```

Archive the device, toolkit, clocks, build log and JSON under the main checkout’s
[calibration results](../../README.md) with a [run record](../../../../run-record.md).
