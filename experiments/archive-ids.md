# Reproduce an archived run

Start a new study through the [E1–E9 inventory](README.md#experiment-inventory).
Keep local results under `experiments/<level>/<experiment-id>/results/<run-id>/`.
Historical IDs belong to the original files. Never move, relabel or regenerate
a signed input in place. An archived result remains attributable to the
revision, image, workload and measurement window in its run record.

| Current experiment | Earlier locations under the local experiments root |
| --- | --- |
| E1–E3 | `level1-rtx5090` and the separate `level1-rtx5080` controls |
| E4 | `level2-sm120/e04-validation` and `e05-operator` |
| E5 | `level2-sm120/e07-design-space` with E04, E06 and E08 controls |
| E6 | `level3-rtl/e12-kernel-performance` |
| E7 | `level3-rtl/e13-ppa` |
| E8 | `level3-rtl/e14-fpga` |
| E9 | `level4-serving/e15-prefill-sensitivity` |

The former E09–E11 IDs refer to OpenBPU4 integration, verification and
subsystem timing. The [verification guide](../doc/openbpu4/folded/verification.md)
lists the corresponding engineering checks.

## Source checkpoints

| Purpose | Source |
| --- | --- |
| C2, V7 sweeps, fixed-stage serving transfer, E7 sealed input replay and FlashGPU-Sim controls | [d08a910e](https://github.com/yuhin777/Andante/tree/d08a910e6520105e245ec6c4ea09d181f8707a3c) |
| V10 and V11 Base comparisons | [e67099af](https://github.com/yuhin777/Andante/tree/e67099afeaf4cb802dd20d6f03985b44e3d2f3d6) |
| Streaming and C2 compatibility checks before consolidation | [3f8c5f9d](https://github.com/yuhin777/Andante/tree/3f8c5f9d0182f2d4e4dd6c2d378a66eb03c92fdd) |
| Cached prefill with the matched V7 and fixed-traffic controls | [3adb7839](https://github.com/yuhin777/Andante/tree/3adb7839f22a603f9fc3f76bda956cca77f7fcfc) |

These are source entry points. For a particular measurement, first read
its local record and select the exact recorded commit. Run from the
repository root with a new working directory outside the results archive.

```sh
export MAIN="$PWD"
git cat-file -e "${REVISION:?Use the recorded commit}^{commit}"
git worktree add --detach "${REPLAY:?Choose a new worktree}" "$REVISION"
cd "$REPLAY"
```

Use that revision's instructions and pass the original archive under
`$MAIN/experiments` as input. Write new outputs to a fresh directory.
Verify the source and input manifests before comparing results. For
a changed netlist, regenerate the memory catalog, mapped graph and
activity. For a changed FPGA design, build and identify a new image.
