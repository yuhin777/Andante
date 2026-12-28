# OpenBPU4 release archive

Experiment IDs on this page belong to their tagged revisions. See the [archive ID map](../../experiments/archive-ids.md) for current entry points.

Use main for current development. For the two most recent transitions,
restore the complete tree at the relevant commit.

- [`d08a910e`](https://github.com/yuhin777/Andante/tree/d08a910e6520105e245ec6c4ea09d181f8707a3c) contains the C2 hardware, tests and ASIC recipe.
- [`3f8c5f9d`](https://github.com/yuhin777/Andante/tree/3f8c5f9d0182f2d4e4dd6c2d378a66eb03c92fdd) contains the streaming RTL alongside the historical build before cleanup.

For a measured result use the revision, scripts, inputs and digests in
its local run archive. Keep the archived paths intact. Earlier timing,
area and power records apply only to the graphs they identify.

Each annotated tag records the original entry point. These paths refer to the tagged tree.

| Tag | Commit | Purpose | Entry point |
| --- | --- | --- | --- |
| [openbpu4/v1-indexer](https://github.com/yuhin777/Andante/tree/openbpu4/v1-indexer) | [`e5f871d`](https://github.com/yuhin777/Andante/commit/e5f871d8dbd7e650a8fc6e0dfda6871b9fcc9be7) | Retired descriptor and shared-dot Indexer, original CSA and short kernels, warp adapter | [`test/openbpu4_andante/run_jobs.sh`](https://github.com/yuhin777/Andante/blob/e5f871d8dbd7e650a8fc6e0dfda6871b9fcc9be7/test/openbpu4_andante/run_jobs.sh) |
| [openbpu4/v1-folded](https://github.com/yuhin777/Andante/tree/openbpu4/v1-folded) | [`1db6328`](https://github.com/yuhin777/Andante/commit/1db6328b3ecb1f264b4788f5b25b61ea6c6ba0de) | First two-row Folded engine and V1 paired replay | [`experiments/level3-rtl/e12-kernel-performance/folded/run.sh`](https://github.com/yuhin777/Andante/blob/1db6328b3ecb1f264b4788f5b25b61ea6c6ba0de/experiments/level3-rtl/e12-kernel-performance/folded/run.sh) |
| [openbpu4/v1-physical](https://github.com/yuhin777/Andante/tree/openbpu4/v1-physical) | [`e89ae26`](https://github.com/yuhin777/Andante/commit/e89ae26357a822a410c1cf9952110e4e87002d2c) | PR 75 physical lineage, SRAM models, activity controls and FPGA procedures | [`experiments/level3-rtl/e13-ppa/asap7/README.md`](https://github.com/yuhin777/Andante/blob/e89ae26357a822a410c1cf9952110e4e87002d2c/experiments/level3-rtl/e13-ppa/asap7/README.md) |
| [openbpu4/v2-rtl](https://github.com/yuhin777/Andante/tree/openbpu4/v2-rtl) | [`e521332`](https://github.com/yuhin777/Andante/commit/e521332c262044a16dfc25683bb4f98870be96d4) | V2 execution units and pre-schedule functional control | [`test/openbpu4_v2/k32/run.sh`](https://github.com/yuhin777/Andante/blob/e521332c262044a16dfc25683bb4f98870be96d4/test/openbpu4_v2/k32/run.sh) |
| [openbpu4/v2-schedule](https://github.com/yuhin777/Andante/tree/openbpu4/v2-schedule) | [`a9b0b43`](https://github.com/yuhin777/Andante/commit/a9b0b4359c5e22a7ccbb90a342716a22da7fa1d0) | Paired V2 schedules before control retiming | [`experiments/level3-rtl/e12-kernel-performance/v2/run.sh`](https://github.com/yuhin777/Andante/blob/a9b0b4359c5e22a7ccbb90a342716a22da7fa1d0/experiments/level3-rtl/e12-kernel-performance/v2/run.sh) |
| [openbpu4/t4](https://github.com/yuhin777/Andante/tree/openbpu4/t4) | [`4f89717`](https://github.com/yuhin777/Andante/commit/4f897170ab9d4db9d50a0421f7a084d8c100ebe1) | T4 pre-C control and timing baseline | [`experiments/level3-rtl/e12-kernel-performance/v2/run.sh`](https://github.com/yuhin777/Andante/blob/4f897170ab9d4db9d50a0421f7a084d8c100ebe1/experiments/level3-rtl/e12-kernel-performance/v2/run.sh) |
| [openbpu4/c12-rtl](https://github.com/yuhin777/Andante/tree/openbpu4/c12-rtl) | [`6a77859`](https://github.com/yuhin777/Andante/commit/6a7785951f34d6fd123b3b878e759b75332fd267) | Frozen C12 RTL identity for the original timing and power graphs | [`doc/openbpu4/v2/README.md`](https://github.com/yuhin777/Andante/blob/6a7785951f34d6fd123b3b878e759b75332fd267/doc/openbpu4/v2/README.md) |
| [openbpu4/c12](https://github.com/yuhin777/Andante/tree/openbpu4/c12) | [`4557017`](https://github.com/yuhin777/Andante/commit/45570179c076c4ec80eefeb224ccb3201ccb5f9b) | C12 replay, strong Native controls and accounting for sealed graphs | [`experiments/level3-rtl/e13-ppa/v2/README.md`](https://github.com/yuhin777/Andante/blob/45570179c076c4ec80eefeb224ccb3201ccb5f9b/experiments/level3-rtl/e13-ppa/v2/README.md) |
| [openbpu4/d32-macro](https://github.com/yuhin777/Andante/tree/openbpu4/d32-macro) | [`75dc167`](https://github.com/yuhin777/Andante/commit/75dc1677fd329a956984058fb81842fba993199f) | Standalone D32 macro, ablations, circuit and receiver evaluation | [`experiments/level3-rtl/e13-ppa/v2/cim_d32/macro/README.md`](https://github.com/yuhin777/Andante/blob/75dc1677fd329a956984058fb81842fba993199f/experiments/level3-rtl/e13-ppa/v2/cim_d32/macro/README.md) |
| [openbpu4/fold-quad](https://github.com/yuhin777/Andante/tree/openbpu4/fold-quad) | [`e55c734`](https://github.com/yuhin777/Andante/commit/e55c7348a8d83933a5ce564a9229b7c822f2d92a) | First production four-product reduction with the original E13 replay helpers | [`test/openbpu4_andante/score/quad.py`](https://github.com/yuhin777/Andante/blob/e55c7348a8d83933a5ce564a9229b7c822f2d92a/test/openbpu4_andante/score/quad.py) |
| [andante/pre-convergence-20261216](https://github.com/yuhin777/Andante/tree/andante/pre-convergence-20261216) | [`6502902`](https://github.com/yuhin777/Andante/commit/65029027f70936c7ad2fa94c8e38009b57f580e3) | Pre-cleanup E4 and E12 controls, separate placement and XRT stream overlays | [E14](https://github.com/yuhin777/Andante/tree/65029027f70936c7ad2fa94c8e38009b57f580e3/experiments/level3-rtl/e14-fpga) |

## Restore and check

```sh
git fetch origin --tags
tag=openbpu4/fold-quad
git show --no-patch "$tag"
git rev-parse "$tag^{commit}"
dst=$(mktemp -d)
git archive "$tag" | tar -x -C "$dst"
(cd "$dst" && python3.11 -B test/openbpu4_andante/score/quad.py build/check)
```

For scripts that consult Git history use a separate clone checked out at the tag. Restore the recorded Vortex revision, compiler and technology inputs before rerunning a physical or archived experiment. The original source trees include the original paths. The tags do not contain traces, PDKs, generated libraries, binaries or measurement archives. Preserve the original E12, E13 and E14 result directories and their run IDs.

The physical branch from PR 75 diverged at `cb82ece`. Its later changes are available at the physical tag. C12 RTL and the C12 evaluation boundary are separate because kernel controls and monitor accounting changed after the final hardware edit. The D32 tag preserves the unmodified production scorer for comparison. The Folded integration tag includes the production four-product reduction.
