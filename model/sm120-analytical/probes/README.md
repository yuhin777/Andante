# RTX 5090 development probes

Use a dedicated Linux RTX 5090 with SM120, 170 SMs and cooperative launch.
Select it as CUDA device 0, preferably by exporting its UUID in
`CUDA_VISIBLE_DEVICES`. Keep clocks, competing work, driver, source revision,
commands and validation status with each run. Use separate shells for the
standalone compiler and the Python environment. These entry points collect
only calibration and development evidence from the [protocol](../protocol.json).

## Standalone CUDA probes

From `model/sm120-analytical`, put CUDA 12.8 (reference nvcc 12.8.93) and
its cuobjdump on PATH. Use Bash, a compatible C++17 host compiler, nvidia-smi,
gzip and GNU sha256sum. Set `RUN` to a **new** absolute directory under an
existing staging parent. For a copied source tree without Git metadata, export
`ANDANTE_REVISION` with the source commit before running.

```bash
probes/collect.sh "${RUN:?set a new run directory}"
```

[collect.sh](collect.sh) refuses an existing destination and stops on failure.
Keep any partial run for diagnosis and use a new path for a retry. Each group
retains its original source, build diagnostics, compressed SASS, samples,
validation log and SHA-256 manifest. Only the FP4 mixed-issue probe requires
`sm_120a`. The other groups use `sm_120`.

| Directory | CUDA source | Use |
| --- | --- | --- |
| cal01 | independent.cu | Graph launch, CTA barrier, collectives, DRAM chase and L2 stream |
| latency01 | latency.cu | Loaded L2 and DRAM sector rates |
| dep01 | dependency.cu | Register loop transition and memory contrasts |
| sync01 | sync_grid.cu | Cooperative barrier, fence and counter contrasts |
| branch01 | branch.cu | Branch and partial-warp contrasts |
| dispatch01 | dispatch.cu | CTA and warp admission slopes and reserved geometries |
| ctrl01 | controls.cu | Concurrent warp development controls |
| mix01 | overlap.cu | Tensor and scalar issue comparison |
| vector01 | vector.cu | Aligned vector stream comparison |
| hist01 | histogram.cu | Independent shared atomic collision diagnostic |
| burst01 | burst.cu | Independent multi-load queue contrast |

Copy the results to the main checkout's local
`experiments/level2-sm120/e04-validation/results/<run-id>/`, preserving
the directory names. Follow [hardware.md](../hardware.md) to combine the
first six groups with the separate E3 archive on a CPU host. The remaining
groups do not supply parameters to that import.

## Native, forced and activity records

Use a new scratch directory on the GPU host. Set `REPO` to the absolute
Andante checkout path. Use Python 3.12, a CUDA 13.0 compatible driver, NVML,
CUPTI, a C++ compiler, Git, patch and c++filt. The fixture uses PyTorch
2.13.0+cu130, Triton 3.7.1 and nvcc 13.0.88. Resolve the cu130 build from
your PyTorch wheel index. The following pins cover the main dependencies.
Retain the full resolved environment for each run.

```bash
set -e
mkdir tmp
cp -R "$REPO/model/sm120-analytical" .
cp -R "$REPO/experiments/level1-rtx5090/shared-baseline" .
cp "$REPO/experiments/level1-rtx5090/e2-selection/indexer.patch" .
git clone --no-checkout https://github.com/flashinfer-ai/flashinfer.git fi
git -C fi checkout --detach 4f3c43cf9029a5028fb0b8e039e91f75b44d6fee
git -C fi submodule update --init --recursive
python3.12 -m venv env
env/bin/python -m pip install torch==2.13.0 triton==3.7.1 \
  nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88 nvidia-cuda-runtime==13.0.96 \
  nvidia-cuda-nvcc==13.0.88 nvidia-cuda-cccl==13.0.85 nvidia-cuda-cupti==13.0.85 \
  cuda-bindings==13.5.1 nvidia-ml-py==13.615.71 apache-tvm-ffi==0.1.16 \
  nvidia-cutlass-dsl==4.9.0 nvidia-cutlass-dsl-libs-cu13==4.9.0 \
  ninja==1.13.2 numpy==2.5.5 einops packaging requests tqdm tabulate portalocker setuptools
# Source archives and some wheel layouts omit build-time links.
mkdir -p fi/flashinfer/data
for name in csrc include; do
    test -e "fi/flashinfer/data/$name" || ln -s "../../$name" "fi/flashinfer/data/$name"
done
for name in cccl cutlass spdlog; do
    test -e "fi/flashinfer/data/$name" || ln -s "../../3rdparty/$name" "fi/flashinfer/data/$name"
done
source sm120-analytical/probes/env.sh
test -d "$CUDA_HOME/lib64" || ln -s lib "$CUDA_HOME/lib64"
test -e "$CUDA_HOME/lib/libcudart.so" || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
python -m pip check
{ python -m pip freeze; nvcc --version; } > env.txt
python -c 'import reference as r; e=r.metadata(); print(e); assert e["cuda"]=="13.0" and e["gpu"]=="NVIDIA GeForce RTX 5090" and e["sms"]==170'
```

Source [env.sh](env.sh) from this directory each session. Its PYTHONPATH
selects the pinned FlashInfer source and the [shared fixture](../../../experiments/level1-rtx5090/shared-baseline/).
Keep Python assertions enabled. The fixture checks the checkout and source
digests and records the GPU UUID, driver and package versions. The forced
driver also verifies the E2 patch, binding and device header hashes.

```bash
set -e
p=sm120-analytical/probes
python "$p/native.py" smoke --only b2-q64-h24k-random
python "$p/native.py" fresh
python "$p/forced.py" forced --patch indexer.patch --build-only
python "$p/forced.py" force_smoke --patch indexer.patch --only b2-q64-h224k-random
python "$p/forced.py" forced --patch indexer.patch
python "$p/activity.py" fresh activity
```

Keep `fresh/`, `forced/`, `activity/` and `env.txt` with the local E4 run.
Native B0/B1 records bind untimed work and stock graph metadata to validated
CUDA event samples. [Forced controls](forced.md) isolate the B1 EXACT stage.
Collect CUPTI kernel labels separately in the same environment and source
location as the native run. Keep all timing and activity labels out of
prediction inputs. Use `--resume` only with native or activity collection.
Native resume rejects a partial case. Use a fresh destination for that case.

## Additional development evidence

Collect the [untimed numerical replay](#untimed-numerical-replay) plus
the following independent groups for [the complete CPU run](../suite.md).
The isolated forced control and the two complete fallback graphs have
different timing boundaries. Use new directories for every capture.

| Directory | Evidence |
| --- | --- |
| graph_floor01 | [Empty graph increment and device service](graph_floor.md) |
| sector-cg, sector-ca, mid-cg, mid-ca | [Warp references and sector sharing](sector.md) |
| pipe01 | [Warp operand and BF16 dependency contrasts](pipe.md) |
| indirect01 | [Generic and dependent halfword loads](indirect.md) |
| corun01 | [Co-resident load and compute warp groups](corun.md) |
| amax-base, amax-wide | [Shared atomic maxima and independent conflict patterns](amax.md) |
| prefix_load01 | [Single-owner strided histogram reads](prefix_load.md) |
| pdl | [Paired programmatic dependent launch](pdl.md) |
| stock-exact | [Unmodified indexer with constructed inputs](stock_exact.md) |
| full-exact | [Threshold intervention in a separate build](full_exact.md) |

## Untimed numerical replay

In the same isolated environment, run `python "$p/numerical.py" numerical01`
with a new output directory. This pass opens no old measurement file. It
regenerates historical fixtures, executes the fused B1 mapping with an
independent numerical check and exercises the tied last row under the stock
selector. The lower attention entry exposes a log2 FP32 LSE in a separate
invocation. The original public path must still produce the same BF16 output.

On the CPU host, compare the evidence against the archived fixture and
outputs. Use the E1 context sweep for `E1` and the GPU run for `DATA`.

```bash
python3 numerical_check.py "$DATA/numerical01" "$E1" "$DATA/fresh" "$DATA/forced" "$NEW_REPORT"
```

A match links an untimed replay to the earlier record. The original E1
call still did not export LSE. Forced cases bind by the input weights,
selected IDs, mapping and pass count. They do not establish a complete
operator measurement or directly observe BF16 output inside a forced grid.
