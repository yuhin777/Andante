# Native operators

Use [the four scheduling policies](batched.md) to collect the matched
anchors or stage an operator kit for [E9](../../../level4-serving/e9-serving/README.md).
[Serial acquisition](../serial-sweep.md) supplies additional batch sizes.
Keep the GPU identity, environment, source manifest and inputs with every run.

## Prepare the sources

From the repository root, set `RUN` to a new absolute scratch directory
outside the checkout. The [DSA](../../../../sm120/kernels/dsa/) and
[CSA](../../../../sm120/kernels/csa/) kernels ship in this tree. Retrieve
the upstream SGLang module once. The staging tool checks its SHA-256 before
writing the package and records all source hashes. Keep that package with
the run.

```sh
mkdir -p "$RUN"
revision=371db3c1e15260ebc39ac9b74c71bf67fc28300d
curl -fLsS "https://raw.githubusercontent.com/sgl-project/sglang/$revision/python/sglang/kernels/ops/attention/dsa/triton_sparse_mla_prefill.py" \
  -o "$RUN/triton_sparse_mla_prefill.py"
native=experiments/level2-sm120/e4-operator/native
python3 -B "$native/test_capture.py"
python3 -B "$native/stage.py" --sglang "$RUN/triton_sparse_mla_prefill.py" --output "$RUN/package"
```

## GPU environment

Reuse the Level 1 environment where available. For a new Linux host use
Python 3.12, CUDA toolkit 13.2 with a compatible driver, GCC 13, Git, Ninja,
NVML and one visible physical board. Set `RUN` to the absolute path containing
the transferred package. The following setup pins the main dependencies.
Retain the installed package list and CUDA compiler version with the run.

```sh
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
python3.12 -m venv "$RUN/env"
. "$RUN/env/bin/activate"
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install triton==3.6.0 numpy==2.5.5 nvidia-ml-py==13.615.71 \
  apache-tvm-ffi==0.1.16 'nvidia-cutlass-dsl[cu13]==4.8.1' ninja
git clone https://github.com/flashinfer-ai/flashinfer.git "$RUN/fi"
git -C "$RUN/fi" checkout --detach 4f3c43cf9029a5028fb0b8e039e91f75b44d6fee
git -C "$RUN/fi" submodule update --init --recursive
BUILD_NVEP=0 python -m pip install -e "$RUN/fi"
python -m pip freeze > "$RUN/packages.txt"
nvcc --version > "$RUN/nvcc.txt"
```
