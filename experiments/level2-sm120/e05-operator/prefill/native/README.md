# Native SM120 prepared prefill

Use [prepared batches](prepared.md) for finite sparse-path comparisons.
See [V7 service probes](service.md) and [direct preparation](direct.md) for the calibrated grid replay.
See the earlier [campaign protocol](protocol.md) for the synthetic complete
operator and the matched native throughput and traffic measurements.
This page describes the earlier prepared-input control and shared setup.

This B1 test uses one resident history and 1,024 fresh causal rows at a final
length of 131072, 262144 or 524288 tokens. It runs all five MXFP4 geometries
in the workload contract at Andante revision `b3dd274`. Operands are seeded
fixtures. Kimi and Mistral deliberately share their index inputs. Mistral
assumes a full-index layer with RoPE, 64 attention heads, scale
`128**-0.5` and 656-byte FP8 latent records. The archived FP8 adapter calls
this storage family DSV3.2. Kimi uses SGLang with three 32-head passes and
their layout copies. ERNIE uses the E01 Triton consumer including its sink.
GLM uses 528-byte NoPE records. CSA uses the shared baseline's compact
two-pool fixture and requests sink-inclusive base-2 LSE from FlashInfer.

## Prepare the sources

From the repository root, set `RUN` to a new absolute scratch directory
outside the checkout. The [DSA](../../../../../sm120/kernels/dsa/) and
[CSA](../../../../../sm120/kernels/csa/) kernels ship in this tree. Retrieve
the upstream SGLang module once. The staging tool checks its SHA-256 before
writing the package and records all source hashes. Keep that package with
the run. The campaign protocol uses the same download with `suite.py stage`.

```sh
mkdir -p "$RUN"
revision=371db3c1e15260ebc39ac9b74c71bf67fc28300d
curl -fLsS "https://raw.githubusercontent.com/sgl-project/sglang/$revision/python/sglang/kernels/ops/attention/dsa/triton_sparse_mla_prefill.py" \
  -o "$RUN/triton_sparse_mla_prefill.py"
native=experiments/level2-sm120/e05-operator/prefill/native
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

## Check on RTX 5080

Run on the reserved GPU. Keep Python assertions enabled. The default mode
checks the source inventory, the FlashInfer source pins, eager numerics and
two CUDA graphs with and without stage markers. It collects no timing data.

```sh
python -B "$RUN/package/capture.py" --output "$RUN/check" \
  --context 131072 262144 524288
```

Each `<context>/<workload>.json` identifies the little-endian signed int32
ID matrix and any physical mappings by shape and SHA-256. IDs are strictly
ascending. All rows in these long fixtures have a full list. GLM emits
expanded groups plus the visible tail followed by -1 padding to 2176 slots.
ERNIE appends the last 128 positions. Both use identity physical addressing,
as do Kimi and Mistral. For CSA, map a logical entry `j` using
`table[0, j // 64] * 64 + j % 64` with the corresponding local or compressed
table. The local interval for row `r` ends just before `L - 1024 + r + 1`.
CSA LSE is stored as a separate little-endian FP32 matrix.

The DSA references dequantize every candidate and compare every retained
score bit and ID against the signed weighted-ReLU solution, with larger ID
winning ties. The deliberately bounded dyadic inputs do not discriminate
general FP32 accumulation orders. CSA uses the shared ordered reduction and
FP8-weight error tests, plus an absolute LSE tolerance of `1e-5`. All
attention rows and heads are checked. The graphs must regenerate IDs,
mappings, BF16 output and required LSE exactly after overwriting the buffers.

## Later RTX 5090 measurement

Only after the target board is available, set `EXPECTED_UUID` from the
selected physical board's reservation and expose that board alone. The
measurement gate checks the UUID, product, SM count and capability. Limit
work further with `--workload csa` or any subset of the five names.

```sh
python -B "$RUN/package/capture.py" --mode measure --uuid "$EXPECTED_UUID" \
  --output "$RUN/measurement" --context 131072 262144 524288
```

Use the unmarked CUDA graph total as the resident B1 interval. A separate
marked graph gives index, optional mapping and attention diagnostics.
Each series has ten warmups and 21 event samples in microseconds, with
board telemetry before and after. Retain the raw samples. Treat the marked
intervals as diagnostics only. This boundary excludes model preparation,
host submission cost, request recycling and concurrent producer traffic.
These tests alone cannot establish steady-state throughput or speedup.
