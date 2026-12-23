# SM120 cached-prefill CSA kernels

The [preparation path](prep.py), [batched operator](batch.py) and [reference checks](reference.py) form one flat Python source set for native GPU runs. Put this directory on the Python import path or stage all three files together. The [Level 1 drivers](../../../experiments/level1-rtx5090/) import them directly. The [E4 staging tool](../../../experiments/level2-sm120/e05-operator/prefill/native/stage.py) combines them with the [DSA kernels](../dsa/) and a hash-checked upstream SGLang module. The CPU model has no CUDA imports.

The CUDA launchers use FlashInfer at `4f3c43cf9029a5028fb0b8e039e91f75b44d6fee` with its submodules. Build on Linux with CUDA 13.2 and GNU coreutils. The [builder](build.sh) checks the two pinned headers. It needs no GPU or experiment archive.

```sh
export CUDA_INSTALL_PATH=/usr/local/cuda-13.2
sm120/kernels/csa/build.sh "$FLASHINFER_SOURCE" build/csa
```

The default target produces `index.o` and `attention.o`. Append `index` or `attention` to select a single object. Each translation unit uses a stable logical filename for device symbols across checkouts. The registered replay supplies `CSA_ATTENTION_SOURCE_NAME` to reproduce nvcc file-local symbol names. Use that replay for exact registered image checks.

- [Resident indexer](index.h) configures one 128 Ki request per process. Supply device buffers for 1,024 rows, 64 heads and 32,768 compressed keys, even when the launch processes a shorter even prefix. Each 128-element vector uses 64 packed bytes and one 32-bit word of scales. Supply one FP32 weight per row and head. Keep all buffers allocated through the final launch. Each call to `csa_launch_index` writes 512 IDs per active row on the default stream. Read the returned row metadata only after stream completion.
- [Dual-pool attention](attention.cu) launches the DSv4 kernel for 1,024 rows, a 128-token window and 512 additional slots. Its caller supplies mapped slot lists, lengths, sink weights and paged pools.

The [instruction replay](../../../experiments/level2-sm120/e04-validation/rtx5090/csa/) owns input files, prefix interception, checks and simulator observers. Its [sparse build](../../../experiments/level2-sm120/e04-validation/rtx5090/sparse/build.sh) checks the registered PTX and CUBIN independently of the host executable. Record fresh host hashes after relinking.
