# E1. Full-batch software baseline

Measure a cached prefill chunk of one DeepSeek-V4-Flash CSA layer on one RTX 5090. Every request in a batch shares model weights and has its own hidden states, causal bounds, historical keys, KV page permutations and dynamic Top-512 result. The full-batch graph runs the prep GEMMs across all query rows, makes one ragged SM120 indexer call, then consumes its request-local IDs in one DSv4 dual-cache sparse MLA call.

Run the current matrix with `bash run_matrix.sh` from the Level 1 directory. Each invocation first attempts B32/1M with 2,048 new queries. Each successful point gets 21 uninstrumented and 21 stage-marked replays plus a separate Nsight Systems capture. Reserve B1/128K with 1,024 new queries for E4.

### Earlier 128-query characterization

The 128-query fixture supports the representative hardware-counter profile. The context-length sweep additionally covers 4K, 8K, 16K, 32K, 64K, 96K, 128K and 256K at batches 1 and 32, with 128 new query rows per request.

| Shape | Batch | Final raw tokens/request | Cached raw tokens/request | Visible compressed keys, first–last query | Use |
| --- | ---: | ---: | ---: | ---: | --- |
| b1-h32k | 1 | 32,768 | 32,640 | 8,160–8,192 | Characterization |
| b1-h128k | 1 | 131,072 | 130,944 | 32,736–32,768 | Characterization |
| b4-h32k | 4 | 32,768 | 32,640 | 8,160–8,192 | Characterization |
| b4-h128k | 4 | 131,072 | 130,944 | 32,736–32,768 | Original validation case |

## Workload and timing

The first kernel projects 4,096-wide BF16 hidden states to the 1,024-wide query latent. Preparation includes the 64-head attention and index query projections, local KV and head-weight projections, RMS normalization, 64-lane YaRN RoPE with θ=160,000, and the normalized Hadamard transform for the indexer. Separate 512- and 128-wide learned compressors perform BF16-weight projections with FP32 accumulators, per-feature eight-token gated pooling at stride four, normalization and RoPE. Cached projections for the four preceding tokens contribute to the first group. Page tables and synthetic historical cache contents are resident at entry. The dense BF16 GEMMs use seeded weights in place of the released checkpoint's FP8 projection path. [Pinned model](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py) · [Configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/config.json)

Preparation packs the index Q and appended compressed K as E2M1 with UE8M0 scales per 32 lanes. New local and compressed attention entries use 448 scaled E4M3 lanes plus 64 BF16 rotary lanes per entry, in independent 64-slot paged pools. The FlashInfer indexer evaluates up to 64 heads of width 128 over each request's visible compressed history. It fuses native MXFP4 scoring with deterministic Top-512 selection. Valid IDs are in ascending logical order, with larger IDs winning score ties. A Triton kernel maps the IDs through that request's compressed page table and emits the 128-token causal sliding window through its local page table. The DSv4 kernel consumes both lists, the BF16 attention query and FP32 sinks, and writes BF16 output for 64 heads of width 512. The interval ends at this head output, before inverse RoPE, output projection or FFN. [FlashInfer revision](https://github.com/flashinfer-ai/flashinfer/tree/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee)

An uninstrumented CUDA event pair encloses one whole CUDA graph replay on one stream, after at least one second of warm replays and five additional warmups. Each shape has 21 warm-cache samples. The samples include inter-kernel gaps. Inputs, resident history, JIT, graph capture and validation stay outside the events. A second graph records three external event markers on the same replay. Its sparse interval starts immediately before index row setup and ends after the final output write. Systems captures a separate node-level replay per shape and identifies the first score kernel that actually processes its length class. Compute profiles all kernels from one eager B1/128K execution with hardware replay and application clock/cache settings. Counter collection and timeline tracing run separately from the latency samples.

## Reproduce

Use an SM120-compatible PyTorch and Triton environment with the pinned FlashInfer checkout and submodules, NVIDIA driver, CUDA 13.2 compiler and Nsight tools. Set `CUDA_HOME`, add its `bin` directory to `PATH`, then run from this directory.

```sh
python check_prep.py
python -u run.py validate
bash measure.sh
NSYS=/path/to/nsys NCU=/path/to/ncu bash profile.sh
# In unprivileged containers where ERR_NVGPUCTRPERM blocks Nsight Compute counters:
SKIP_NCU=1 NSYS=/path/to/nsys bash profile.sh
```

Setting `SKIP_NCU=1` skips only the auxiliary Nsight Compute counter pass and records `data/ncu-status.txt`; all CUDA-event latency replays, stage-marked intervals, and Nsight Systems (`nsys`) node/stream timeline exports run natively without `ncu`.

The validation run checks incoming index-operand packing, exact selected IDs, counts and selected scores against unpacked FP64 dot products with the specified FP32 head reduction and causal tie resolution, every selected physical address against a scalar mapper, full incoming DSv4 cache writes against independently rounded logical vectors, and every BF16 head output against dense FP32 attention over selected entries, window and sinks. Independently regenerated graph outputs and winner lists must match the validation hashes per request. The preparation check compares the projections, compressor overlap and transformations to a separate eager formulation. [Preparation check](check_prep.py) · [FP4 and sparse attention oracles](reference.py) · [E1 batch assembly](batch.py)

## Completed runs

- [4-shape 128-query characterization (`andante-e1-char-5090-20261204T081234Z`)](results/andante-e1-char-5090-20261204T081234Z.md)
- [16-shape 4K–256K context sweep (`andante-e1-sweep-5090-20261204T081711Z`)](results/andante-e1-sweep-5090-20261204T081711Z.md)
- [24-shape 1K/2K prefill matrix (`andante-level1-matrix-5090-20261204T083000Z`)](../results/andante-level1-matrix-5090-20261204T083000Z.md)
