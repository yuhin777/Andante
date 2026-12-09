# MiniMax M3 sparse-attention acceptance kernel

One Vortex kernel launch runs two CTAs with the same BF16 Q, K and V. Only the MXFP4 index keys change. Each CTA scores three 128-token blocks, selects two on SIMT, gathers all 256 selected tokens and writes a BF16 output vector to global memory. One physical M32N64 Tensor Core handles the index QK, attention QK and PV.

## Source and reduced geometry

The released model has 64 query heads, four KV heads and four index heads, D=128 in both branches, 128-token blocks, and a budget of 16 blocks. It reserves the current local block and zero initial blocks. MiniMax's SM100 FP4 operator supplies a raw FP32 maximum over the visible token dots in each block. Selection belongs to its caller. The independent Torch scoring reference dequantizes logical E2M1 vectors and takes a token maximum. The attention reference constructs a dense token mask from the selected block IDs and evaluates scaled softmax and PV. [Model configuration](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json#L101-L106) · [Local-block policy](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json#L169-L171) · [SM100 FP4 operator](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/README.md#fp4-score-computation) · [Scoring reference](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/test_fp4_indexer.py#L273-L327) · [Attention reference](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/test_sparse_atten.py#L201-L281)

- Each case uses one query at absolute position 383, one group and one head, three identity-mapped pages, and two winners. The final query sees every token in all three full blocks. Block 2 is local. The better-scoring block among 0 and 1 gets the remaining slot. Strict comparison in ascending block order gives the lower historical ID on equal scores. Cutoff ties are outside the reference comparison. Upstream sorts selected IDs in ascending order and supports forced blocks. [Forced-block tests](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/tests/smoke/test_sparse_topk_forced.py)
- All 128 index coordinates participate in E2M1 K64 overwrite plus K64 accumulate. Q's E8M0 K32 scales are 0.5, 2, 0.5, 2. All K scales are 1. The four groups use distinct Q magnitudes and the two K64 halves have different K bytes. The winning historical block has a single peak at token 93 or 117 and a lower mean than the losing block. Both max pooling and the second 64-token tile affect the result.
- The BF16 Q, K and V have logical D=128 with zero features 16 through 127. The kernel elides those zero coordinates and retains the original scale of 1/sqrt(128). It computes and exports all 16 nontrivial features. The TC replicates a single query across its 32 physical rows so the warp can extract 32 different token columns per read pair. Replicated rows represent one logical query.
- The two int32 IDs correspond to the source query-to-KV layout [Hkv, total_q, topK] = [1,1,2]. Each occupied inverse CSR row contains query 0 exactly once. Direct traversal of the two selected rows implements the same gather, without allocating a CSR or schedule. Multi-query inverse mapping, groups sharing blocks, padding, and model-sized fanout remain outside coverage. MiniMax's SM100 CSR builder supports budgets starting at four. This reduced shape runs on Vortex. [Index layout and CSR contract](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/README.md#quick-start)

## Attention arithmetic and oracle

For each selected block, SIMT finds the maximum scaled BF16 QK logit, exponentiates its differences and sums the unrounded values in FP32. Each unnormalized exponential rounds to BF16 for the eight BF16 K16 PV commands. SIMT divides the FP32 PV accumulator by that block's FP32 row sum and rounds the partial vector to the upstream default BF16. The two partials are weighted by their softmax masses. Given block peaks m and row sums s, the kernel evaluates the relative masses as s × exp(m − max_peak). This equals exp(LSE − max_peak), avoids a pair of logarithms, and preserves the effect of the unequal block maxima. The final output rounds to BF16. [SM100 block softmax](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/src/sm100/fwd/atten_fwd.py#L2284-L2341) · [Block epilogue](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/src/sm100/fwd/atten_fwd.py#L2796-L2818) · [Default partial precision](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/interface.py#L617) · [Split combination](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/src/sm100/fwd/combine.py)

The host decodes the logical input before packing and evaluates token dots and a dense masked softmax in double precision. It separately models BF16 exponential, block partial and output rounding. Scores, IDs, and all 16 output bit patterns must match this precision oracle exactly in each case. The additional dense comparison allows an absolute error of 0.125, two BF16 steps in the [8,16) output range, covering the extra intermediate rounding. Both cases share the physical BF16 input buffers. The trace checker independently derives expected K and V read addresses from the host reference IDs and reads the LSU byte strobes for the final outputs.

The SIMT exponential uses FP32 fused multiply-adds and power-of-two rescaling. Its degree-seven polynomial covers a reduced interval of ±ln(2)/2. Values below −104 round to zero in FP32. The host checks the same expression against double-precision exp at one million grid intervals and each range-reduction boundary down to underflow, allowing two FP32 ULPs. The original toolchain expf uses emulated FP64 arithmetic on RV32F.

## Preparation, traffic and timing

On the host, the test generates its quantized fixtures, packs or transposes every candidate into aligned DXA panels, uploads inputs and programs a 1D descriptor. These steps precede the timed kernel. Each 3,072-byte panel contains 1,024 bytes of physical A rows and 2,048 bytes of physical B columns. Selected K and V use distinct regions. V panels include a zero A placeholder which SIMT replaces with the computed BF16 P values in SMEM. Per case, 12 scored panels transfer 36,864 bytes and 20 selected attention panels transfer 61,440 bytes. The latter carry 16,384 logical nonzero-coordinate K/V bytes (256 tokens × 16 stored coordinates × 2 bytes × K and V). Replication, panel padding and host transposition are relevant when comparing these cycles with another schedule.

The kernel initializes scale TMEM and first stages the lower K64 score panel. It stages each upper panel asynchronously into a second SMEM buffer while issuing the lower-half MMA. A one-warp implementation waits for each MMA before consuming or overwriting its result. It selects after scoring all candidates, then performs QK, block softmax, PV and the final combine. Cross-query overlap and a warp-specialized schedule require additional work in flight. These choices describe the acceptance kernel's schedule.

Run on ICT server 32 by default (fall back to the RTX 5080 server only if ICT server 32 cannot be reached, unless another server is explicitly specified) from a prepared, pinned Vortex worktree.

```bash
integration/vortex/prepare.sh
integration/vortex/msa/run.sh
```

The harness uses one RV32F core, four hardware warps, 32 lanes, single issue, 64 KiB SMEM and the production TMEM response path. Simulation-only trace and metric defines observe the model. The complete log is in the Vortex build directory under tests/regression/vortex_blackwell_msa/msa.log. Recheck an archived log with `python3 integration/vortex/msa/check_trace.py path/to/msa.log`. Timing endpoints use the first accepted scoring descriptor or first accepted dot beat and the LSU handshake enabling the last output byte. The CSR stage markers are sampled on the warp at software boundaries.

### RTX 5080 production-configuration replay

| Observation | Input 0 | Input 1 |
| --- | ---: | ---: |
| FP32 block scores | 17, 48, −10.75 | 48, 17, −10.75 |
| Historical and local IDs | 1, 2 | 0, 2 |
| BF16 outputs matching the precision oracle | 16/16 | 16/16 |
| Maximum absolute dense-reference error | 0.053402 | 0.045379 |
| First scoring descriptor acceptance to final store, cycles | 73,852 | 72,418 |
| First scoring dot issue to final store, cycles | 73,847 | 72,413 |
| Dot edges while a DXA copy was live | 374 | 384 |
| Dot edges coincident with a DXA SMEM write | 53 | 54 |
| Warp entry to scale-window completion marker, cycles | 581 | 513 |
| Final score barrier to selected-ID stores, cycles | 1,652 | 1,631 |
| Selected-ID stores to first selected K read, cycles | 1,260 | 1,104 |

Each case transferred 1,536 distinct 64-byte DXA reads, 32 accepted MMAs and 2,048 dot beats. The checker confirms 16,384 D bank acknowledgements per case and observes all 32 final output byte strobes. The first four BF16 output words were 412b, 4130, 4131, 4132 in case 0 and 4114, 4114, 4116, 4116 in case 1 (hex). Removing the block-peak factors in the combine in an isolated kernel caused all 32 output comparisons to fail. Moving a selected case-0 K line to an unselected block in a copy of the trace failed the address check. Dropping one output byte enable failed the store check.

The following warp mcycle markers include scalar instructions, waits and sampling overhead. Read each row left to right. Subscripts 0 and 1 represent the selected historical and local blocks in execution order.

| Input | Warp entry | Scales ready | IDs selected | K0 ready | P0 ready | Partial 0 | K1 ready | P1 ready | Partial 1 | Output fenced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 311 | 892 | 18,495 | 23,299 | 29,649 | 46,598 | 50,590 | 56,427 | 73,277 | 76,942 |
| 1 | 77,335 | 77,848 | 94,854 | 99,321 | 105,283 | 122,104 | 126,073 | 131,891 | 148,712 | 152,283 |
