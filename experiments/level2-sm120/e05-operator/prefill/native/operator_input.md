# Synthetic complete-operator inputs

The complete operator starts with 1,024 BF16 hidden rows of a single
request, synthetic model parameters and an existing prefix at length
`L - 1024`. It ends at the BF16 sparse latent attention result for every
head, plus sink-inclusive base-2 FP32 LSE for CSA. Keep this series separate
from the [prepared index controls](README.md). Compare two execution paths
only at the same boundary and with matching prepared-input fingerprints.

## Scope

These seeded model-scale fixtures test the work and dependencies at an
explicit operator boundary. They do not load checkpoint weights. Prefix
caches are generated independently at setup. This excludes prefix execution,
output projection, downstream gates, distributed communication and model
quality. The adapter is a single-device reference implementation. Count
recurring conversions on each measured path, including any canonical layout
adapter added by an offload implementation.

**CSA** uses `csa_synthetic_hidden_to_latent_v1`. The shared baseline's
`Batch.prepare` executes the 4096-wide hidden projections, normalized query
adapter, rotation, learned overlapping four-token compression, MXFP4
packing and two paged KV appends. Each request has its own previous four
tokens projected with the shared compressor and its own paged histories.
The full batch oracle validates selection, mapping, cache writes and
attention. The direct FlashInfer consumer must agree on BF16 output and
its LSE is compared to a separate FP32 gathered reference. The adapter
materializes the batch API's returned Q and signed weights into persistent
buffers. These copies run inside preparation so the serial, marked and
split graphs can all use identical device addresses.

**DSA** uses `dsa_synthetic_hidden_to_latent_v1`. The table fixes the
projection dimensions from each pinned configuration. The key latent has
width 512. The attention consumer, cache format, score scale, index
shape and causal support follow the [native fixtures](README.md).

| Configuration | Hidden | Q rank | Nonrotary + rotary | Index heads | Main heads |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GLM](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) | 4096 | 1536 | 256 + 0 | 32 | 64 |
| [ERNIE hybrid MLA](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/32b76b6af10728554292bfc0f53e5dbb827109b4/config.json) | 4096 | 1024 | 192 + 64 | 64 | 64 |
| [Kimi](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) | 7168 | 1536 | 128 + 64 | 32 | 96 |
| [Mistral](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/9bc535781e2938f0cc827614ba863070ccf44591/config.json) | 6144 | direct | 64 + 64 | 32 | 64 |

Each replay projects and normalizes queries and KV, absorbs each head's
nonrotary query into the shared KV basis and writes the incoming cache.
It also projects signed head weights and index Q/K and packs fresh MXFP4
values and scales. GLM performs [per-feature gated four-token pooling](https://github.com/vllm-project/vllm/blob/974bded893a932e06b62e25f64b61b079d642c52/vllm/models/glm5next/common/attention.py#L387-L410).
GLM and [ERNIE](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/attention.py#L1008-L1028)
use a BF16 Hadamard transform. Kimi has no index rotation. [Mistral](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/models/mistral_large4/modeling_mistral_large4.py#L132-L145)
uses normalized direct index queries and separate per-head log-position
scales for index and main attention.

Synthetic choices include BF16 projection weights, unit normalization
gains except a 0.6 latent KV gain, absolute positions with a single
base-10000 pair rotation for nonempty rotary slices, and fixed model seed
1000713. The synthetic DSA rotary transform pairs adjacent inputs and stores
all first components followed by all second components. Long-context rotary
rescaling, checkpoint-specific channel order, model-specific fusion, exact
checkpoint norms and quantized projection kernels are outside this
contract. Mistral's MXFP4 index is an explicit comparison assumption.

## Shapes and checks

For a DSA row let `D` be the hidden width, `A` the Q rank or `D` for
direct Q, `N` and `R` the nonrotary and rotary widths and `I` and `H`
the two head counts. The following are logical BF16 matrix shapes stored
with the input axis last.

| Parameter | Shape | Result per row |
| --- | --- | --- |
| Optional adapter | `[A,D]` | `A` normalized channels |
| Main Q | `[H*(N+R),A]` | `H` queries |
| Per-head absorption | `[H,512,N]` | `H` queries of width `512+R` after adding the rotary slice |
| KV | `[512+R,D]` | One latent and rotary tail |
| Index Q | `[128*I,A]` | `I` D128 queries |
| Index K and head weights | `[128+I,D]` | One D128 key and `I` signed weights |
| GLM gate | `[128,D]` | 128 gates normalized across four adjacent tokens |

GLM appends 256 complete index groups. CSA appends 256 compressed keys
and updates both KV pools. Other DSA paths append 1,024 token keys,
including ERNIE's last 128 positions outside its current remote visibility.
The indexed prefix is never overwritten by the append. All requests own
their writable tensors. Model seed and parameter tensors are independent
of the request seed. CSA recomputes previous-token compressor activations
with the shared matrices.

The DSA preparation gate compares every new MXFP4 query and key against
the shared independent packing oracle. It dequantizes Q and the full key
history, computes all eligible dots with TF32 disabled, applies the ordered
FP32 epilogue and selects larger IDs at cutoff ties. The 32-head profile
pads the last 32 terms of the 64-head reference with zeros. It requires
exact retained-score bits, IDs and mapped support and checks every
attention head against FP32 softmax over the actual decoded cache. The
FP32 dot check applies to this fixture. It cannot establish arbitrary
adversarial two-stage K64 arithmetic. The independent checks start at
projected operands and stored cache bytes. They do not certify equivalence
to a particular model's checkpoint or its fused projection arithmetic.

## Driver

Place `operator_input.py` and `test_operator_input.py` alongside the
unmodified `package4/` generated by [stage.py](stage.py). Use the same
pinned environment as the native fixtures. From that bundle run the
offline input checks and, on a reserved 5080, the GPU correctness pass.

```sh
python -B test_operator_input.py
python -B test_operator_input.py --gpu-output "$RUN/input-check" \
    --context 131072 262144 524288
```

`make_request(torch, name, length, seed)` returns a validated request.
Capture its zero-argument methods in order, `prepare`, `index`, `mapping`,
`attention`. The map stage is empty for identity consumers. A new
`prepare` must precede any use after `poison()`. Retain the request for
the life of the graph. Keep request streams independent. The model
parameters are shared across the live same-profile batch. The
`results` sequence is IDs, any mutable mapped lists, BF16 output and CSA
LSE when required.

The JSON record distinguishes immutable model weights, hidden input, the
prepared index and main-attention operands, and final outputs by SHA-256.
The prepared-input digest includes packed index Q, scales, packed index
K, scales, request-specific signed weights, main Q, physical KV pools,
any sink and CSA page tables, in that order. Hash outside timing.
Matching seeds alone cannot establish matching bytes across boards.
