# Andante SM v1 Microarch Brief (proposed)

Andante reallocates the area budget of Allegro's native K64 FP4 lanes to an independent sparse indexer. Its four Tensor Cores retain BF16/FP16 attention and the K32 mixed-format paths, including E2M1 inputs. Net SM area depends on the implemented macro and its peripherals. The baseline organization and instruction forms are described in the [Allegro Microarch Brief](microarch_brief.md) and [Supported PTX](supported_ptx.md#dense-mma).

## 1. Top-level organization and resources

```mermaid
flowchart LR
    subgraph INDEX["Independent sparse indexer"]
        CIM["CIM loader, FP4 scoring and local reduction"] --> SEL["Shared exact Top-K"]
        SEL --> OUT["Result buffer"]
    end
    SMEM["Query and index Keys in SMEM"] --> CIM
    SCORE["Optional: reduced scores"] --> SEL
    IDS["Optional: selected IDs"] --> OUT
    MASK["Optional: tile mask"] --> OUT
    OUT --> ATT["Sparse attention on Tensor Core + SIMT"]
    KV["Main KV"] --> ATT
```

### Changes from Allegro

| Change from Allegro | Add | Remove |
| --- | --- | --- |
| Hardware | SMEM loader, digital SRAM-CIM with resident Keys and local score reduction, shared exact Top-K with pooled winner pages, and an ID/mask result buffer. | 64 native K64 FP4 dot lanes per Tensor Core (256 per SM). |
| Instructions | Three proposed Andante operations. `idx.score_select` scores Q/Keys in CIM and publishes selected IDs. `idx.select` selects from supplied candidate scores and publishes IDs. `idx.publish` delivers preselected IDs or a tile mask directly. | Both native K64 `tcgen05.mma` kinds, `kind::mxf4` and `kind::mxf4nvf4`, across all supported operand and scale variants. Kernels using either kind need an alternative compute path. |

The selector shares winner pages across active queries. At fixed capacity, larger K reduces row concurrency. The CIM loader competes with attention for SMEM service. [Baseline dot array](../rtl_specs/tensor_core/blackwell_tc_dot_array.md) · [SMEM fabric](../rtl_specs/smem/blackwell_smem_fabric.md)

## 2. Instruction scheduling

The indexer can select from supplied scores or score resident Keys while selecting. Attention on the Tensor Cores and SIMT units can overlap indexing for a later query group once its own selection and KV operands are available.

### 2.1 Prefill data flows

| Workload | Index operation and expected benefit | Cost to include |
| --- | --- | --- |
| [QSA](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py) | FP8 block scores → `idx.select` offloads selection of up to 512 blocks per Query. | Score transfer, four original KV tokens per block and the 0–3 visible tail tokens. |
| [MSA](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/README.md) | FP8 block scores → `idx.select` per GQA group. Reserve forced blocks within the typical 16-block budget. | Software builds reverse CSR so multiple Queries can reuse each 128-token KV block. |
| [SALE](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py) | INT4 scoring and per-head thresholds → `idx.publish` delivers the native tile mask to FP16 attention. | Compare publication with direct mask consumption. The workload still pays for INT4 scoring. |
| [DSA](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) | FP8 per-token scores → `idx.select` offloads exact Top-2,048 for one Query. | Deeper winner storage reduces row concurrency at fixed capacity. Each ID triggers a token gather. |
| [CSA](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py) | `idx.score_select` reduces weighted FP4 head scores over resident Keys and selects 512 global IDs. Scoring can overlap the previous group's BF16 attention. | Shared bandwidth for Key refill and attention over compressed KV plus the local window. |
| [CSA2 encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json) | Layer 2 uses `idx.score_select` for Top-512. Layers 3–7 use `idx.publish` to reuse its IDs across attention passes. | Measure one selection, six attention passes and the cost of saving and reloading IDs. |

### 2.2 Evaluation

Compare the original SM, relocated FP4 arithmetic beside ordinary SRAM, and digital SRAM-CIM. Match Key capacity, selector, scheduling and instruction coverage between the two relocation designs. Sweep array width, winner storage and concurrent Queries. Check selected IDs or masks and attention outputs for each workload, then measure whole-operator time and energy, including replacement of any removed K64 MMA in other stages. Compare total SM area under matched implementation conditions.
