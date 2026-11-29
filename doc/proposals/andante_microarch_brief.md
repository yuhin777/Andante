# Andante SM v1 Microarch Brief (proposed)

Andante reallocates the area budget of Allegro's native K64 FP4 lanes to an independent sparse indexer. Its four Tensor Cores retain BF16/FP16 attention and the K32 mixed-format paths, including E2M1 inputs. Net SM area depends on the implemented macro and its peripherals. The baseline organization and instruction forms are described in the [Allegro Microarch Brief](microarch_brief.md) and [Supported PTX](supported_ptx.md#dense-mma).

## 1. Top-level organization and resources

```mermaid
flowchart LR
    subgraph INDEX["Independent sparse indexer"]
        SEQ["Group sequencer and GMEM loader"] -->|Private Q buffer and two Key banks| CIM
        CIM["CIM loader, FP4 scoring and local reduction"] --> SEL["Shared exact Top-K"]
        SEL --> WB["Group writeback and release"]
    end
    IN["Descriptor and index operands in GMEM"] --> SEQ
    SMEM["Query and index Keys in SMEM"] --> CIM
    SCORE["Optional: reduced scores"] --> SEL
    SEL --> OUT["IDs and valid count in CTA SMEM"]
    WB --> GLOBAL["IDs, counts and per-group ready flag in GMEM"]
    GLOBAL -->|Device acquire then global loads| SW
    OUT -->|Shared load| SW["SIMT: resolve KV addresses"]
    BYPASS["Existing IDs or tile mask"] --> SW
    SW -->|Schedule KV reads| ATT["Sparse attention on Tensor Core + SIMT"]
    KV["Main KV"] --> ATT
```

### Changes from Allegro

| Change from Allegro | Add | Remove |
| --- | --- | --- |
| Hardware | Digital SRAM-CIM with a peak of **128 FP4 K64 dot products per SM cycle**, local score reduction and exact Top-K with private winner pages. The loader accepts SMEM inputs or autonomously fetches from GMEM. A per-SM group sequencer and writeback path publish results to GMEM. | 64 native K64 FP4 dot lanes per Tensor Core (256 per SM). |
| Instructions | `idx.score_select` scores Q/Keys and selects winners. `idx.select` selects from supplied scores. Both deliver IDs and counts in CTA SMEM. The descriptor form `idx.score_select.async` fetches operands and publishes each group's IDs and counts in GMEM. | Both native K64 `tcgen05.mma` kinds, `kind::mxf4` and `kind::mxf4nvf4`, across all supported operand and scale variants. Kernels using either kind need an alternative compute path. |

One K64 dot product spans 64 FP4 element pairs. A CSA candidate with 64 heads of dimension 128 consumes 128 K64 dots, giving an arithmetic ceiling of one reduced score per SM cycle. Sustained throughput also depends on refill, reduction, selection and writeback. Larger K consumes more winner pages per query. SMEM operands share SMEM bandwidth with attention, while autonomous refills and result stores share its cache and memory bandwidth. [Baseline dot array](../rtl_specs/tensor_core/blackwell_tc_dot_array.md) · [SMEM fabric](../rtl_specs/smem/blackwell_smem_fabric.md)

## 2. Instruction scheduling

**CTA SMEM delivery.** On completion of `idx.score_select` or `idx.select`, SIMT reads the 32-bit IDs and valid count with ordinary shared loads (`ld.shared.u32`), maps logical IDs to KV addresses, and issues loads or eligible TMA copies. The selector may reclaim winner pages after writing the result to SMEM. The caller keeps the destination live through its last read and can save a copy to GMEM for later kernels.

**Autonomous submission.** One designated thread issues `idx.score_select.async [desc]` to its SM. The instruction returns when the indexer accepts the descriptor. The issuing CTA can then execute attention. The descriptor identifies input addresses and layouts, per-query visible bounds, the first group, stride and group count, and the GMEM result and ready-flag locations. Software makes the descriptor and inputs visible before submission and keeps them valid through the final group. For 1,024 queries in four-row groups on 84 SMs, worker `w` submits groups `w, w+84, …` below 256. One active descriptor per SM suffices.

For each group the indexer loads Q, scales and weights into private storage. It streams only the needed Keys and their scales directly into two alternating CIM banks. A tile becomes readable after its data and scales arrive. Its bank becomes reusable after the final scoring read. The sequencer advances by the descriptor stride as resources become free, with no further issue from the submitting thread.

**Device-wide publication.** Each group owns a distinct GMEM result slot and a ready flag initialized to zero before launch. After finalizing all four rows, the indexer writes their IDs and valid counts. Once every payload write is visible at device scope, the indexer publishes the group's ready flag with device-scope release semantics. If the last ID write is delayed, the flag stays clear. A CTA on any SM may consume that group as soon as a device-scope acquire observes the published flag and orders its subsequent payload reads. Other groups may still be scoring.

The selector may reclaim the group's private winner pages **only after the release publication completes**. Consumers then read the GMEM slot, which software keeps live through their last read. This ordering extends the baseline TMA store guarantee from visibility to its issuer to visibility to an acquiring CTA on any SM. [Baseline GMEM write completion](../rtl_specs/tma/blackwell_tma_unit.md#gmem-types)

### 2.1 Prefill data flows

| Workload | Index operation and expected benefit | Cost to include |
| --- | --- | --- |
| [QSA](https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py) | FP8 block scores → `idx.select` offloads selection of up to 512 blocks per Query. | Score transfer, four original KV tokens per block and the 0–3 visible tail tokens. |
| [MSA](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/README.md) | FP8 block scores → `idx.select` per GQA group. Reserve forced blocks within the typical 16-block budget. | Software builds reverse CSR so multiple Queries can reuse each 128-token KV block. |
| [SALE](https://github.com/BirdChristopher/SALE/blob/4ff3703e0917b7f527ef4026cf4f8150e0a47c6a/int4_flash_attn/flash_attn_int4_skip.py) | The INT4 scoring kernel applies per-head thresholds. FP16 attention consumes its native tile mask directly. | Include INT4 scoring and the KV traffic for retained tiles. |
| [DSA](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) | FP8 per-token scores → `idx.select` offloads exact Top-2,048 for one Query. | Deeper winner storage reduces row concurrency at fixed capacity. Each ID triggers a token gather. |
| [CSA](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/216d76676e09d4e0aa3f73784e9ad53a6d0b2735/inference/model.py) | `idx.score_select.async` produces four Top-512 rows per group. Once that group is published, two 32-head attention tasks per row can consume it on different SMs while the indexer scores the next group. | GMEM ID handoff and contention between index refills and attention reads of compressed KV and the local window. |
| [CSA2 encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json) | Layer 2 uses `idx.score_select` for Top-512. Software saves the result to GMEM for direct reuse by layers 3–7. | Measure one selection, six attention passes and the cost of saving and reloading IDs. |

### 2.2 Evaluation

Compare the original SM, relocated FP4 arithmetic beside ordinary SRAM, and digital SRAM-CIM. Match Key capacity, selector, scheduling and instruction coverage between the two relocation designs. Sweep array width, winner storage and concurrent Queries. Check selected IDs or masks and attention outputs for each workload, then measure whole-operator time and energy, including replacement of any removed K64 MMA in other stages. Compare total SM area under matched implementation conditions.
