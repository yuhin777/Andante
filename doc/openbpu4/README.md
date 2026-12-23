# OpenBPU4 architecture

[Finite batches with prepared inputs](batch.md) defines the Native, Andante Serial and Andante Async schedules.

[Build guide](../../openbpu4/README.md) · [Workload contract](workload-contract.md) · [Folded Indexer](folded/README.md) · [Shared instruction set](supported_instructions.md) · [Historical releases](releases.md)

**Use the common two-core attention profile.** Both [XRT](../../openbpu4/rtl/core/openbpu4_xrt.v) builds enable `ATTENTION_ONLY`, `ENABLE_K32`, `ENABLE_DIRECT` and `ENABLE_VEC` by default. Select Baseline with `ENABLE_FOLD=0` and Andante with `ENABLE_FOLD=1`. They share the [source list](../../openbpu4/rtl/files.f)
and [Main kernel](../../openbpu4/kernels/README.md).
See [verification](../../openbpu4/test/README.md) for directed checks
and native fragment alignment.

[Pipeline and ownership](pipeline.md) · [Instruction encoding and arithmetic](isa.md) · [Core datapath and timing](execution.md) · [Paged CSA kernel](csa.md)

## Design boundary

The [Allegro subsystem](allegro/proposals/microarch_brief.md) describes the single-CTA predecessor and its reusable arithmetic. The [Vortex integration](vortex_blackwell/proposal.md) is an internal integration check. Use the paired profile above for OpenBPU4, including its core count, instruction encodings and memory service. The [release archive](releases.md) identifies the retired shared-dot Indexer and earlier Folded versions.

The shared core decouples matrix multiply-accumulate (MMA), bulk transfers and SIMT execution. Direct operand fetch converts and transposes data. A programmable TMEM vector unit handles scaling and correction. A warp can submit the next ready panel while the previous panel writes its result. Software selects the operation, addresses, dependencies, softmax and output format.

Both builds use the same compute core and Main Attention binary. The optional [Folded Indexer](folded/proposal.md) changes who produces the logical IDs and how a request publishes them. It gets no private attention engine, extra operand copy or preferential memory service.

Both images use the same [L2 pipeline](rtl_specs/cache/openbpu4_l2_cache.md#admission-and-synchronous-lookup). The arbiter admits one client and reads all four tags for its set. An uncontended hit resolves on the next edge and supplies data two edges after admission. A blocked lookup holds its slot and can delay unrelated clients.

Andante uses **Digital SRAM-CIM** in the broad sense of bank-local digital near-memory computing. The [FP4 scorer](folded/proposal.md#digital-sram-cim-fp4-scorer) shares the two native K64 lanes and reuses each SRAM query read across two adjacent keys. A separate FP32 reducer produces ranks. The [Top-K selector](folded/proposal.md#digital-sram-cim-top-k-selector) keeps candidates in SRAM and filters eight records per radix step. Both use synchronous full-word reads and digital logic at the bank outputs. The bitcells and bitlines perform ordinary storage operations.

```mermaid
flowchart LR
  subgraph Core["One of two cores"]
    W0["Owner warp"] --> G["TMA and LSU"]
    G --> S["64 KiB SMEM"]
    W1["MMA warp"] --> R["Four MMA records"]
    R --> F["B fetch and conversion"]
    S --> F
    F --> X["Two 512 B stripe buffers"]
    X --> B["Two B slots"]
    S --> A["A buffers"]
    B --> M["Two dot positions, one format per beat"]
    A --> M
    M --> D["Tagged results and D FIFO"]
    D --> T["64 KiB TMEM"]
    T -->|C| M
    T -->|Packed A| A
    S -->|Footers and coefficients| V["Eight FP32 lanes"]
    W0 -->|Vector command| V
    T <--> P["TMEM window port"]
    P <--> V
    P <--> W0
    R --> C["Eight commit entries"]
    C --> H["Sixteen phase barriers"]
    G --> H
    W0 <--> H
    W1 <--> H
    subgraph Indexer["Optional Folded Indexer"]
      Q["Digital SRAM-CIM FP4 Scorer · 4 D32 banks"] --> E["Ordered FP32 reduction"]
      E -->|Rank and ID| K["Digital SRAM-CIM Top-K Selector · 8 banks"]
      K -->|Ordered IDs| O["ID writer"]
    end
    M <-->|Shared K64 lanes| Q
  end
  subgraph L2["Shared 128 KiB L2"]
    L["Arbitrate and save one owner"] --> Z["512 × 196-bit synchronous Tag SRAM"]
    Z --> Y["Resolve, forward and access data"]
    L -->|Admitted write| U["Write FIFO and 16 write IDs"]
  end
  G --> L
  Y --> G
  Q -->|Input reads| L
  Y -->|Q, keys and metadata| Q
  O -->|ID stores| L
  U -->|Successful B by BID| O
  U <--> DDR["DDR via AXI4"]
  Y <--> DDR
```

| Per core unless stated | Shared profile |
| --- | --- |
| SIMT and memory | Eight RV64 lanes, four physical warp contexts in the paired profile, one CTA, tagged fetch and in-order issue, 64 KiB each of SMEM and TMEM, shared 128 KiB cluster L2 |
| Asynchronous execution | Four MMA records, eight commits, eight TMA FIFO entries, four active transfers, sixteen barriers. Use 1D TMA, phase waits and memory fences |
| Tensor Core | `DOT_P=2`. BF16/FP16 K16 and MXFP4 K64 plus two [Allegro low-precision dots](allegro/rtl_specs/dot/blackwell_f4f6f8_dot.md) for unscaled E4M3 K32. Share issue, operand slots and D assembly |
| Folded Indexer | Four Scoring SRAM-CIM Banks share the FP4 lanes. Eight Top-K SRAM-CIM Banks hold 640 × 51-bit records each. One 320 × 16-bit mask SRAM serves both rows |
| Operand supply | Two 32 × 16 B stripe buffers, one row selection path, eight BF16 conversion lanes, one 128 B copy to a B slot per clock |
| Vector execution | Eight FP32 lanes with one operation per lane per clock at peak, two retained scale vectors, one live vector command. Reuse the window port and SIMT divider |
| Kernel | Two active consumer warps. Share one raw tile between two groups of eight heads. A third warp may submit the next independent request in the mixed launch |

Peak products per core per active clock are 32 for K16, 64 for K32 or 128 for K64. Only one native format issues on an edge. With `ENABLE_FOLD=1` the [indexer](folded/proposal.md) shares both K64 lanes at `DOT_P=2`. Native K16 and K32 remain available during scoring. Widening K to 32 at one byte per element preserves the 256-bit operand width. Dedicated K32 leaves add area but keep the K16 and K64 pipelines intact. Additional warps still compete for one SIMT issue path.

## Implementation and acceptance

Use the [test guide](../../openbpu4/test/README.md) to choose checks for the affected path. Functional tests alone do not establish frequency, power or physical feasibility.

1. **Arithmetic and decode.** Start with contiguous K32. Test each N, both A locations, clear and accumulate. Compare fragment bits to the [integer dot reference](../../openbpu4/test/dot/reference.py) and independently to native fragments. Exercise all FP8 byte pairs, C classes, ties and cancellation. Check every function field, masked and nonuniform commands, disabled capabilities, the last legal address and wraparound.
2. **Data supply.** Compare each direct layout to an explicitly packed tile. Exhaust all E4M3 and scale byte combinations. Randomize grants, queue wrap, stale responses and mixed-format returns. Assert conservation of accepted beats, D credits and acknowledgements. Verify the first safe reuse edge for each resource.
3. **Vector unit.** Compare each operation, intermediate rounding and accrued flags to an independent scalar implementation. Cover partial bank grants, 64 consecutive clocks of write denial, disjoint writes on the same edge, aliased ranges, stale validity, both scale slots and a divide completing while its warp is parked. Test reset, faults, progress under fair service and final drain.
4. **Paired kernel.** Match scores and sorted IDs before checking physical addresses, per-tile logits, masses, both K32 feedback values, rotary updates, BF16 output and FP32 LSE. Check against an independent dense reference as well. Preserve the [ranking and sink witnesses](../workloads.md#numerical-checks). Qualify each additional workload separately.
5. **Comparison.** Use [Fast Iteration](folded/experiments.md#fast-iteration) to check affected paths. Distinguish the [finite pair](folded/experiments.md#paired-replay) from [continuous requests](folded/experiments.md#extended-evaluation). Match precision, inputs, external service in absolute time and end-to-end boundaries. Use the validated Baseline kernel for each workload. Charge preprocessing, spills, copies, joins, reloads and interference. Separate model estimates, RTL counters and physical estimates. Include new registers, arithmetic, wiring and gating in matched ASAP7 logic and Modified NeuroSim memory estimates. Report clock qualification and power coverage before claiming time, throughput per area or throughput per watt.

Count useful accepted dot positions by format, queue pressure, blocked A/B/C, conversion and bank stalls, D acknowledgements, warp issues, waits and bytes at each memory boundary. Report PV utilization over the complete phase including first preparation and last correction. Attribute overlapped intervals once in elapsed time. Compare identical work even when the two arms overlap different requests.
