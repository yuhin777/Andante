# OpenBPU4 V2 architecture specification

**V2 is an opt-in build of the shared two-core design.** The
[XRT top](../../../rtl/openbpu4/baseline/openbpu4_xrt.v) defaults to the
[baseline instruction set](../supported_instructions.md). Enable
`ENABLE_K32`, `ENABLE_DIRECT` and `ENABLE_VEC` together for both V2 builds.
Use `ATTENTION_ONLY=1` for the paired [attention profile](workload-contract.md).
Keep `ENABLE_IDX=0`. Native uses `ENABLE_FOLD=0` and Andante uses
`ENABLE_FOLD=1`. Both use the same [source list](../../../rtl/openbpu4/baseline/files.f)
and [Main kernel](../../../experiments/level3-rtl/e12-kernel-performance/v2/README.md).
See [verification](../../../test/openbpu4_v2/README.md) for directed checks
and native fragment alignment.

[Pipeline and ownership](pipeline.md) · [Instruction encoding and arithmetic](isa.md) · [Core datapath and timing](execution.md) · [Paged CSA kernel](csa.md)

## Design boundary

V1 already decouples matrix multiply-accumulate (MMA), bulk transfers and SIMT execution. Its software still has to construct BF16 panels, transpose values and move intermediate scale products through the warp registers. V2 moves that work to operand fetch and a programmable TMEM vector unit. A warp can submit the next ready panel while the previous panel writes its result. Software still selects the operation, addresses, dependencies, softmax and output format.

Both builds use the same compute core and Main Attention binary. The optional [Folded Indexer](../../andante-openbpu4/proposal.md) changes who produces the logical IDs and how a request publishes them. It gets no private attention engine, extra operand copy or preferential memory service. The name V2 here refers to the **base processor**, independent of the revision of the Indexer interface.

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
  end
  G <--> L["Shared 128 KiB L2"]
  I["Optional Folded Indexer per core"] <--> L
```

| Per core unless stated | V2 requirement |
| --- | --- |
| SIMT and memory | Eight RV64 lanes, four physical warp contexts in the paired profile, one CTA, tagged fetch and in-order issue, 64 KiB each of SMEM and TMEM, shared 128 KiB cluster L2 |
| Asynchronous execution | Four MMA records, eight commits, eight TMA FIFO entries, four active transfers, sixteen barriers. Keep the existing 1D TMA, phase waits and memory fences |
| Tensor Core | `DOT_P=2`. Keep BF16/FP16 K16 and MXFP4 K64. Add two [Allegro low-precision dots](../../allegro/rtl_specs/dot/blackwell_f4f6f8_dot.md) for unscaled E4M3 K32. Share issue, operand slots and D assembly |
| Operand supply | Two 32 × 16 B stripe buffers, one row selection path, eight BF16 conversion lanes, one 128 B copy to a B slot per clock |
| Vector execution | Eight FP32 lanes with one operation per lane per clock at peak, two retained scale vectors, one live vector command. Reuse the window port and SIMT divider |
| Kernel | Two active consumer warps. Share one raw tile between two groups of eight heads. A third warp may submit the next independent request in the mixed launch |

Peak products per core per active clock are 32 for K16, 64 for K32 or 128 for K64. Only one format issues on an edge. Widening K to 32 at one byte per element preserves the 256-bit operand width. Dedicated K32 leaves add area but keep the K16 and K64 pipelines intact. The first design keeps existing queue depths, cache clients and global ports. Additional warps still compete for one SIMT issue path.

## Implementation and acceptance

Each stage below is a requirement for a future implementation. Performance, power and timing remain unqualified.

1. **Arithmetic and decode.** Start with contiguous K32. Test each N, both A locations, clear and accumulate. Compare fragment bits to the [integer dot reference](../../../test/dot/reference.py) and independently to native fragments. Exercise all FP8 byte pairs, C classes, ties and cancellation. Check every function field, masked and nonuniform commands, disabled capabilities, the last legal address and wraparound.
2. **Data supply.** Compare each direct layout to an explicitly packed tile. Exhaust all E4M3 and scale byte combinations. Randomize grants, queue wrap, stale responses and mixed-format returns. Assert conservation of accepted beats, D credits and acknowledgements. Verify the first safe reuse edge for each resource.
3. **Vector unit.** Compare each operation, intermediate rounding and accrued flags to an independent scalar implementation. Cover partial bank grants, 64 consecutive clocks of write denial, disjoint writes on the same edge, aliased ranges, stale validity, both scale slots and a divide completing while its warp is parked. Test reset, faults, progress under fair service and final drain.
4. **Paired kernel.** Match scores and sorted IDs before checking physical addresses, per-tile logits, masses, both K32 feedback values, rotary updates, BF16 output and FP32 LSE. Check against an independent dense reference as well. Preserve the [ranking and sink witnesses](../../workloads.md#numerical-checks). Qualify each additional workload separately.
5. **Comparison.** Use [Fast Iteration](../../andante-openbpu4/experiments.md#fast-iteration) to check affected paths. Reserve the [four finite replays](../../andante-openbpu4/experiments.md#paired-replay) for [full evaluation](../../andante-openbpu4/experiments.md#full-architecture-evaluation). Match precision, inputs, external service in absolute time and end-to-end boundaries. Retain the fastest correct Native schedule. Charge preprocessing, spills, copies, joins, reloads and interference. Separate model estimates, RTL counters and physical estimates. Include new registers, arithmetic, wiring and gating in matched ASAP7 logic and Modified NeuroSim memory estimates. Report clock qualification and power coverage before claiming time, throughput per area or throughput per watt.

Count useful accepted dot positions by format, queue pressure, blocked A/B/C, conversion and bank stalls, D acknowledgements, warp issues, waits and bytes at each memory boundary. Report PV utilization over the complete phase including first preparation and last correction. Attribute overlapped intervals once in elapsed time. Compare identical work even when the two arms overlap different requests.
