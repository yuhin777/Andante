# E12. RTL kernel performance

## Paired operator replays

Measure CSA and MSA at final context lengths of `H = 32,768` and `131,072` tokens per request. Complete the 32 Ki reference first, then repeat the same requests at 128 Ki. The longer history roughly quadruples the search space while the attention heads and the number of selected KV entries stay fixed. Measure native (**B**), serial IDX (**S**) and one-job-lookahead IDX (**X**) in every cell, for 18 configurations at each context and 36 across both. Use the same two-core cluster (`DOT_P=2`, 128 KiB L2), clock, RTL revision and AXI service. Start each launch with prepared tensors in DDR, cold caches and the same initial bus phase. [Cluster](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv)

| Workload | Ready queries in one launch | DeepSeek V4 Flash CSA | MiniMax M3 MSA |
| --- | --- | --- | --- |
| Cached prefill, one request | Six known tokens at positions `[H−6, H)` after a cached prefix of `H−6` tokens | One job per query, three jobs per hart | One six-row job per KV group, two jobs per hart |
| Decode latency, one request | One token at `H−1` | One job on one hart. The other hart completes an empty CTA. | One single-row job per KV group, two jobs per hart |
| Decode throughput, four independent requests | Each request has one ready token at `H−1`, its own physical KV history and separate query and output regions | One job per request with its own KV address map, two jobs per hart | Four single-row jobs per request with separate KV pools for all 16 request/group pairs, eight jobs per hart |

At position `q`, CSA scores `floor((q+1)/4)` compressed entries with 64 index heads. All 64 BF16 attention heads (`D=512`) consume the Top-512 entries and the 128-token local window. Each MSA request has four KV groups. Each group scores 255 historical blocks at 32 Ki or 1,023 at 128 Ki, selects the Top-15, and appends the current block (`K_sel=16`, 128 tokens per block). All 16 BF16 heads per group (`D=128`) attend to the selected blocks. The current block exposes positions 0 through the query's actual offset, which ranges from 122 to 127 in prefill and equals 127 in decode.

## Measurement and reporting

Keep one persistent CTA per active hart. Give B/S/X the same ready jobs, prepared inputs, physical layouts, attention consumers and per-hart order. In batched decode, visit requests in increasing order. Assign CSA request `s` to hart `s mod 2` and MSA group `g` of each request to hart `g mod 2`, visiting groups in increasing order. In single-request prefill, six queries give each CSA hart an interior job with both a predecessor and a successor. The architecture's 128-query prefill schedule supplies the longer reference for this mapping. [Work ownership](../../../doc/andante-openbpu4/proposal.md#work-ownership)

B runs the native producer with IDX disabled. S submits the next IDX job after the current attention completes. X submits it before the current attention starts. Single-request CSA decode has one submission in both IDX arms, so S/X measures scheduling overhead. In MSA, the second group's scan can overlap the first group's attention. Batched decode also supplies independent requests that are ready at launch in every arm.

Report absolute `launch` and `sparse` cycles for B/S/X and the B/S, S/X and B/X ratios for each interval. Measure `launch` from core enable through cluster completion and memory drain. Measure `sparse` from the first accepted native or IDX K64 beat to the last accepted output or CSA LSE store across active harts, inclusive. Report single-request prefill and decode latency in launch cycles. For four-request decode, report batch completion time and `4 / launch cycles` in tokens per cycle, comparing arms at the same batch size. [Timing boundaries](../../../doc/andante-openbpu4/model.md#observed-boundaries)

Measure the share of native sparse time spent producing the selected IDs on the last-finishing hart. Count overlapping producer and worker cycles once. Attribute cycles saved to producer replacement (B−S) and scheduling (S−X) using scan time exposed after attention, simultaneous K16/IDX K64 fires and L2/AXI traffic. Record MSA Key bytes per query and live rows per native eight-row tile, six for cached prefill and one for decode. [Counters](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters)

Validate every request and arm against the oracle for scores or block ranks, selected IDs, KV gather addresses and BF16 outputs for every row and head, plus FP32 LSE for CSA. Check fault-free completion and AXI/L2 drain. Archive the run conditions and claim-to-trace mappings under the main checkout's `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/`. [Run record](../../run-record.md)

## Replay readiness

- **CSA.** Extend native dispatch to keep one CTA across its assigned queries. Give the fixture and oracle separate compressed and local KV maps for each of the four requests. Existing full-head single-token and four-query runs at both histories provide single-sequence reference points. [Replay](csa/README.md) · [Native dispatch](csa/main.S)
- **MSA.** Extend addressing from one pool per hart to four physical group pools per request, 16 for batched decode. Size the DDR map and outputs for those pools and all 16 heads per group, run both eight-head attention batches, and pass the actual query offsets in every job. Raise the fixture's 128-block limit and implement exact native Top-15 over 255 and 1,023 blocks. The native padded eight-row rank tile uses `8 × 1,023 × 4 = 32,736` bytes even at one or six live rows. Use bounded rank storage within the 16 KiB SMEM region and verify tie order. [MSA replay and current limits](https://github.com/yuhin777/Andante/blob/3b3fb2fc8ea8551259860514e9eafb487ab44634/experiments/level3-rtl/e12-kernel-performance/msa/README.md)
- **Host time.** Budget about one wall-clock hour for parallel replay at each context once the simulator builds are ready. Record actual elapsed time, concurrency and peak host memory, with build time reported separately. Retain each completed result and identify pending arms. Report a paired row when both operators pass B/S/X. Label 128-query CSA prefill projections separately from measured short-prefill latency. [CSA forecast](../../../doc/andante-openbpu4/model.md#replay-calibrated-csa-model) · [E11 mechanism experiments](../e11-subsystem-timing/README.md)

<details>
<summary>Archived replay configurations and controls</summary>

Keep Verilator workload configurations and paired timing reports here. Select verified workloads from [E10](../e10-verification/README.md), use the [E5](../../level2-sm120/e05-operator/README.md) event definitions, and compare production [openbpu4_cluster_top](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) across `ENABLE_IDX=0` (native baseline) and `ENABLE_IDX=1` (serial IDX and lookahead-overlapped IDX).

Use [simt-fpu/](simt-fpu/) for matched scalar FP microbenchmarks, [openbpu4_cycles.py](openbpu4_cycles.py) for the analytical model under [analysis.md](../../../doc/andante-openbpu4/analysis.md), and [csa/](csa/) for the executable CSA replay harness and [model.md](../../../doc/andante-openbpu4/model.md#replay-calibrated-csa-model).

> [!NOTE]
> All cycle targets and ratios below are **analytical/structural**, with no measured values from local `results/` directories.


The suites below document earlier hardware profiles, reduced workloads and validation controls. The eight-head MSA prefill at `b=128, R=8` also supports a four- versus sixteen-block consumer sensitivity test. [MSA replay](https://github.com/yuhin777/Andante/pull/50)

| Workload | Hardware profiles | Parameters | Arms | Why this scale | Status |
| --- | --- | --- | --- | --- | --- |
| **DeepSeek CSA (4× co-scaled)** (`mode=1`) | `2-core`, `4-core`, `1-core` | `H = 32 Ki` (`J = 8,191..8,192` on `2-core Q=4`; `8,190..8,192` on `4-core Q=8`), `1` BF16 attention batch (`16` heads, `D = 512`, `L = 640`), `2 queries/core` prefill, `Q = 1` decode, `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` (`native`, `overlapped IDX` decode) | Exact `1.600` `IDX/Attn` beat ratio (`30` radix merges, `1,024 B`/token gathers, `81,920 B`/head KV) at `4×` fewer cycles/row (`64×–128×` vs `128q 128 Ki`) | Available (`csa/replay.py --attn-batches 1`, `csa/matrix.py --suite trimmed`) |
| **DeepSeek CSA (index-only)** (`mode=1`, `--index-only`) | `2-core`, `4-core` | `H in {4 Ki, 16 Ki, 32 Ki}` (`J in {1024, 4096, 8192}`), `Q = 1` and `2 queries/core` | `native`, `overlapped IDX` | Isolates scoring offload, `2/14/30` radix merge rounds, and DDR score-spill removal without attention runtime | Available on `main` (`csa/replay.py --index-only`) |
| **DeepSeek CSA (full 64-head)** (`mode=1`) | `1-core`, `2-core`, `4-core` | `H in {32 Ki, 128 Ki}`, `4` batches (`64` heads, `D = 512`, `L = 640`), `Q = 1` and `2 queries/core` + `1-core Q = 2, 3` | `native`, `serial IDX`, `overlapped IDX` | Periodic unscaled anchor checking that `4×` co-scaled CSA preserves `native / serial IDX`, `serial IDX / overlapped IDX`, `native / overlapped IDX` and `128`-query forecasts | Available on `main` (`csa/matrix.py --suite calibration`) |
| **MiniMax MSA (32× co-scaled)** (`mode=0`) | `2-core`, `4-core`, `1-core` | `R = 8`, `b = 128` (`H = 16,512`, `J = 16,384`, `16` exported IDs oracle-checked), `H_attn = 8`, `D = 128`, `K_sel = 4`, `2 jobs/core` (shared-KV & distinct-KV) + `2-core R = 1` decode (`Q = 1` shared-KV, `Q = 2` distinct-KV) + `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` (`native`, `overlapped IDX` decode) | Matches `128 Ki` MSA dot ratio (`0.500` vs `0.4995`), `113` candidates after the 15-entry fill, full native `M=8` row utilization at `R=8`, `32×` less work/job | Available (`msa/replay.py`, `msa/matrix.py --suite trimmed`, `trimmed-4c`) |
| **MiniMax MSA (index-only)** (`mode=0`, `index-only`) | `2-core` | `R in {1, 8, 16}` at `b = 64` and `b in {32, 64, 128}` at `R = 8` (`Q = 4`) | `native`, `overlapped IDX` | Isolates multi-row Key-stream amortization, one live row per native `M=8` tile at `R = 1`, and history-length scaling (`32/64/128` blocks) | Available (`msa/replay.py --index-only`) |
| **Controls** (Idle-IDX, edge/ties) | `2-core`, `4-core`, `1-core` | Native kernel with `--enable-idx` (`0`-cycle delta); CSA `H = 2,331 Q = 3`, `H = 2,052 --ties`; MSA equal-score ties | `native` (`IDX=0/1`), `native` vs. `overlapped IDX` | Verifies zero idle regression and tie-breaking / short-tail correctness | Available (`csa/` and `msa/`) |

For standalone Group II, dual-fire/SMEM arbitration, and AXI backpressure sweeps, see [E11 subsystem timing](../e11-subsystem-timing/README.md).

- **Timing & attribution:** Record `launch` and `sparse` intervals per [model.md](../../../doc/andante-openbpu4/model.md#observed-boundaries) (complete-operator timing starts at query/cache preparation and is reported as pending for prepared-input fixtures); report `native / serial IDX`, `serial IDX / overlapped IDX`, and `native / overlapped IDX` speedups plus each design's clock when converting cycles to time.

- **Correctness gate & consumer control:** Require bitwise score/rank, exact ascending IDs, every DXA KV gather `(addr, row, len)`, BF16 output for both workloads and FP32 LSE for CSA, `first_err_o == 0`, and drained AXI/L2 before timing; replay frozen/recorded IDs only as an isolated consumer control, never as a complete speedup claim.

- **Counters:** Capture `core_perf_t`, `idx_totals_t` / `idx_snapshot_t` (`simul_k16_idx_k64_cnt`, `stall_*_cnt`), and `l2_idx_perf_o` (per-source hits/misses/joins, AXI bytes) per [openbpu4_idx_top.md](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters).

</details>
