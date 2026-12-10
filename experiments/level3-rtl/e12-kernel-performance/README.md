# E12. RTL kernel performance

## Paired operator replays

Measure one sequence at a final context of 32,768 original tokens on the two-core OpenBPU4 RTL cluster (`DOT_P=2`, 128 KiB L2). Start each launch with prepared query/KV tensors in DDR, cold caches and the same AXI service and initial bus phase. Use the same core clock and RTL revision for both operators. Measure native, serial IDX and one-job-lookahead IDX for each operator in each phase (12 configurations). [Cluster](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) · [Work ownership](../../../doc/andante-openbpu4/proposal.md#work-ownership)

| Phase | Request for both operators | DeepSeek V4 Flash CSA | MiniMax M3 MSA |
| --- | --- | --- | --- |
| Cached prefill | 32,640 cached tokens + 128 consecutive queries at positions 32,640 through 32,767, in one launch | One query/job, 64 jobs per core | Four KV groups of this sequence. Each core owns two groups and runs four 32-row jobs per group, eight jobs per core. |
| Single-token decode | 32,767 cached tokens + one query at position 32,767, in a separate launch | One job on one core. The other core completes an empty CTA. | The same four KV groups. Each core runs two one-row jobs for the same token. |

CSA scores `floor((q+1)/4)` compressed entries with 64 index heads at query position `q`. All 64 BF16 attention heads (`D=512`) consume the Top-512 entries and the 128-token local window. Each MSA group ranks 255 historical blocks of 128 tokens, selects 15 and appends the current block. All 16 BF16 heads per group (`D=128`) consume the 16 blocks with causal masking in the current block. The final query sees all 128 tokens in that block.

## Measurement and reporting

Run **B** with the native producer and IDX disabled. Run **S** with IDX enabled and submissions serialized with attention. Run **X** on the same IDX hardware, submitting the next independent job before starting the current job's attention. Each active core keeps one CTA for its assigned jobs. Lookahead uses ready work from the same request. Within each operator and phase, use identical prepared inputs, KV layout and attention consumer across B/S/X. In CSA decode, measure S and X separately. Both submit exactly once, so their cycle difference measures control overhead. In MSA decode, X can scan the second KV group while the first group's attention runs.

For each cell, report **B/X** and absolute cycles saved (`B − X`), with **B/S** for producer replacement and **S/X** for scheduling. Use the first accepted K64 beat and the last accepted output store across active cores as the inclusive boundaries of `sparse`. CSA output includes LSE. Measure `launch` from core enable through cluster completion and memory drain. Query and cache preparation precede both intervals. Validate scores, selected IDs, KV gathers and BF16 outputs for all arms, plus FP32 LSE for CSA. Check that the cluster completes without faults and that AXI and L2 drain. Attribute the change using simultaneous K16/IDX K64 fires, scan time still exposed after attention and L2/AXI traffic. [Timing boundaries](../../../doc/andante-openbpu4/model.md#observed-boundaries) · [Counters](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters)

## What remains to run

- **CSA.** Full-head end-token B/X and short prefill runs exist at 32 Ki and 128 Ki. The replay accepts 128 queries and four 16-head attention batches. Its current native loop opens a CTA per query. Match the native CTA lifetime before timing the continuous prefill, and measure the serial decode control. [Replay](csa/README.md) · [Native dispatch](csa/main.S)
- **MSA.** The verified replay handles up to 128 historical blocks, eight attention heads per job and one private KV pool per hart. At 32 rows and 128 blocks its native ranks already fill 16 KiB of SMEM. Full 32 Ki requires four logical pools across two cores, output space for 512 group-rows, exact native Top-15 over 255 blocks, and two eight-head attention batches per group. [MSA replay and current limits](https://github.com/yuhin777/Andante/blob/3b3fb2fc8ea8551259860514e9eafb487ab44634/experiments/level3-rtl/e12-kernel-performance/msa/README.md)
- **128 Ki extension.** After the full 32 Ki comparison, repeat the same matrix at 131,072 tokens (1,023 historical MSA blocks). Retain the existing CSA measurements with their recorded query counts. A paired 128 Ki result requires measurements of both operators for the same phase and request length.

Archive raw runs and claim-to-trace mappings in the main checkout under `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/`. Use short replays, index-only tests and forecasts for diagnostics. [E11 mechanism experiments](../e11-subsystem-timing/README.md) · [Run record](../../run-record.md)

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
