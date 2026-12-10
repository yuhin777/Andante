# E12. RTL kernel performance

Keep Verilator workload configurations and paired timing reports here. Select verified workloads from [E10](../e10-verification/README.md), use the [E5](../../level2-sm120/e05-operator/README.md) event definitions, and compare production [openbpu4_cluster_top](../../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) across `ENABLE_IDX=0` (native baseline) and `ENABLE_IDX=1` (serial IDX and lookahead-overlapped IDX).

Use [simt-fpu/](simt-fpu/) for matched scalar FP microbenchmarks, [openbpu4_cycles.py](openbpu4_cycles.py) for the analytical model under [analysis.md](../../../doc/andante-openbpu4/analysis.md), and [csa/](csa/) for the executable CSA replay harness and [model.md](../../../doc/andante-openbpu4/model.md#replay-calibrated-csa-model).

> [!NOTE]
> All cycle targets and ratios below are **analytical/structural**, with no measured values from local `results/` directories.

## Hardware configurations

| Profile | Cores (`NUM_CORES`) | Paired dot width (`DOT_P`) | Cluster L2 | SIMT FPU PEs per core | Arms | Role |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 2-core (U250) | `2` | `2` | `128 KiB` | `4` FMA, `1` DIV/SQRT, `4` CVT, `4` NCP | `ENABLE_IDX=0, 1` | Default multi-core sweep |
| 4-core (Sim) | `4` | `4` | `256 KiB` | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | `ENABLE_IDX=0, 1` | Full-width anchor & 4-core L2 contention |
| 1-core (control) | `1` | `4` | `256 KiB` | `8` FMA, `8` DIV/SQRT, `8` CVT, `8` NCP | `ENABLE_IDX=0, 1` | Slot-0 parity-wrap (`Q=3`) & edge checks |

## Paired operator replays

### Full 32 Ki paper comparison

Measure one sequence at a final context of `H = 32,768` original tokens on the two-core cluster (`P=2`, 128 KiB L2). Cached prefill processes the last 128 queries `[H−128, H)` in one continuous launch. Decode processes `q = H−1` in a separate cold launch. Report a speedup within each operator and phase. The four-core cluster is an optional scaling point, and the one-core runs check scheduling. [Work ownership](../../../doc/andante-openbpu4/proposal.md#work-ownership)

| Workload | Work per query | Cached prefill on two harts | Single-token decode on two harts |
| --- | --- | --- | --- |
| DeepSeek V4 Flash CSA | 64 index heads score `J = floor((q+1)/4)` live compressed entries. All 64 BF16 attention heads (`D=512`, four batches of 16) consume the Top-512 entries and the 128-token local window. | Query ordinal `i` runs on hart `i mod N` for `N` cores. Each hart executes 64 one-query jobs against the sequence's shared Keys. | One active hart executes one job. The other hart runs an empty CTA. There is no independent successor. |
| MiniMax M3 MSA | Four independent KV groups of the same sequence, each with 16 BF16 attention heads (`D=128`, two batches of eight). Each row and group selects 15 historical winners from `b = H/128−1 = 255` blocks of 128 tokens and appends the causally masked local block (`K_sel=16`). | Group `g` runs on hart `g mod N`. Each hart owns two groups and runs four consecutive 32-row jobs per group, eight jobs per hart. All four groups cover the same 128 positions. | Each hart runs two one-row jobs, one per owned group, both for the same final token. Its second group can scan while attention consumes the first group's list. |

Use one persistent CTA per active hart and wait for each job's own published IDs before consuming them. Lookahead may submit the next prepared prefill job or another independent group of the current decode token. A future autoregressive token depends on the current output. Report isolated single-group latency and independent-request throughput separately from the four-group request.

### Timing and evidence for the paper

Pair native (`B`), serialized IDX (`S`) and one-job-lookahead IDX (`X`) at the same geometry, query positions, input bytes, consumer binary, clock, initial cache state and AXI service. Use the production native producer, including exact selection. Report `B/S` for the change in scoring, reduction, selection and dispatch, `S/X` for the scheduling gain on identical IDX hardware, and `B/X` for the combined gain. Report the absolute cycles saved and the native producer, selection and common attention time on the last-finishing hart. CSA's native selector reads scores materialized in DDR, while the trimmed native MSA selector reads block maxima from SMEM. Attribute external score traffic to the producer that issued it. A hart with just one job has no successor to overlap. CSA decode therefore uses the native and normal IDX arms.

Use prepared-input `sparse` cycles as the primary metric, from the earliest accepted K64 beat to the last accepted output store (including CSA LSE), inclusive across active harts. Report `launch` alongside it, from core enable through cluster completion and memory drain. Complete-operator latency requires timing query and cache preparation as well. For each hart, record the cold fill to first attention start, successive attention-start intervals and drain from last attention start to last store. Include start skew when reconstructing the cluster interval. Record simultaneous native K16 and IDX K64 transfers, the next scan's exposed tail after attention, and L2/AXI traffic. Interior intervals already contain contention and overlap. Credit saved cycles once through the paired timing. [Observed boundaries](../../../doc/andante-openbpu4/model.md#observed-boundaries)

| Evidence | Coverage and next measurement |
| --- | --- |
| CSA anchors on `main` | Full-head single-query decode and two-wave prefill have RTL measurements at both 32 Ki and 128 Ki. Keep the 128 Ki results as the long-context anchor. The calibrated 128-query prefill is a forecast. The full 32 Ki paper prefill requires a continuous `--rows 128 --attn-batches 4` measurement. [CSA replay](csa/README.md) |
| Reduced MSA diagnostic | On two cores with `b=128, R=8` and four jobs total, run `B/S/X` with both shared KV and one private pool per hart. The existing eight-head `K_sel=4` prefill measurements consume the first three ascending historical IDs among the 15 winners plus the forced block. Use the same jobs in each layout with `--k-sel 16` to measure the cost of consuming all winners. Both layouts are controls for the full four-group request. [MSA replay in PR #50](https://github.com/yuhin777/Andante/pull/50) |
| Full MSA at 32 Ki, then 128 Ki | Planned. The PR fixture limits `b` to 128, full outputs to 160 group-rows and private KV pools to one per active hart. At `R=32,b=128`, four bytes per row/block rank fill the native 16 KiB SMEM rank region. Expand the DDR input/output layout for four logical groups and 512 group-rows, implement exact long-history native selection (e.g., tiled Top-15 with the same smaller-ID tie break), and run both eight-head batches through a common validated consumer. After the full 32 Ki comparison, repeat at `H=131,072` (`b=1,023`) as the MSA long-context extension. [MSA geometry](../../../doc/andante-openbpu4/analysis.md#minimax-m3-msa) |

### Trimmed replays and controls

The available CSA controls are in the main checkout. The MSA controls listed below use the replay implementation in [PR #50](https://github.com/yuhin777/Andante/pull/50).

In the table, `Q` counts jobs. Each CSA job computes one query. An MSA job computes `R` rows for one KV group. The trimmed prefill cases use two jobs per core and operate above each selector's capacity. The decode, index-only and single-core holdouts exercise the other shapes shown.

| Workload | Hardware profiles | Parameters | Arms | Why this scale | Status |
| --- | --- | --- | --- | --- | --- |
| **DeepSeek CSA (4× co-scaled)** (`mode=1`) | `2-core`, `4-core`, `1-core` | `H = 32 Ki` (`J = 8,191..8,192` on `2-core Q=4`; `8,190..8,192` on `4-core Q=8`), `1` BF16 attention batch (`16` heads, `D = 512`, `L = 640`), `2 queries/core` prefill, `Q = 1` decode, `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` (`native`, `overlapped IDX` decode) | Exact `1.600` `IDX/Attn` beat ratio (`30` radix merges, `1,024 B`/token gathers, `81,920 B`/head KV) at `4×` fewer cycles/row (`64×–128×` vs `128q 128 Ki`) | Available (`csa/replay.py --attn-batches 1`, `csa/matrix.py --suite trimmed`) |
| **DeepSeek CSA (index-only)** (`mode=1`, `--index-only`) | `2-core`, `4-core` | `H in {4 Ki, 16 Ki, 32 Ki}` (`J in {1024, 4096, 8192}`), `Q = 1` and `2 queries/core` | `native`, `overlapped IDX` | Isolates scoring offload, `2/14/30` radix merge rounds, and DDR score-spill removal without attention runtime | Available on `main` (`csa/replay.py --index-only`) |
| **DeepSeek CSA (full 64-head)** (`mode=1`) | `1-core`, `2-core`, `4-core` | `H in {32 Ki, 128 Ki}`, `4` batches (`64` heads, `D = 512`, `L = 640`), `Q = 1` and `2 queries/core` + `1-core Q = 2, 3` | `native`, `serial IDX`, `overlapped IDX` | Periodic unscaled anchor checking that `4×` co-scaled CSA preserves `native / serial IDX`, `serial IDX / overlapped IDX`, `native / overlapped IDX` and `128`-query forecasts | Available on `main` (`csa/matrix.py --suite calibration`) |
| **MiniMax MSA (32× co-scaled)** (`mode=0`) | `2-core`, `4-core`, `1-core` | `R = 8`, `b = 128` (`H = 16,512`, `J = 16,384`, `16` exported IDs oracle-checked), `H_attn = 8`, `D = 128`, `K_sel = 4`, `2 jobs/core` (shared-KV & distinct-KV) + `2-core R = 1` decode (`Q = 1` shared-KV, `Q = 2` distinct-KV) + `1-core Q = 3` holdout | `native`, `serial IDX`, `overlapped IDX` (`native`, `overlapped IDX` decode) | Matches `128 Ki` MSA dot ratio (`0.500` vs `0.4995`), `113` candidates after the 15-entry fill, full native `M=8` row utilization at `R=8`, `32×` less work/job | Available (`msa/replay.py`, `msa/matrix.py --suite trimmed`, `trimmed-4c`) |
| **MiniMax MSA (index-only)** (`mode=0`, `index-only`) | `2-core` | `R in {1, 8, 16}` at `b = 64` and `b in {32, 64, 128}` at `R = 8` (`Q = 4`) | `native`, `overlapped IDX` | Isolates multi-row Key-stream amortization, one live row per native `M=8` tile at `R = 1`, and history-length scaling (`32/64/128` blocks) | Available (`msa/replay.py --index-only`) |
| **Controls** (Idle-IDX, edge/ties) | `2-core`, `4-core`, `1-core` | Native kernel with `--enable-idx` (`0`-cycle delta); CSA `H = 2,331 Q = 3`, `H = 2,052 --ties`; MSA equal-score ties | `native` (`IDX=0/1`), `native` vs. `overlapped IDX` | Verifies zero idle regression and tie-breaking / short-tail correctness | Available (`csa/` and `msa/`) |

For standalone Group II, dual-fire/SMEM arbitration, and AXI backpressure sweeps, see [E11 subsystem timing](../e11-subsystem-timing/README.md).

## Measurement and reporting

- **Timing & attribution:** Record `launch` and `sparse` intervals per [model.md](../../../doc/andante-openbpu4/model.md#observed-boundaries) (complete-operator timing starts at query/cache preparation and is reported as pending for prepared-input fixtures); report `native / serial IDX`, `serial IDX / overlapped IDX`, and `native / overlapped IDX` speedups plus each design's clock when converting cycles to time.

- **Correctness gate & consumer control:** Require bitwise score/rank, exact ascending IDs, every DXA KV gather `(addr, row, len)`, BF16 output for both workloads and FP32 LSE for CSA, `first_err_o == 0`, and drained AXI/L2 before timing; replay frozen/recorded IDs only as an isolated consumer control, never as a complete speedup claim.

- **Counters:** Capture `core_perf_t`, `idx_totals_t` / `idx_snapshot_t` (`simul_k16_idx_k64_cnt`, `stall_*_cnt`), and `l2_idx_perf_o` (per-source hits/misses/joins, AXI bytes) per [openbpu4_idx_top.md](../../../doc/andante-openbpu4/rtl_specs/openbpu4_idx_top.md#storage-and-counters).

- **Separation & archival:** Keep trimmed `2`-wave cycles, calibrated `128`-query forecasts, full-attention anchors, and analytical predictions separate; archive under local `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/` using [run-record.md](../../run-record.md).
