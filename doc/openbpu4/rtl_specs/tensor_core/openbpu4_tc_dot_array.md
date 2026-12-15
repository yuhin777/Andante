# openbpu4_tc_dot_array

## Description

All IDX ports and arbitration rules here belong to the [revision 1 CSA build](../../../andante-openbpu4/revision-1.md). The baseline ties the IDX input low. The [SRAM-CIM scorer](../../../andante-openbpu4/proposal.md#scoring) has its own datapath.

One dot array per OpenBPU4 core instantiates `DOT_P` paired floating-point pipelines—each joining a 5-stage `K16` [blackwell_f16tf32_dot](../../../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) unit and a 5-stage `K64` [blackwell_fp4_dot](../../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) unit (`DOT_P = 4` on `OpenBPU4SimConfig`, `DOT_P = 2` on `OpenBPU4FPGAConfig`)—together with a `128 B` slice assembler and a clean `K64` input mux boundary. Both pipelines run at initiation interval `II = 1` with fixed 5-stage latency (`l -> l + 5`). On the final beat `(j = 3, u = u_max)` of an `8 × 4` slice (`e + 5`), the slice assembler combinationally bypasses the `DOT_P` arriving FP32 results with the `32 - DOT_P` buffered cells directly onto `d_slice` (`d_fifo_in_valid = 1`) into [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md)'s 2-entry D [blackwell_fifo](../../../allegro/rtl_specs/base/blackwell_fifo.md) so the 8-bank TMEM write port grants on `e + 6`.

<a id="dot-array-ports"></a>

| Signal / channel | Direction | Type / width | Peer | Sampling condition |
|---|---|---|---|---|
| `clk` | Input | 1 bit | Core top | Rising edge samples pipeline stages and assembler registers. |
| `rst_n` | Input | 1 bit | Core top | Synchronous active-low reset; clears pipeline stage valid bits and assembler state. |
| `cta_clear` | Input | 1 bit | [openbpu4_cmd_router](../top/openbpu4_cmd_router.md#drain-control) | Synchronous CTA teardown pulse after drain; clears CTA assembler state. |
| `wide_beat` | Input | [dot_wide_beat_t](#dot-types) (`274 + 288*DOT_P` bits) | [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) | Transfer on `wide_beat.fire` (`l`). Supplies `DOT_P` `K16` (`BF16`/`FP16`) lanes and tag. |
| `fp4_beat` | Input | [dot_fp4_beat_t](#dot-types) (`289 + 304*DOT_P` bits) | [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) | Transfer on `fp4_beat.fire` (`l`). Supplies `DOT_P` `K64` (`MXFP4`) lanes, scales, and tag. |
| `d_slice` | Output | [d_slice_req_t](openbpu4_tc_mma_engine.md#slice-schedule) (`1,036` bits) | [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) (D FIFO) | Combinational push (`d_fifo_in_valid = 1`) on `e + 5` once a slice's final beat `(j=3, u=u_max)` returns. |
| `idx_fp4_beat` | Input | [dot_fp4_beat_t](#dot-types) (`289 + 304*DOT_P` bits) | Optional Andante indexer | Optional `K64` port (tied `0` in baseline); claims `K64` concurrently with CTA `K16` execution. |
| `idx_fp4_rsp` | Output | `{tag:17, data[DOT_P]:DOT_P*32}` (`17 + 32*DOT_P` bits) | Optional Andante indexer | Delivers `DOT_P` FP32 `K64` outputs at `l + 5` for beats accepted from `idx_fp4_beat`. |
| `native_empty_o` | Output | 1 bit | [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) | No live wide stage, native FP4 stage or partial native slice. An IDX-only return cannot delay native retirement. |
| `empty_o` | Output | 1 bit | [CTA drain](../top/openbpu4_cmd_router.md#drain-control) | Level. Asserted when all `wide` and `fp4` pipeline stages and the `128 B` assembler are empty. |

```mermaid
flowchart LR
    WBEAT["wide_beat (DOT_P x K16)"] --> WDEC["wide_decode (dtype = ~fmt[0])"]
    WDEC --> WPIPE["DOT_P x blackwell_f16tf32_dot (S0..S4, II=1)"]
    FBEAT["fp4_beat (DOT_P x K64)"] --> KMUX["K64 Input Mux"]
    IDX["idx_fp4_beat (enabled build)"] --> KMUX
    KMUX --> FDEC["nibble_decode + factor_decode (2x scale replication)"]
    FDEC --> FPIPE["DOT_P x blackwell_fp4_dot (S0..S4, II=1)"]
    FPIPE -->|"is_idx == 1 at l+5"| IRSP["idx_fp4_rsp"]
    WPIPE & FPIPE -->|"CTA beat on l+5"| ASM["128 B slice assembler (j, u)"]
    ASM -->|"Combinational final-beat bypass on e+5"| DFIFO["d_slice (1,036b) to D blackwell_fifo"]
```

## Functionality

Parameters: `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`) and `FOLD_U = 8 / DOT_P` (`u_max = FOLD_U - 1`). All pipeline leaves follow [OpenBPU4 common protocol](../top/openbpu4_cluster_top.md#common-protocol) and [FP32 pack rules](../../../allegro/rtl_specs/dot/blackwell_dot_fp32_pack.md#numeric-contract).

<a id="dot-types"></a>

### Packed beat interfaces (`dot_wide_beat_t`, `dot_fp4_beat_t`, `dot_tag_t`)

#### `dot_tag_t` (`17` bits, high to low)

| Field | Bits | Position | Definition |
|---|---:|---:|---|
| `rec_id` | 2 | `[16:15]` | Originating MMA queue record ID `0..3`. |
| `rg` | 2 | `[14:13]` | Destination TMEM row group `0..3`. |
| `cb` | 7 | `[12:6]` | Destination 4-column block index `col[8:2]` (`0..127`). |
| `last_slice` | 1 | `[5]` | `1` on the final `8 × 4` slice (`s == S - 1`) of `rec_id`. |
| `j` | 2 | `[4:3]` | Column index `0..3` within the `8 × 4` slice. |
| `u` | 2 | `[2:1]` | Row-chunk index (`0..1` with `u[1]=0` for `DOT_P=4`; `0..3` for `DOT_P=2`). |
| `last_beat` | 1 | `[0]` | `1` when `(j == 2'd3) && (u == 2'(FOLD_U - 1))`; enables `e + 5` combinational bypass. |

#### `dot_wide_beat_t` (`274 + 288 * DOT_P` bits: `1,426` bits for `DOT_P = 4`, `850` bits for `DOT_P = 2`)

| Field | Bits | Semantics |
|---|---:|---|
| `tag` | 17 | `dot_tag_t` metadata carried through the 5-stage pipeline. |
| `fmt` | 1 | `0 = BF16`, `1 = FP16` (OpenBPU4 `mma_cmd_t.fmt[0]`). |
| `a` | `DOT_P × 256` | `DOT_P` A row vectors (`32 B` each, rows `DOT_P * u + 0 .. DOT_P * u + DOT_P - 1`, `16` packed 16-bit elements per row). |
| `b` | 256 | `1` broadcast B column vector (`32 B`, column `4s + j`), decoded once and broadcast to all `DOT_P` lanes. |
| `c` | `DOT_P × 32` | `DOT_P` old-C FP32 scalars (or `32'h0000_0000` when `accum == 0`). |

#### `dot_fp4_beat_t` (`289 + 304 * DOT_P` bits: `1,505` bits for `DOT_P = 4`, `897` bits for `DOT_P = 2`)

| Field | Bits | Semantics |
|---|---:|---|
| `tag` | 17 | `dot_tag_t` metadata carried through the 5-stage pipeline (paired with internal `is_idx = 0` for CTA or `1` for indexer). |
| `a` | `DOT_P × 256` | `DOT_P` A row vectors (`32 B` = `64` E2M1 nibbles each, rows `DOT_P * u + 0 .. DOT_P * u + DOT_P - 1`). |
| `b` | 256 | `1` broadcast B column vector (`32 B` = `64` E2M1 nibbles, column `4s + j`), decoded once and broadcast to all `DOT_P` lanes. |
| `sa` | `DOT_P × 16` | `DOT_P` A scale halfwords (`bits[7:0]` for `K0..31`, `bits[15:8]` for `K32..63`). |
| `sb` | 16 | `1` broadcast B scale halfword (`bits[7:0]` for `K0..31`, `bits[15:8]` for `K32..63`). |
| `c` | `DOT_P × 32` | `DOT_P` old-C FP32 scalars (or `32'h0000_0000` when `accum == 0`). |

<a id="allegro-adaptation"></a>

### Allegro primitive adaptations and `K64` indexer boundary

Each of the `DOT_P` lanes instantiates one `blackwell_f16tf32_dot` ([RTL](../../../../rtl/allegro/dot/blackwell_f16tf32_dot.sv)) and one `blackwell_fp4_dot` ([RTL](../../../../rtl/allegro/dot/blackwell_fp4_dot.sv)) using decoders from `blackwell_dot_pkg` ([RTL](../../../../rtl/allegro/dot/blackwell_dot_pkg.sv)).

1. **`blackwell_f16tf32_dot` (`wide_req_t`, `740` bits):**
   - `wide_req_t = {a[15:0]:352, b[15:0]:352, c:32, shift:4}` where each `wide_t` (`22` bits) is `{cls:2, sign:1, sig:11, e:8}`.
   - OpenBPU4 encodes `fmt = 0` for `BF16` and `fmt = 1` for `FP16` ([supported instructions](../../supported_instructions.md#2-m8-mma-descriptors-and-operand-layouts)), whereas `blackwell_dot_pkg::wide_decode` assigns `dtype = 4'd0` to `FP16` and `dtype = 4'd1` to `BF16`. Therefore the decoder passes **`dtype = {3'd0, ~wide_beat.fmt}`**, `raw = {16'd0, raw16}`, `negate = 1'b0`, and `shift = 4'd0`:
     - `a_wide[p][k] = wide_beat_valid ? wide_decode({16'd0, wide_beat.a[p][16*k +: 16]}, {3'd0, ~wide_beat.fmt}, 1'b0) : '0` (`p = 0..DOT_P-1`, `k = 0..15`).
     - `b_wide[k] = wide_beat_valid ? wide_decode({16'd0, wide_beat.b[16*k +: 16]}, {3'd0, ~wide_beat.fmt}, 1'b0) : '0` (`k = 0..15`, decoded once and broadcast across `DOT_P` lanes).
     - `wide_req[p].c = wide_beat.c[p]`, `wide_req[p].shift = 4'd0`.
2. **`blackwell_fp4_dot` (`fp4_req_t`, `784` bits):**
   - `fp4_req_t = {a[63:0]:320, b[63:0]:320, c:32, sa[3:0]:56, sb[3:0]:56}` where `nibble_t` is `5` bits (`{sign:1, q:4}`) and `factor_t` is `14` bits (`{nan:1, sig:4, e:9}`).
   - Each 64-term vector decodes via `nibble_decode(raw4, 1'b0)` (`k = 0..63`) when `fp4_mux_valid` is asserted (`'0` otherwise).
   - Each 32-bit TMEM `MXFP4` scale cell carries two 8-bit `UE8M0` scale exponents in its low 16 bits (`bits[7:0]` for `K = 0..31` and `bits[15:8]` for `K = 32..63`; bits `[31:16]` ignored). Revision 1 decoding uses `factor_decode(scale_byte, 1'b0)` (`ue4m3 = 1'b0`) with 2x group replication per `16`-term group (`h = 0..3`):
     - `sa[0] = factor_decode(fp4_mux.sa[p][7:0],  1'b0)` (`K0..15`), `sa[1] = factor_decode(fp4_mux.sa[p][7:0],  1'b0)` (`K16..31`)
     - `sa[2] = factor_decode(fp4_mux.sa[p][15:8], 1'b0)` (`K32..47`), `sa[3] = factor_decode(fp4_mux.sa[p][15:8], 1'b0)` (`K48..63`)
     - `sb[0] = factor_decode(fp4_mux.sb[7:0],  1'b0)`, `sb[1] = factor_decode(fp4_mux.sb[7:0],  1'b0)`
     - `sb[2] = factor_decode(fp4_mux.sb[15:8], 1'b0)`, `sb[3] = factor_decode(fp4_mux.sb[15:8], 1'b0)`
     - `fp4_req[p].c = fp4_mux.c[p]`.
   - Native and folded images use `mx_scale`. Keep the 255 invalid flag, set significand 8 and exponent `code − 130` including code zero. Enable `MX_GROUPED` in each native K64 leaf. Eligibility comes from nonzero product activity before cancellation. Include C even when zero, truncate the four 16-term contributions separately and pack toward zero. The shared leaf parameter defaults off for other Allegro callers.
3. **Aligned 5-stage metadata pipes:** Parallel 5-stage shift pipelines (`wide_tag_q[4:0]`, `fp4_tag_q[4:0]` + `fp4_is_idx_q[4:0]`) track `S0..S4` in lockstep with both leaf pipelines so a beat accepted on edge `l` presents `rsp_valid == 1` with its exact `dot_tag_t` on **`l + 5`**. Leaf `rsp_ready` stays `1'b1` for CTA beats because D-FIFO credits guarantee output capacity prior to issue.
4. **`K64` input mux boundary:** Because `K16` and `K64` occupy physically separate pipelines, a clean 2:1 `K64` input mux ahead of `nibble_decode`/`factor_decode` permits the optional autonomous per-core Andante indexer (`idx_fp4_beat`) to claim all `DOT_P` `blackwell_fp4_dot` units at `II = 1` concurrently while the resident CTA executes `K16` attention on `blackwell_f16tf32_dot`. CTA `fp4_beat` holds strict priority (`fp4_beat_ready = &fp4_leaf_req_ready`, `idx_fp4_ready = !fp4_beat_valid && (&fp4_leaf_req_ready)`), and `l + 5` responses tagged `fp4_is_idx_q[4] == 1'b1` route exclusively to `idx_fp4_rsp` without touching `asm_buf_q` or `d_slice`. Baseline cores tie `idx_fp4_beat_valid = 1'b0`.

<a id="slice-assembler"></a>

### `128 B` slice assembler and `e + 5` combinational final-beat bypass

The `128 B` slice assembler gathers `DOT_P` FP32 outputs returning on `l + 5` from `wide` or CTA `fp4` (`fp4_rsp_valid && !fp4_rsp_is_idx`) across the `4 * FOLD_U` beats of an `8 × 4` slice (`8` beats for `DOT_P = 4`; `16` beats for `DOT_P = 2`). Because [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) issues at most one sub-slice beat per cycle and both pipelines share fixed 5-stage latency, `wide_rsp_valid` and CTA `fp4_rsp_valid` never assert together.

- **Intermediate beats (`rsp_tag.last_beat == 0`):** On rising edge `t_beat + 5`, the assembler captures `DOT_P` FP32 words into `asm_buf_q[DOT_P * rsp_tag.u + p][rsp_tag.j]` (`p = 0..DOT_P - 1`). After `4 * FOLD_U - 1` beats, `asm_buf_q` holds `32 - DOT_P` FP32 cells (`112 B` for `DOT_P = 4`; `120 B` for `DOT_P = 2`).
- **Combinational final-beat bypass on `e + 5` (`rsp_tag.last_beat == 1`):** Because [blackwell_fifo](../../../allegro/rtl_specs/base/blackwell_fifo.md) drives `out_valid = (count_q != 0)` with **no empty push-to-pop bypass**, registering the final `DOT_P` cells into `asm_buf_q` before pushing to D FIFO would delay `d_fifo_out_valid` until `e + 7`. Instead, on rising edge **`e + 5`** (`cta_rsp_valid && rsp_tag.last_beat`), the assembler combinationally merges the `DOT_P` arriving FP32 outputs (`[DOT_P * u_max + p][3]`) with the `32 - DOT_P` buffered words in `asm_buf_q` directly onto `d_fifo_in_payload` (`d_slice_req_t`, `1,036` bits) and asserts **`d_fifo_in_valid = 1'b1`** (`d_slice.valid = 1'b1`) on **`e + 5`**. The `2-entry` D `blackwell_fifo` latches the completed slice on edge `e + 5` (`d_slice.ready == 1` guaranteed by pre-reserved credit) and asserts **`d_fifo_out_valid = 1'b1`** for 8-bank TMEM write grant on **`e + 6`**.

### Reset, drain, and SVA rules

- **Reset and `cta_clear`:** Synchronous `!rst_n` clears stage valid bits across `blackwell_f16tf32_dot`, `blackwell_fp4_dot`, and the 5-stage metadata pipes; `cta_clear` clears assembly activity only after drain. Shift shared tags and source validity until the pipes empty (`asm_buf_q` payload registers need no reset).
- **Drain (`empty_o`):** For CTA close require IDX drain as well. The array is empty when all `S0..S4` valid bits of both `wide` and `fp4` pipelines and the `128 B` slice assembler active state are `0`.
- **SVA properties:** Assert `!(wide_beat_valid && fp4_beat_valid)`, `!(wide_rsp_valid && cta_fp4_rsp_valid)`, `(&wide_req_ready)` and `(&fp4_req_ready)` under credit-governed CTA operation, `d_slice.valid |-> d_slice.ready` on `e + 5`, and lockstep equivalence between `wide_tag_q[4]`/`fp4_tag_q[4]` and leaf `rsp_valid` bits across all `DOT_P` lanes.

## Submodules

| Submodule | Instances | Connections and control |
|---|---:|---|
| [blackwell_f16tf32_dot](../../../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) | `DOT_P` | `K16` `BF16`/`FP16` 5-stage dot leaves (`dtype = {3'd0, ~fmt[0]}`, `shift = 4'd0`, `II = 1`). |
| [blackwell_fp4_dot](../../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) | `DOT_P` | `K64` `MXFP4` 5-stage dot leaves (`UE8M0` `factor_decode` replicated 2x across four 16-term groups, `II = 1`). |
