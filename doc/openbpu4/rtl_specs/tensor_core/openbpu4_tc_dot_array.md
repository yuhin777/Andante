# openbpu4_tc_dot_array

## Description

The [native dot array](../../../../openbpu4/rtl/core/openbpu4_tc_dot_array.sv) accepts K16, K32 and K64 traffic from the MMA engine. The two-core profile has two output lanes per core. The [Folded scorer](../../folded/proposal.md) shares the K64 datapath and keeps a separate issue schedule and reducer. See the [K32 execution rules](../../execution.md) for the shared return slot and long-to-short issue guard.

## Shared K64 return

When `ENABLE_FOLD=1` and `DOT_P=2`, the tensor sends the 880 operand bits below the tag to the [two shared K64 lanes](../../folded/proposal.md#one-d128-issue). With `SHARE_FP4=1` the array takes both FP32 results from `cim_data_i`. The existing five-stage tag and valid history qualifies the return. Scan results have no native tag and consume no D credits. Other configurations instantiate the original FP4 leaves.

## Functionality

Parameters: `DOT_P` (`4` for `OpenBPU4SimConfig`, `2` for `OpenBPU4FPGAConfig`) and `FOLD_U = 8 / DOT_P` (`u_max = FOLD_U - 1`). All pipeline leaves follow [OpenBPU4 common protocol](../top/openbpu4_cluster_top.md#common-protocol) and [FP32 pack rules](../../allegro/rtl_specs/dot/blackwell_dot_fp32_pack.md#numeric-contract).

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
| `tag` | 17 | Metadata for the five-stage FP4 pipeline |
| `a` | `DOT_P × 256` | `DOT_P` A row vectors (`32 B` = `64` E2M1 nibbles each, rows `DOT_P * u + 0 .. DOT_P * u + DOT_P - 1`). |
| `b` | 256 | `1` broadcast B column vector (`32 B` = `64` E2M1 nibbles, column `4s + j`), decoded once and broadcast to all `DOT_P` lanes. |
| `sa` | `DOT_P × 16` | `DOT_P` A scale halfwords (`bits[7:0]` for `K0..31`, `bits[15:8]` for `K32..63`). |
| `sb` | 16 | `1` broadcast B scale halfword (`bits[7:0]` for `K0..31`, `bits[15:8]` for `K32..63`). |
| `c` | `DOT_P × 32` | `DOT_P` old-C FP32 scalars (or `32'h0000_0000` when `accum == 0`). |

<a id="allegro-adaptation"></a>

### Arithmetic primitives

Each of the `DOT_P` lanes instantiates one `blackwell_f16tf32_dot` ([RTL](../../../../openbpu4/rtl/allegro/dot/blackwell_f16tf32_dot.sv)). With `SHARE_FP4=0` it also instantiates one `blackwell_fp4_dot` ([RTL](../../../../openbpu4/rtl/allegro/dot/blackwell_fp4_dot.sv)) using decoders from `blackwell_dot_pkg` ([RTL](../../../../openbpu4/rtl/allegro/dot/blackwell_dot_pkg.sv)).

1. **`blackwell_f16tf32_dot` (`wide_req_t`, `740` bits):**
   - `wide_req_t = {a[15:0]:352, b[15:0]:352, c:32, shift:4}` where each `wide_t` (`22` bits) is `{cls:2, sign:1, sig:11, e:8}`.
   - OpenBPU4 encodes `fmt = 0` for `BF16` and `fmt = 1` for `FP16` ([supported instructions](../../supported_instructions.md#2-m8-mma-descriptors-and-operand-layouts)), whereas `blackwell_dot_pkg::wide_decode` assigns `dtype = 4'd0` to `FP16` and `dtype = 4'd1` to `BF16`. Therefore the decoder passes **`dtype = {3'd0, ~wide_beat.fmt}`**, `raw = {16'd0, raw16}`, `negate = 1'b0`, and `shift = 4'd0`:
     - `a_wide[p][k] = wide_beat_valid ? wide_decode({16'd0, wide_beat.a[p][16*k +: 16]}, {3'd0, ~wide_beat.fmt}, 1'b0) : '0` (`p = 0..DOT_P-1`, `k = 0..15`).
     - `b_wide[k] = wide_beat_valid ? wide_decode({16'd0, wide_beat.b[16*k +: 16]}, {3'd0, ~wide_beat.fmt}, 1'b0) : '0` (`k = 0..15`, decoded once and broadcast across `DOT_P` lanes).
     - `wide_req[p].c = wide_beat.c[p]`, `wide_req[p].shift = 4'd0`.
2. **`blackwell_fp4_dot` (`fp4_req_t`, `784` bits):**
   - `fp4_req_t = {a[63:0]:320, b[63:0]:320, c:32, sa[3:0]:56, sb[3:0]:56}` where `nibble_t` is `5` bits (`{sign:1, q:4}`) and `factor_t` is `14` bits (`{nan:1, sig:4, e:9}`).
   - Each 64-term vector decodes via `nibble_decode(raw4, 1'b0)` (`k = 0..63`) when `fp4_beat_valid` is asserted (`'0` otherwise).
   - Each 32-bit TMEM `MXFP4` scale cell carries two 8-bit `UE8M0` scale exponents in its low 16 bits (`bits[7:0]` for `K = 0..31` and `bits[15:8]` for `K = 32..63`; bits `[31:16]` ignored). Revision 1 decoding uses `factor_decode(scale_byte, 1'b0)` (`ue4m3 = 1'b0`) with 2x group replication per `16`-term group (`h = 0..3`):
     - `sa[0] = factor_decode(fp4_beat.sa[p][7:0],  1'b0)` (`K0..15`), `sa[1] = factor_decode(fp4_beat.sa[p][7:0],  1'b0)` (`K16..31`)
     - `sa[2] = factor_decode(fp4_beat.sa[p][15:8], 1'b0)` (`K32..47`), `sa[3] = factor_decode(fp4_beat.sa[p][15:8], 1'b0)` (`K48..63`)
     - `sb[0] = factor_decode(fp4_beat.sb[7:0],  1'b0)`, `sb[1] = factor_decode(fp4_beat.sb[7:0],  1'b0)`
     - `sb[2] = factor_decode(fp4_beat.sb[15:8], 1'b0)`, `sb[3] = factor_decode(fp4_beat.sb[15:8], 1'b0)`
     - `fp4_req[p].c = fp4_beat.c[p]`.
   - The original leaf uses `mx_scale` with `MX_GROUPED`, significand 8 and exponent `code − 130` including code zero. The shared lanes add unsigned scale codes directly. Both implementations treat 255 as invalid. Eligibility comes from nonzero product activity before cancellation. Include C even when zero, truncate the four 16-term contributions separately and pack toward zero. The shared leaf parameter defaults off for other Allegro callers.

<a id="slice-assembler"></a>

### `128 B` slice assembler and `e + 5` combinational final-beat bypass

The `128 B` slice assembler gathers `DOT_P` FP32 outputs returning on `l + 5` from `wide` or CTA `fp4` across the `4 * FOLD_U` beats of an `8 × 4` slice (`8` beats for `DOT_P = 4`; `16` beats for `DOT_P = 2`). Because [openbpu4_tc_mma_engine](openbpu4_tc_mma_engine.md) issues at most one sub-slice beat per cycle and both pipelines share fixed 5-stage latency, `wide_rsp_valid` and CTA `fp4_rsp_valid` never assert together.

- **Intermediate beats (`rsp_tag.last_beat == 0`):** On rising edge `t_beat + 5`, the assembler captures `DOT_P` FP32 words into `asm_buf_q[DOT_P * rsp_tag.u + p][rsp_tag.j]` (`p = 0..DOT_P - 1`). After `4 * FOLD_U - 1` beats, `asm_buf_q` holds `32 - DOT_P` FP32 cells (`112 B` for `DOT_P = 4`; `120 B` for `DOT_P = 2`).
- **Combinational final-beat bypass on `e + 5` (`rsp_tag.last_beat == 1`):** Because [blackwell_fifo](../../allegro/rtl_specs/base/blackwell_fifo.md) drives `out_valid = (count_q != 0)` with **no empty push-to-pop bypass**, registering the final `DOT_P` cells into `asm_buf_q` before pushing to D FIFO would delay `d_fifo_out_valid` until `e + 7`. Instead, on rising edge **`e + 5`** (`cta_rsp_valid && rsp_tag.last_beat`), the assembler combinationally merges the `DOT_P` arriving FP32 outputs (`[DOT_P * u_max + p][3]`) with the `32 - DOT_P` buffered words in `asm_buf_q` directly onto `d_fifo_in_payload` (`d_slice_req_t`, `1,036` bits) and asserts **`d_fifo_in_valid = 1'b1`** (`d_slice.valid = 1'b1`) on **`e + 5`**. The `2-entry` D `blackwell_fifo` latches the completed slice on edge `e + 5` (`d_slice.ready == 1` guaranteed by pre-reserved credit) and asserts **`d_fifo_out_valid = 1'b1`** for 8-bank TMEM write grant on **`e + 6`**.

### Reset, drain, and SVA rules

- **Reset and `cta_clear`:** Synchronous `!rst_n` clears stage valid bits across `blackwell_f16tf32_dot`, `blackwell_fp4_dot`, and the 5-stage metadata pipes; `cta_clear` clears assembly activity only after drain. Shift shared tags and source validity until the pipes empty (`asm_buf_q` payload registers need no reset).
- **Drain.** `empty_o` covers all issue pipelines and unfinished slice assembly.
- **SVA properties:** Assert `!(wide_beat_valid && fp4_beat_valid)`, `!(wide_rsp_valid && cta_fp4_rsp_valid)`, `(&wide_req_ready)` and `(&fp4_req_ready)` under credit-governed CTA operation, `d_slice.valid |-> d_slice.ready` on `e + 5`, and lockstep equivalence between `wide_tag_q[4]`/`fp4_tag_q[4]` and leaf `rsp_valid` bits across all `DOT_P` lanes.

## Submodules

| Submodule | Instances | Connections and control |
|---|---:|---|
| [blackwell_f16tf32_dot](../../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) | `DOT_P` | `K16` `BF16`/`FP16` 5-stage dot leaves (`dtype = {3'd0, ~fmt[0]}`, `shift = 4'd0`, `II = 1`). |
| [blackwell_fp4_dot](../../allegro/rtl_specs/dot/blackwell_fp4_dot.md) | `SHARE_FP4 ? 0 : DOT_P` | `K64` `MXFP4` 5-stage dot leaves (`UE8M0` `factor_decode` replicated 2x across four 16-term groups, `II = 1`). |
