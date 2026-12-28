# Instruction encoding and arithmetic

[Architecture](README.md) · [Execution](execution.md) · [CSA use](csa.md)

The attention build extends the [shared instruction interface](supported_instructions.md). Bind the binary to an image advertising its native capabilities through the build configuration. The full profile requires K32, direct B layouts and vector commands on **both** builds. The three capabilities can be tested independently. They do not consume the [Indexer revision bits](folded/supported_instructions.md#capability-and-instruction). No new discovery CSR is required.

## Decode and status

Use CUSTOM-2, opcode `0x5b`. The table lists `funct7` first. Assembly uses `.insn r 0x5b, funct3, funct7, rd, rs1, rs2`.

| funct7 | funct3 | Operation | Success visible to issuing warp |
| --- | --- | --- | --- |
| 0 | 0 | `MMA`, including `MMA.L` below | Zero on record admission. Use the existing commit and wait protocol for completion |
| 3 | 0 | Reserved | Illegal instruction |
| 3 | 1 | [`AIDX_TRY_SUBMIT`](folded/supported_instructions.md#capability-and-instruction) with `ENABLE_FOLD=1` | Return submission status |
| 3 | 2 | `MULMAX` | Zero after weighted data and row maxima publish |
| 3 | 3 | `PACK` | Zero after packed A and any retained coefficients publish |
| 3 | 4 | `UPDATE` | Zero after the final numerator acknowledgement and any coefficient release |

Decode **all seven** function bits before reducing the internal opcode. Route native vector requests independently of Indexer enable, busy and fault signals. For example, `funct7=4` must never alias `0`. A disabled or unknown instruction encoding takes the illegal-instruction path. A disabled MMA format or layout is an invalid **descriptor** on the existing `0/0` instruction.

Require `SIMTMASK=0xff` and uniform 64-bit sources. All unassigned bits and unused fields are zero. Reject an invalid descriptor, mask, mode, alignment, range, alias, missing valid input or coefficient ownership violation with `0x00000000ffffffff` in every lane. Rejection changes no other state, issues no memory access and creates no completion obligation. Resource pressure and pending conflicting writes stall a legal command. Wait for conflicting window and vector writers to publish before checking source validity. An older MMA marks D valid at admission, so a dependent MMA can enter the queue before the older result returns. Block the actual dependent access until the write settles. `rd=x0` suppresses only the result. Use the [execution rules](execution.md) for parking, faults and publication.

## MMA descriptors

Retain [shared M8 fields and alignment](supported_instructions.md#2-m8-mma-descriptors-and-operand-layouts), including `rs2[17:16]` for N, `rs2[20]` for TMEM A and `rs2[21]` for accumulation. `MMA.L` denotes the same instruction with a direct B layout. Only the following interpretations change.

| `rs2[19:18]` | Input format | K | Interpretation of `ext = {rs1[50:40], rs2[50:40]}` |
| --- | --- | --- | --- |
| 0 | BF16 | 16 | Zero for contiguous, otherwise a direct BF16 layout |
| 1 | FP16 | 16 | Must be zero |
| 2 | MXFP4 | 64 | Original A and B TMEM scale references, including all-zero references |
| 3 | E4M3 × E4M3 | 32 | Requires K32 even when contiguous. Zero for contiguous, otherwise layout 5 |

For `fmt=0,3` split `ext` into `[21]` reserved zero, `[20:18]` layout, `[17:12]` pitch in 128 B lines, `[11:3]` footer line and `[2:0]` scale index. Layout zero requires `ext=0`. It retains 128 B aligned B, 32 bytes per column and N in {8, 16, 32}. Nonzero layouts require direct B. Reject all unlisted combinations.

Each A row occupies 32 B. SMEM A spans 256 B at a 128 B boundary. TMEM A spans eight columns at a four-column boundary. D and optional prior C share N FP32 columns at a four-column boundary. Keep each TMEM range within one group. D must be disjoint from TMEM A and active MXFP4 scale references. Read-only inputs may alias one another. `accum=1` reads old D as C and `accum=0` uses +0. K32 places element k in bits `8*(k mod 4) +: 8` of word `floor(k/4)` in both A rows and B columns.

### Direct B

Let `base=rs2[15:0]` and `R(i)=base + 128*pitch*i` in SMEM bytes. Rows below are physical source rows. `B[k,n]` is the logical input of the dot. BF16 words are little-endian.

| Layout | Format, N | Rows × bytes | B[k,n] |
| --- | --- | --- | --- |
| 1 | BF16, 16 | 16 × 16 | Scale E4M3 at `R(n)+k` by the footer of row n, then round to BF16 |
| 2 | BF16, 16 | 16 × 32 | BF16 at `R(n)+2*k` |
| 3 | BF16, 32 | 16 × 32 | Widen E4M3 at `R(k)+n` to BF16 without scaling. Optional K16 comparison only |
| 4 | BF16, 32 | 16 × 64 | BF16 at `R(k)+2*n` |
| 5 | K32, 32 | 32 × 32 | Copy E4M3 at `R(k)+n` unchanged |

Use positive pitch, base aligned to row width, and complete rows that stay inside one 128 B line each. Require `base + (rows−1)*128*pitch + rowBytes <= 65536` with at least 19 unsigned bits throughout. For layout 5 and pitch 5, `0xb260` ends exactly at the limit and `0xb280` fails. Pitch 63 with base `0x3000` ends at 262,304 and must fail even though truncation to 18 bits yields 160.

Only layout 1 reads `128*footer_line + 8*n + scale_index` with index 0–6. All other layouts require both footer fields zero. Layout 3 must reject if the comparison mode is absent. Its A must already contain widened E4M3 weights for the comparison. It cannot replace native K32 feedback.

## TMEM vector descriptors

Each command operates across eight rows. For each reference `ref=(group<<9) + column`, bits `[10:9]` select one of four groups and `[8:0]` select the first column. This differs from the scalar `READ` encoding.

| Operand | Bits | Meaning |
| --- | --- | --- |
| `rs1` | 10:0, 21:11, 32:22 | References X, Y, Z respectively |
| `rs2` | 15:0 | SMEM byte offset S |
| `rs2` | 18:16, 19, 20 | Scale index, mode, retained slot respectively |
| `rs2` | 63:32 | FP32 maximum floor, only on `MULMAX` |

All SMEM spans must end at or below 65,536 with widened arithmetic. TMEM spans end at or below column 512 exclusive. Align 64-column ranges to 64 and 32-column slots to 32. Align a one-column maximum to four. Reject overlap between used references, counting the entire PACK slot. The intentional in-place update through X uses a single reference. Each enabled read requires valid columns. Addresses below use lane r in 0…7 and column i in 0…63.

| Operation | X | Y | Z | SMEM, mode and slot |
| --- | --- | --- | --- | --- |
| `MULMAX` | 64 masses | 64 weighted outputs | One maximum | S aligned to 128, span 512. Select footer byte 0–6. Mode and slot zero |
| `PACK` mode 0 | 64 weighted values | 32-column A slot | Zero | S aligned to 64, span 64. Allocate the selected free slot |
| `PACK` mode 1 | 64 masses | 32-column A slot | Zero | S and slot zero. BF16, no coefficient access |
| `UPDATE` mode 0 | 64 running values | 64 PV results | Zero | S aligned to 32, span 32. Consume the selected live slot of this warp |
| `UPDATE` mode 1 | 64 running values | Zero | Zero | S aligned to 32, span 32. Slot zero. Scale only |

- **MULMAX.** Write `Y[r,i]=mul32(X[r,i],scale(S+8*i+index))`. Reduce the rounded values together with the supplied floor using FP32 maximum. Publish only `Z[r,0]` per lane. Preserve neighboring cells and validity.
- **PACK.** In mode 0 load binary32 sigma at `S+4*r` and its supplied reciprocal at `S+32+4*r`. Retain sigma and convert `mul32(X[r,i],reciprocal)` to E4M3. Pack four consecutive bytes per cell, low first, and invalidate columns 16–31 relative to Y. In mode 1 round X directly to BF16 and pack two consecutive halfwords per cell, low first. Publish all 32 columns.
- **UPDATE.** Load binary32 alpha at `S+4*r`. Compute `prior=mul32(X[r,i],alpha)`. Write `fma32(Y[r,i],sigma,prior)` in mode 0 or the rounded prior alone in mode 1. Release sigma after the last acknowledged use. Two slots are shared per core, tagged by warp. The instruction consumes the current value of its slot. Software pairs each mode-0 PACK with exactly one mode-0 UPDATE. Mode 1 never acquires or releases a slot. Internal generations protect in-flight returns and cannot identify a stale software instruction.

## Arithmetic contract

**Dot.** Use the [Allegro low dot](allegro/rtl_specs/dot/blackwell_f4f6f8_dot.md) with both decoded scale adjustments zero, equivalent to unity. For finite E4M3 let `e=max(1,exp)−7` and `m=8*(exp!=0)+fraction`. The magnitude is `m*2^(e−3)`. Only `0x7f` and `0xff` are NaNs. Take E as the largest exponent of a nonzero product (`eA+eB`) or nonzero incoming binary32 C (`max(1,expC)−127`). Align each `(mA*mB)<<19` and `significand24(C)<<2` by right-shifting the unsigned magnitude by `min(27,E−term_exponent)`. Omit zero terms. Apply signs after truncation, sum in signed 33 bits and [pack](allegro/rtl_specs/dot/blackwell_dot_fp32_pack.md#numeric-contract) at exponent `E−25` with truncation. Empty, cancelling and underflow-to-zero results give +0. NaN takes precedence and returns `0x7fffffff`. Otherwise preserve infinite C. Dot operations leave scalar flags unchanged.

Use `Vector(2,3,3,a,b,c).value()` in the [integer reference](../../openbpu4/test/dot/reference.py) for the unscaled K32 boundary. With C and all other terms zero, put `448×448` and `(1/16)×(1/32)` in the first half and `−448×448` in the second. A single K32 returns `0x3b000000`. Two BF16 K16 feedback steps lose the small term and return zero.

**Conversion.** For layout 1 and MULMAX, UE8M0 codes 0–254 mean `2^(code−127)` and 255 denotes quiet NaN. Round the exact scaled K value once to BF16. Keep subnormals and signed zero. Conversion of a NaN to BF16 gives `0x7fc0`. BF16 overflow rounds to infinity under round-to-nearest, ties-to-even (RNE). The [CSA qualification profile](csa.md) distinguishes exceptional footer bytes from ordinary finite inputs. MXFP4 scale handling is unchanged.

**Vector.** Use fixed RNE and gradual underflow for binary32 multiply, fused multiply-add and narrowing, independent of `frm`. Use RISC-V `FMAX.S` semantics including +0 over −0, the numeric argument over one NaN and canonical `0x7fc00000` for two NaNs. Use the same canonical NaN for FP32 arithmetic. Pack E4M3 with signed zero, minimum subnormal `2^−9`, saturation at ±448 including infinities, and NaN `0x7f`. For `a=1+2^−23` and `b=1−2^−23`, `fma32(−1,1,mul32(a,b))` gives +0 but `fma32(a,b,−1)` gives `−2^−46`. Preserve both rounding boundaries.

For the vector interface, accrue IEEE arithmetic flags, including invalid on signaling NaNs, and detect tininess after rounding. BF16 conversion follows IEEE narrowing. For E4M3, finite magnitudes above 448 and infinities clamp with OF and NX. Signaling NaN raises NV. Other inexact finite conversions raise NX with UF for tiny inexact results. OR flags over all steps and lanes into the owner's `fflags` on successful completion, including concurrent scalar writeback. Set FS Dirty and retain the shared CSR ordering. Verify these conversion and flag choices independently before enabling the profile.
