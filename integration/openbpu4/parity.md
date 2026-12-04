# OpenBPU4 execution coverage

The Vortex reference is Andante `1c72dd19002f4d6cc0fe1fd41df3eb76f8a5989f`. The OpenBPU4 starting point is `ccc63a3e111618b7bc8b4469fb27b4f67492eb4c`, the open head of [PR 11](https://github.com/yuhin777/Andante/pull/11). Host builds pin OpenBPU3-SM at `ac278aba83030a5e9eae072d4fb351a00e04ce37`. Each new PR targets its predecessor until the dependency is merged.

| Observable behavior | Vortex reference | OpenBPU4 starting behavior | Acceptance workload |
| --- | --- | --- | --- |
| Cross-K accumulation | MMA descriptor flag 1 selects old D as C | Adapter fixes flags to zero | Stage two distinct K16 pairs, overwrite, wait, accumulate, wait, then read all 2,048 cells |
| Two commands in flight | Two command records, ordered completion, dependency tracking | Adapter blocks every tensor instruction while the backend is busy | Submit the same pair without a wait, hold a third request at full capacity and check acceptance, D and completions |
| Selectable D | D has a four-column-aligned base | Adapter fixes D at zero | Write two independent tiles and read both after completion |
| TMEM window transfers | Per warp, 16 columns per x16 load or store | Each scalar read drains 16 beats and retains one column; stores are disconnected | Warp writes and reads lane- and column-distinguishing data; count actual window requests and beats |
| Overlapped panel copies | DXA reads global memory and writes a shared-memory panel | Explicit warp stores populate private scratchpad | Transfer at least three panels through two buffers, check overlap and the final use of each old buffer |
| CTA transaction synchronization | Four resident warps can use CTA-local transaction barriers | One full warp and a whole-engine wait | Separate producer and consumer warps, check phase completion, visibility and owner reuse |
| Block-scaled MXFP4 | K64 descriptor and TMEM E8M0 scale operands | Adapter selects BF16 and fixes scale columns | Load non-unit scales, issue K64 and compare the complete FP32 output |
| Warp FP32 fused multiply-add with a zero factor | The M3 softmax uses FP32 fmaf for range reduction | After FMUL.S(2,3), FMADD.S(+0,3,0.5) returned 6.5 in every lane at cycle 334 on the real host. The expected result is 0.5 | Exercise zero in either multiplicand and mixed zero/nonzero lanes before the final softmax replay |
| Sparse attention | Two-case M3 kernel, shared fixture and precision oracle | Starting acceptance stops at a BF16 tile | Check scores, selected block IDs and final BF16 bits, align timing events, compare transfer, execution, synchronization and readback cycles |

The [instruction contract](../../doc/vortex_blackwell/supported_instructions.md), [MMA queue](../../rtl/vortex_blackwell/vbw_cmd_queue.sv), [host adapter](../../rtl/openbpu4/openbpu4_tc.sv) and [M3 replay](../vortex/msa/README.md) are the comparison points. The host ISA can differ while preserving the observable data and ordering guarantees.

## Cross-K accumulation

The initial host rejected the flagged B operand at writeback cycle 898. Its D[0,0] was `0x42075580` instead of `0x42d27640`; all 2,048 sums differed. All 2,048 values in the separate overwrite check matched. With flag bit 1 routed into the shared backend, the same image passed both complete tiles and their dependent register copies. The three launch writebacks occurred at cycles 817, 898 and 3860, with completion transfers at 893, 974 and 3936. These are RTX 5080 Verilator simulation cycles.

## Two-command admission

With the same panels as the waited test, the single-command adapter deferred the second acceptance to cycle 894, one edge after completion at 893. After exposing the two backend records, the first pair entered at 815 and 817, completing at 893 and 957. In the three-command probe the third descriptor remained under backpressure from 3845 through 3919 and entered the retired record once at 3920. All 2,560 D acknowledgements and 1,024 old-C read grants were attributed to individual commands. Each dependent slice read followed all eight corresponding producer acknowledgements. Each pair performed 96 C reads while the producer still held its record. The two 2,048-cell checkpoints and dependent copies matched.

## Selecting a destination

Two in-flight commands still wrote only columns 0–63, forcing independent tiles to share storage. Destination addressing also establishes the shared coordinate system for upcoming register windows and scale data. The acceptance program selects D=4 and D=448, verifies both independent tiles and tests the ownership of a partially initialized range.

The previous host rejected D=4 at cycle 820 before admission. The identical program on the revised core admitted commands at 818, 820, 6749 and 6751 and received completions at 896, 960, 6827 and 6891. All 8,192 FP32 results and dependent copies matched, and eight invalid operations were rejected. The directed test also accumulated across two adjacent initialized destinations.

## TMEM x16 windows

The Vortex window port transfers sixteen columns per request. The previous OpenBPU scalar instruction returned just one selected beat, and its host had no store path. At PC `0x80000080` the previous core trapped on the first SET instruction (`0x0055ca5b`) and fetched the zero trap vector. The acceptance program requires a complete unaligned snapshot, lane-local indexing, fully acknowledged stores and CTA-private state.

The same real-warp program passed on the revised core. Fetching all 512 raw words with one LD16 and sixteen GETs took 128 cycles from admission through the final dependent copy. Sixteen scalar reads covering the same words used 16 requests, 256 beats and 719 cycles. The unaligned store received 160 bank acknowledgements before completion. The directed bench passed 547 request/response pairs with 5,168 load beats and 80 store beats under the tested service conditions.

## Block-scaled K64

The x16 window permits a real warp to initialize scales. The acceptance program stores two independent packed K64 panels and writes row-, column- and K-half-dependent scale words into columns 325, 331 and 332. It checks the first FP32 tile and the subsequent accumulation at D=80 against the Vortex numerical oracle. Every expected accumulated cell differs from the first product. The preceding core accepted the scale store, rejected the first MMA at cycle 756, and returned `0xffffffff` for D[0,0] instead of `0xc38e8e00`. Its failed accumulation left the same value instead of `0xc4b27f80`.

The same program admitted the K64 overwrite and accumulation at cycles 754 and 3718. Their completions transferred at 832 and 3797. All 4,096 FP32 values and dependent copies matched. A directed scale dependency also required the younger scale read to follow all 512 acknowledgements from an older D writer.

## Scalar FMA during softmax

A compiled warp probe isolated a numerical failure in the attention kernel's FP32 range reduction. The scalar multiplier can return zero immediately for a finite zero factor. On that edge the unrounded product sent to the FMA adder still referred to the previous multiply. On the preceding full host, FMUL.S(2,3) followed by FMADD.S(+0,3,0.5) produced 6.5 in all 32 lanes. The failing regression's first integer result retired at cycle 341. The acceptance also covers a negative zero in the second factor, mixed zero/nonzero lanes and the invalid zero-times-infinity case.

The revised multiplier forwards its signed special product to the adder on the bypass transaction. The adder constructs NaN and infinity at the architectural output width. The identical warp program returned 0.5, alternating 0.5/6.5 and canonical NaN as appropriate. All dependent copies matched. A separate 32-lane compiled replay of the shared softmax exponential at x = −lane/8 matched all 32 correctly rounded FP32 host values after the finite-zero fix.

## Global panel copies and double buffering

The previous warp could populate a panel only through explicit stores. The acceptance program starts five actual memory transfers, accumulating the first three BF16 K16 panels through two local buffers. Each transfer must accept one descriptor, read all 48 physical 64-byte bursts, receive 384 data beats, and write the expected 24 scratchpad lines. Trace checks require overlapping dot issues and data responses, a strictly later first overwrite of the reused buffer, and a held second copy that enters the slot exactly once. The existing core trapped on the first valid COPY at PC `0x80000080`, instruction `0x020b0a5b`.

On the integrated core all 2,048 three-panel FP32 sums and their dependent copies matched. Each overlap contained 64 dot issues and 58 external response beats. The last scratchpad read of the first panel occurred at cycle 803 and its first overwrite at 1216. The five copies produced exactly 240 physical bursts, 1,920 responses and 120 local line writes.

## Multi-warp CTA transaction phases

The reference uses four resident warps, eight barrier slots and up to 32 registered events. The previous host recognized only the legacy START with rs1=x0. A real program supplying four in x4 retired `0x00c2007b` at PC `0x8000004c`, fetched the zero trap vector and allocated no warps. The acceptance program requires four physical warp IDs, CTA thread IDs 0–127, private window slots, and two bound operations whose shared phase releases only after the final MMA completion. It then reuses the same phase slot and starts a fresh CTA to check ownership.

The same image allocated physical warps 0 through 3 at cycles 308–311. TID remained lane-local and THREAD_BASEID returned 0, 32, 64 and 96. The producer's copy and MMA supplied credits at 977 and 1060. All three consumers observed the pending phase before the first transition became visible at 1061. Reuse changed the phase again at 11913. Four independent warp readbacks matched 8,192 FP32 values and dependent copies. Exit released the CTA at 11947 and the following CTA began at 11959 with clear bindings, phase and window ownership.

## Scalar extrema and subtraction in sparse attention

The reference warp reduces block scores with FMAX.S, subtracts the peak before exponentiation and writes the rounded softmax weights. On the preceding OpenBPU host, FMAX.S(17,−infinity) returned −infinity. A separate two-operand witness from the first selected block's actual score vector was FSUB.S(0x3e87c3b6,0x3f624630), which returned 0x3f1e6455 instead of 0xbf1e6455. This positive exponent argument produced a weight greater than one. The host arithmetic regression checks numeric ordering, signed zeros, NaNs and both operand orders for near cancellation. A directed test holds the exact-zero result while the input rounding mode changes.

The unchanged real-warp image returned −0, 17 and the negative subtraction result at the same retirement cycles 357, 399 and 474 as the three failing predecessor probes. All 20 operand/operation cases and dependent register copies matched on all 32 lanes. The generated FP32 close path retained signed zero for both rounding modes and the negative nonzero result through output backpressure.

## Sparse-attention acceptance

The two real-warp replays matched the pinned Vortex scores, selected block IDs and all 32 BF16 words. The 32 MMA intervals per case totalled the same 2,502 cycles on both hosts. Simulated end-to-end cycles were 192,857 and 190,356 on OpenBPU4 versus 73,852 and 72,418 on Vortex. The [workload, interval boundaries, measured differences and remaining host limitations](msa/README.md) are recorded alongside the reproducible checker.
