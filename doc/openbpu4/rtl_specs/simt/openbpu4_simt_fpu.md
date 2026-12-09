# Tagged SIMT floating point

One [SIMT core](../../../../rtl/openbpu4/baseline/openbpu4_simt_core.sv) submits
eight-lane RV64D operations to one [adapter](../../../../rtl/openbpu4/baseline/openbpu4_simt_fpu.sv).
Both cluster profiles and both values of `ENABLE_IDX` use eight tags.
Issue is in program order within a warp. Independent operations may finish
in any order, including operations from the same warp. Each tag names exactly
one warp instruction from operand capture through accepted writeback.
There is no instruction reordering queue or speculative execution.

## Basis in Vortex v3.0

[prepare-fpu.sh](../../../../integration/openbpu4/baseline/prepare-fpu.sh)
archives commit `7fe19369587c087f902c3e2bc2add612aa910a95`, applies the
[numerical, portability and PE configuration patch](../../../../integration/openbpu4/baseline/vortex-fpu.patch)
and packages the STD arithmetic with XLEN and FLEN 64. DSP inference applies
to multiplication. The soft FP32 and FP64 paths retain subnormal support.
The following comparison uses that arithmetic configuration throughout.
The Vortex core control files are reference designs outside the package.

| Boundary | Pinned Vortex RTL | OpenBPU4 at `0cdb125` | Tagged OpenBPU4 |
| --- | --- | --- | --- |
| Issue | [Issue slice](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/core/VX_issue_slice.sv) buffers each warp, selects a ready head, collects operands and dispatches. One issue opportunity per slice per clock. | Round-robin synchronous fetch then execute. A live FP instruction excludes its owner from fetch and denies all other FP starts. | Same two-clock shared front end. The selected warp can issue independent FP, integer, memory and command instructions. |
| Dependencies | [Decode](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/core/VX_decode.sv) marks most FP operations as writers of the flags special register. The [scoreboard](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/core/VX_scoreboard.sv) tests used sources and destination plus read/write special registers. This serializes same-warp flag writers. It computes registered readiness after EOP release and any staging reservation. At eight warps its arbiter is sticky round robin. | A single destination record and whole-warp hold cover FP dependencies. Windows have separate busy maps. | Live destinations form X and F maps. Commutative flag updates overlap until a same-warp CSR boundary. |
| Capacity | [Configuration](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/VX_config.toml) sets queue size to twice SIMD width divided by FPU lanes. With equal widths that gives **two** records per block. [VX_fpu_unit](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/fpu/VX_fpu_unit.sv) acquires the [index buffer](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/libs/VX_index_buffer.sv) on execute fire and releases on response fire. | One, with constant tag zero. Request acceptance and waiting for a return are mutually exclusive states. | Eight shared records including queued requests and blocked writebacks. No per-warp partition. |
| Return and writeback | With one full-width block, STD uses `OUT_BUF=3`. A response retrieves the header including decoded write enable and drives gather. The priority [commit arbiter](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/core/VX_commit.sv) registers its winner per slice. EOP writeback releases scoreboard ownership separately from the FPU tag. | Consume STD directly, using the first operand register to hold a stalled result. | Register the STD winner with its tag. Keep the tag through the actual X or F port grant, including stalls. |

[VX_fpu_std](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/fpu/VX_fpu_std.sv)
routes requests to four independently enabled classes. Each
[serializer](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/libs/VX_pe_serializer.sv)
in the full-width reference has eight PEs for eight lanes, no input PE
register and a two-entry stream buffer at the output. Valid, mask and tag advance with the arithmetic.
The [FMA](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/fpu/VX_fma_unit_rtl.sv)
uses initialization, multiplication, alignment, accumulation, normalization
and rounding. Their depths are `1+6+1+1+1+2` for S and `1+5+2+1+1+2` for D.
The delayed precision selector uses the same enable. DIV/SQRT share a class.
F2F routes to CVT. A round-robin arbiter selects one complete response.
The raw II of one is a capability of the enabled arithmetic.

In Vortex the [allocator](https://github.com/vortexgpgpu/vortex/blob/7fe19369587c087f902c3e2bc2add612aa910a95/hw/rtl/libs/VX_allocator.sv)
registers its full bit and next free index. Even with a return on the
current edge a full store rejects a new header until the next edge.
Dynamic rounding is resolved at execution. At response fire the header
also selects the warp for the registered end-of-packet flag update.
OpenBPU4 snapshots rounding before its request slot and accrues flags
when the held response retires.

## Latency and sizing

Let `e` be the rising edge that captures operands from the register files.
Let `L` be the arithmetic depth. At full width and without stalls, the
Vortex reference takes `L+2` from **backend input** to response fire
(serializer buffer and registered shared output), then another clock through
commit arbitration to writeback. Operand collection, hazards and other
contenders can add delay before or after that interval. The OpenBPU4
columns start at **SIMT issue**, one edge before backend input.

For one Vortex block at the same arithmetic depths, an uncongested FMA
pair from ready warps can enter at 0 and 1 and release its two headers
at 14 and 15. The next pair can enter at 15 and 16. That gives a
**tag-limited ceiling of 2/15** warp FMAs per clock, or `2/(L+3)`
for a homogeneous class. This bound excludes dispatch, scoreboard and
operand collection delays. It does not predict whole-core Vortex IPC.
The original OpenBPU4 single-warp FMA stream was limited to 1/16.

The first table describes the full-width `P=4` configuration.

| Class | L | Prior issue to writeback | New issue to writeback | Earliest new dependent issue | Long independent stream, warp instructions/clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| FADD, FSUB, FMUL, fused operations | 12 | 14 | 15 | 16 | 1/2 |
| FDIV, FSQRT | 32 | 34 | 35 | 36 | 8/36 |
| CVT including F2F | 6 | 8 | 9 | 10 | 1/2 |
| Compare, min/max, sign, class, move | 2 | 4 | 5 | 6 | 1/2 |

Previously the owner could fetch only on the edge after writeback, then
execute one clock later. Its independent and dependent gaps were both
`L+4`. The registered winner adds one edge to writeback. A younger
instruction can now fetch during the producer's last cycle and observe the
write on its next execute edge. The no-stall dependency gap stays `L+4`.
An independent instruction can issue at `e+2` if granted. An isolated
dependency chain and an eight-chain stream therefore have very different
costs in the [operator model](../../../andante-openbpu4/analysis.md#scalar-service).

| Edge relative to issue of A | 0 | 1 | 2 | 3 | … | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP issue | A | | B | | … | G | | H | | I | |
| STD input | | A | | B | … | | G | | H | | I |
| FMA buffer input | | | | | | | A | | B | | C |
| Capture winner | | | | | | | | A | | B | |
| Writeback | | | | | | | | | A | | B |

A through H are independent FMAs. I may use A or its tag. With a backlog,
the next eligible issue depends on scheduling as well as the release edge.
A younger move at 2 would instead write at 7, ahead of A. Simultaneous
class returns wait at their serializers. Only the registered head of
the shared response buffer drives the writeback unit.

### Physical lanes on U250

`openbpu4_core_top` sets `SHARE_PES` when `DOT_P=2`. This applies to
both settings of `ENABLE_IDX`. Neither a narrow mask nor fewer resident
warps change the batch count. Every enabled PE accepts one lane per
clock. Four FMA PEs therefore match eight lanes per two-clock issue slot.
A second divider would only benefit sufficiently dense DIV/SQRT streams.
The FPGA profile chooses one for area, while the full-width profile
retains the original eight. Neither choice changes S/D precision, rounding,
exception handling or the separate IDX arithmetic.

| Class | PEs per core, Sim / FPGA | Batches, FPGA | FPGA writeback | Next dependent slot | Minimum independent gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADD, SUB, MUL, fused | 8 / 4 | 2 | 15 | 16 | 2 |
| DIV, SQRT | 8 / 1 | 8 | 42 | 44 | 8 |
| CVT | 8 / 4 | 2 | 9 | 10 | 2 |
| Non-computational | 8 / 4 | 2 | 5 | 6 | 2 |

At `e` issue captures the entire vector. For the two-batch classes,
lanes 0–3 enter at `e+1` and 4–7 at `e+2`. Only the latter edge can
replace the input. The second batch occupies the cycle formerly used
by the class output buffer. The shared arbiter captures the assembled
FMA at `e+14` for writeback at `e+15`. Conversion and comparison follow
the same rule. DIV/SQRT retains its own class buffer. The eight lanes
enter at `e+1..e+8`, so the full-width writeback at 35 moves to 42.
The result is readable at 43. An isolated warp retrying on even clocks
issues the dependent instruction at 44. Six independent divides can
overlap at issue edges 0, 8, 16, 24, 32 and 40. A divide holds the sole
input through its last batch, so even a younger FMA can wait. Bubbles,
a blocked final batch and simultaneous returns can extend these intervals.

For a homogeneous stream with tag count `T`, issue interval `I` and
writeback latency `W`, a tag can serve again on the first issue edge
strictly after `W`. Sustaining the front end needs
`ceil((W+1)/I)` tags. FMA needs eight at `I=2`. A front end issuing once per
clock would need sixteen for this complete path. With this
scheduler even four fully active cores still issue at most two warp FMAs
per clock in total. These are structural limits under the stated service.

| T | Tag bits | Records with valid, bits/core | Independent FMA rate | Full-width DIV rate |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 38 | 2/16 | 2/36 |
| 4 | 2 | 76 | 4/16 | 4/36 |
| **8** | **3** | **152** | **8/16** | **8/36** |
| 16 | 4 | 304 | 8/16 | 16/36 |

Eight is the smallest depth covering both the full FMA issue stream and
eight resident warps with one outstanding operation each. A deeper table
helps division-heavy mixtures, at the cost of more comparisons, return
multiplexing and wider tags in all four pipelines. Even sixteen falls
short of the eighteen credits for a full-width DIV stream at II 2.
For shared DIV the corresponding limit is `min(1/8,T/44)` on this grid.
The FMA stream still sets the common depth.
The [capacity sweep](../../../../experiments/level3-rtl/e12-kernel-performance/simt-fpu/)
overrides `FP_TAG_BITS` on the isolated core. The cluster fixes it at three.
The independent-rate column assumes enough distinct destinations and no
RF contention. The single-warp DIV fixture rotates sixteen destinations.

## Signal and ownership contract

The clock is rising-edge triggered and `rst_n` is synchronous, active low.
All pre-edge state below is private to one core. The core supplies the major
opcode check. The adapter decodes the FP suboperation combinationally.

| Adapter pins | Meaning at the sampling edge |
| --- | --- |
| `instr_i[31:0]`, `wid_i[2:0]`, `frm_i[2:0]`, `mask_i[7:0]`, three `8×64` operands | Current execute candidate, whether or not it issues. The core uses `legal_o`, `src_int_o`, `dst_int_o`, `uses_b_o` and `uses_c_o` to check and select operands. |
| `busy_o`, `warp_busy_o`, `x_busy_o[31:0]`, `f_busy_o[31:0]` | Any live tag, any live tag for `wid_i`, and pending destinations of that warp. These include the currently offered result. |
| `ready_o`, `start_i` | Ready requires a pre-edge free tag and a free or transferring input slot. Start is a one-edge **issue pulse** only when legal, ready, nonempty and hazard-free. It advances the PC and the issue-based instruction count once. |
| `done_o`, `accept_i` | A held result transfers only when both are high. The core can accept an empty response slot unconditionally. |
| `wb_wid_o[2:0]`, `wb_rd_o[4:0]`, `wb_fp_o`, `wb_mask_o[7:0]`, `result_o[7:0][63:0]`, `flags_o[4:0]` | Meaningful while done. The returned tag selects the destination, original mask, file (one for F) and flag policy. Payload stays stable through every stall and the accepting edge. |

| Resource | Acquire | Hold, release and reuse |
| --- | --- | --- |
| Tag, destination and exception policy | Start chooses the lowest free tag and captures `{wid:3, rd:5, mask:8, fp:1, accrue:1}`. | Keep live across all queues. Accepted WB at `w` clears only its own tag. No same-edge recycle. A different free tag can issue on `w`. A full pool at `w` first admits at `w+1`. |
| Request | Start samples all operands, decoded operation, format, resolved rounding and tag. | Hold until STD input fire. The old request can transfer on the edge that captures its replacement. |
| Serializer | Use one tag and stable operands for every batch. Advance only when enabled. | Ready marks the final input batch. A stalled serializer holds all partial results and mask information. |
| Shared response | The Vortex round-robin arbiter feeds `OUT_BUF=3`, a registered head plus one skid entry. | An empty skid slot can capture another winner while the head stalls. A full buffer can pop but cannot refill on that edge because ready is registered. Head data, flags and tag stay stable until accepted. Neither capture frees the tag. |
| Register and CSR | The tag covers the entire destination register for the issuing warp, even with a partial mask. | WB writes exactly the captured lanes. It also ORs the active-lane flags and sets FS Dirty. A dependent use, overwrite or ordered CSR can execute from `w+1`. |

## Dependencies and progress

- OR the selected warp's pending destinations with the
  [window masks](../tmem/openbpu4_tmem_window.md#freg-scoreboard).
  Check every used register and the destination. FP stores read F rs2.
  Fused instructions read F rs3. Conversions and moves use the decoded
  file. Integer consumers include branches, shuffles, address generation,
  atomics, CSR register forms and command operands. X and F numbers are
  disjoint. Never reserve or write x0. An FP result for x0 still owns a
  tag and retires flags. Treat f0 as an ordinary destination.
- Start captures each source before any younger same-warp write, closing
  WAR even across input stalls. Window stores read later, so their own
  masks protect each source through capture. LD16 and ST16 wait for older
  writers to f0..f15. A pending window GPR also blocks younger writers.
  Loads and integer division retain their existing warp exclusion.
- Snapshot dynamic rounding at issue. Preserve the raw move exceptions
  to NaN-box checking. Suppress spurious flags for sign injection, class
  and moves. Reads and writes of `fflags`, `frm`, `fcsr` and `mstatus.FS`
  drain that warp's tags, including x0 results. FS accesses also wait for
  its pending window F registers. Mask updates can overlap prior work.
  A zero-mask FP operation allocates nothing and leaves FS and flags alone.
- On a failed operand check, retry the same PC on a later round-robin
  visit. When an operand-ready FP instruction loses capacity, remember
  its warp. With any waiters, grant admission only to the first waiter
  cyclically after the last FP issuer. Advance that cursor only on start.
  A waiter cannot acquire a new dependency while holding its PC. No peer
  can pass it twice. Non-FP work remains eligible. This avoids repeatedly
  missing a periodic free slot at the same point in the fetch rotation.
  During FPGA serialization skip other recorded waiters in the fetch
  rotation until their turn. A new nonwaiting warp can still run.
- Each file retains **one** masked eight-lane write port. The
  [arbiter](../../../../rtl/openbpu4/baseline/openbpu4_wb_arbiter.sv) rotates
  a one-hot preference on each grant. If the preferred client is absent,
  take the first requesting client in the order below. A continuous
  requester wins within one rotation of service opportunities.

| Port | Service and fallback order |
| --- | --- |
| X | A non-retryable AMO pulse wins first. A pending MUL takes the next available edge and holds fetch until granted. After losing to a writeback, a ready one-cycle integer writer holds execute and reserves the next unpaused, non-AMO edge. Otherwise rotate among async window, SMEM, GMEM, integer DIV, FP and synchronous command retirement. Rotate separately among eight retiring warps. |
| F | Rotate among FP, SMEM, GMEM and window. X and F can transfer together. The FP response head supplies at most one of them. |

A paused scheduler lets writebacks drain, including the X port during a
pending retry. The retry cannot claim consecutive service edges after a
successful issue because fetch takes an edge. AMO stops new issue while
it drains. The bounds assume the normal AMO pulse contract, eventual
memory service, finite scheduler pauses and acceptance of held commands.
Unbounded external stalls have no latency guarantee.

## Reset and lifetime

Each `END_WARP` waits only for its own FP tags. Closing therefore implies
an empty FP pool. A real CTA launch waits for pre-CTA FP work to drain.
A nested `START_WARP` remains a no-op and never drains a peer warp.
The completion PC outside a CTA cannot assert idle with a live tag.
Normal teardown preserves the pre-existing register and CSR lifetime.
Software initializes registers and sets or clears accrued flags as needed.

On a [cluster fault or timeout](../top/openbpu4_cluster_top.md) at `e`,
`cancel_i` suppresses X and F writes immediately. Local bookkeeping on
that edge cannot publish a CTA or survive the synchronous reset on `e+1`.
That reset invalidates all STD pipelines, both response slots, the input,
tags, waiters, pending MUL, writeback preferences and per-warp CSRs.
Data arrays need no reset. Accepted AXI traffic drains independently.
No abandoned result can acquire a new CTA's tag or raise a late flag.

## Predicted cost and verification

The logical allocation per core includes 152 bits for the live table,
an eight-lane three-source operand register (1,536 data bits), its
three-bit tag, and two shared response entries. Each entry carries
512 result bits, five flag bits, a flag enable and a three-bit tag
(521 bits before stream control or arbiter metadata). Admission uses
an eight-bit waiter map and a three-bit cursor. The write ports use
18 rotating preference bits and a retry bit. These counts describe logical payloads only. PE sharing removes seven
of eight fully unrolled FP64 SRT pipelines and half of the FMA, conversion
and miscellaneous datapaths on U250. It adds operand selection and partial
result assembly. The three two-batch classes omit their private output
queues. The shared response queue cuts the combinational path from
writeback through the serializer enable back to issue. Neither profile
adds RF ports. Check actual LUT, FF, DSP and routing cost with the target
toolchain and placement constraints.

Check the eight comparisons and busy-mask decode into issue, the destination
mux through port selection, and WBU backpressure into the
response arbiter. The operand and result registers separate these paths
from arithmetic. No routed frequency or physical area is inferred here.

Run the [dual-configuration regression](../../../../integration/openbpu4/baseline/README.md#build-and-run).
The [core bench](../../../../test/openbpu4_baseline/tb_simt_fp.sv) checks
ordering, mask changes, full-pool contention, port conflicts, CSR state
and CTA transitions. The [differential driver](../../../../test/openbpu4_baseline/fpu_diff.cpp)
also submits mixed requests on consecutive clocks and checks held and
out-of-order results by architectural destination against SoftFloat.
The [cluster driver](../../../../test/openbpu4_baseline/cluster.cpp) forces
fault and deadline cancellation and reuses the destination after launch.
