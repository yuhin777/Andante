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
archives commit `7fe19369587c087f902c3e2bc2add612aa910a95`, applies the existing
[numerical and portability fixes](../../../../integration/openbpu4/baseline/vortex-fpu.patch)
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
has eight PEs for eight lanes, no input PE register and a two-entry
stream buffer at the output. Valid, mask and tag advance with the arithmetic.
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
class returns queue at their serializers. Stalls can change the winner
before capture, so only the registered winner drives the writeback unit.

For a homogeneous stream with tag count `T`, issue interval `I` and
writeback latency `W`, a tag can serve again on the first issue edge
strictly after `W`. Sustaining the front end needs
`ceil((W+1)/I)` tags. FMA needs eight at `I=2`. A front end issuing once per
clock would need sixteen for this complete path. With this
scheduler even four fully active cores still issue at most two warp FMAs
per clock in total. These are structural limits under the stated service.

| T | Tag bits | Records with valid, bits/core | Independent FMA rate | Independent DIV rate |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 38 | 2/16 | 2/36 |
| 4 | 2 | 76 | 4/16 | 4/36 |
| **8** | **3** | **152** | **8/16** | **8/36** |
| 16 | 4 | 304 | 8/16 | 16/36 |

Eight is the smallest depth covering both the full FMA issue stream and
eight resident warps with one outstanding operation each. A deeper table
helps division-heavy mixtures, at the cost of more comparisons, return
multiplexing and wider tags in all four pipelines. Even sixteen falls
short of the eighteen credits for an unrestricted DIV stream at II 2.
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
| Serializer / shared response | STD output transfers into the response register if empty or the old response transfers. | When full and blocked, keep data, flags and tag unchanged. Backpressure propagates into the per-class buffers and their enables. No early scoreboard clear on arithmetic completion. |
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
- Each file retains **one** masked eight-lane write port. The
  [arbiter](../../../../rtl/openbpu4/baseline/openbpu4_wb_arbiter.sv) rotates
  a one-hot preference on each grant. If the preferred client is absent,
  take the first requesting client in the order below. A continuous
  requester wins within one rotation of service opportunities.

| Port | Service and fallback order |
| --- | --- |
| X | A non-retryable AMO pulse wins first. After losing to a writeback, a ready one-cycle integer writer holds execute and reserves the next unpaused, non-AMO edge. Otherwise rotate among async window, SMEM, GMEM, integer DIV, FP and synchronous command retirement. Rotate separately among eight retiring warps. |
| F | Rotate among FP, SMEM, GMEM and window. X and F can transfer together. The one FP response register supplies at most one of them. |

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

On a [cluster fault or timeout](../top/openbpu4_cluster_top.md), the local
synchronous reset wins on the detection edge. Suppress both RF write
enables, flush all STD valids, request and response valid, tag ownership,
admission waiters, writeback arbitration state and per-warp CSRs. Payload
arrays need no reset. There is no external FP return after reset.
Discard the failed launch and drain accepted AXI traffic independently.
No abandoned result can acquire a new CTA's tag or raise a late flag.

## Predicted cost and verification

Relative to the single-operation adapter, replace 17 destination bits
with 152 bits including validity and flag policy. Add 512 bits for a
separate result, two three-bit local tags and two additional tag bits at
each of `12+32+6+2+4×2=60` upstream storage positions. Request and response
valid replace two FSM bits and the flag latch stays five bits. Add 11 bits
for pending admission and cursor, 18 for the three rotating preferences and
one for integer retry. This gives **803 additional logical state bits per
core** before synthesis, counting the old tied tag as one source bit.
Physical cost depends on constant removal, shift-register mapping and RF
replication. Arithmetic, RF access counts and tensor pipelines are unchanged.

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
