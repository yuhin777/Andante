# Andante-OpenBPU4 instruction and programming model

Andante adds one asynchronous operation to the [OpenBPU4 ISA](../openbpu4/supported_instructions.md). The [eight-lane implementation](../../rtl/openbpu4/baseline/files.f) is the reference for native commands. The [integration delta](rtl_specs/openbpu4_idx_top.md#enable-idx-delta) specifies the enabled configuration. Default `ENABLE_IDX=0` preserves the native target. On U250 select the revision 1 binary only when [capability bit 31 at AXI4-Lite byte offset `0x064`](rtl_specs/openbpu4_idx_top.md#csr-map) is set. This is a host register. The kernel uses ordinary RV64 registers for submission.

<a id="submit"></a>

## 1. Submission

| Field | Value |
| --- | --- |
| Instruction | `IDX_SUBMIT rd, rs1, rs2`, R type, `.insn r 0x5b, 0, 3, rd, rs1, rs2` |
| Decode | `opcode=0x5b`, `funct7=3`, `funct3=0` |
| `rs1` | 64-bit **physical** address `0x0800_ff80` of the core-local descriptor |
| `rs2` | `[3:0]` completion slot, `[4]` destination 0/1, `[5]` expected pre-flip parity, `[63:6]=0` |
| `rd` | 0 on admission, `0x0000_0000_ffff_ffff` on rejection, all eight lanes. `x0` suppresses only the write. |

In [`openbpu4_simt_core`](../../rtl/openbpu4/baseline/openbpu4_simt_core.sv), extend `is_cmd` only for the complete enabled encoding above. Preserve functions 0 and 1 and the four legal function-2 shuffles. For this instruction on a disabled build, or for any unknown encoding, the core reports illegal instruction (cluster code 4, faulting PC). No submission reaches the router. In the integrated package replace `funct7_bit` by `funct7_lo = insn[26:25]` in [`custom2_req_t`](../../rtl/openbpu4/baseline/openbpu4_pkg.sv) and both endpoints. The request grows from 147 to 148 bits in both builds. Decode the five-bit operation `{funct7_lo, funct3} = 5'h18` before applying native checks. Truncating it to four bits would issue `BAR_INIT`.

### Router transaction

1. Wait for older source and destination hazards, including FP-to-GPR results for either operand or nonzero `rd`. A pending FP writer releases its destination for the next edge after accepted writeback. Independent FP instructions may remain in flight. Hold a stalled SIMT offer and both full-width uniformity predicates until transfer. [The router](../../rtl/openbpu4/baseline/openbpu4_cmd_router.sv) captures `req_q[w]` and sets `pending_q[w]`. Reject if the mask differs from `0xff` (including zero), either operand differs across any two lanes, the address is wrong or reserved bits are set. A busy producer does not delay eligibility for static rejection. Once selected, this decision returns immediately without reading SMEM.
2. A statically legal request waits for the idle producer and free probe context. On a main round-robin win, consume the pending request, latch `{wid:3, rd:5, slot:4, dest:1, parity:1}` and pulse `idx_probe_req` once. Produce no response yet. With IDX enabled block capture for a warp with a pending request, active probe or held response, and for all warps during `closing_q`. The disabled router can buffer behind a held response. Neither build can redispatch that warp while the response is held. The separate window dependency query keeps its own cursor.
3. [Control](rtl_specs/openbpu4_idx_ctrl.md#probe-validation) requests row 511 until grant `g`, captures its immutable 1,024 bits at `g+1` and validates header plus five planes at `g+2..g+7`. Hold `idx_probe_done` and `idx_probe_ok` until the retained warp wins main arbitration again, earliest `g+8`. Other warps may dispatch during validation. Advance the main cursor on both visits. A completed probe competes even on validation failure.
4. On this final edge require `idx_probe_ok`, pre-edge claimability and matching parity. On success pulse `idx_start_valid` with `idx_start = {wid:3, slot:4, dest:1, parity:1}`, promote the snapshot and lock the barrier atomically. Otherwise pulse `idx_probe_abort`. Release the probe in either case. A late rejection permits only the descriptor read. No job, DDR traffic, result store, lock, arrival or launch fault follows from rejection.
5. Both immediate rejection and final decision return one 42-bit `{wid:3, rd:5, is_async_win:1, park_warp:1, status:32}` with both flags zero. At the router boundary, retain a stalled decision in `held_q[w]` without replaying it. The integrated SIMT core ties `rsp_ready` high and can save an answer in `saved_q[w]` while integer writeback is busy. The SIMT warp stays pending through retirement, including when `rd=x0`. A delayed retirement never gates scan progress or publication.

Inspect the status before waiting. Rejection creates no future completion. Admission reports ownership of the job, with its result available only after the [phase join](#ordering).

## 2. Descriptor and result ABI

One 128 B little-endian structure occupies `[0xff80,0x10000)` in SMEM offsets relative to `0x0800_0000`. Integer fields are unsigned unless specified. Fill reserved bytes with zero. Structure validation is part of the final decision.

| Byte | Type | Field | Rule |
| ---: | --- | --- | --- |
| 0 | u16 | `version` | 1 |
| 2 | u8 | `mode` | 0 MSA, 1 CSA, 2 E14 diagnostic MSA |
| 3 | u8 | `rows` | MSA 1..32, otherwise 1 |
| 4 | u32 | `q0` | First original position, `q0+rows ≤ 524288`. MSA first and last positions must have the same `floor(q/128)`. E14 requires 383. |
| 8 | u32 | `C` | CSA compressed capacity in entries, 0..131072. Zero for both MSA modes. |
| 12 | u32 | `cookie` | Software trace ID echoed on a numeric fault. No uniqueness or lifetime function. |
| 16, 24, 32 | u64 each | `qval, qscale, weight` | Physical DDR bases of query planes |
| 40, 48 | u64 each | `kval, kscale` | Physical DDR bases of index Key planes |
| 56..127 | bytes | reserved | All zero |

Define `U = rows` for MSA, `64` for CSA and `1` for E14. Define `J = 128 floor(q0/128)` for MSA, `min(C,floor((q0+1)/4))` for CSA and `384` for E14. Let `up(n,a) = a ceil(n/a)`. If `J=0` require all five bases zero and bypass setup. Otherwise require the following spans. Unused bases are zero.

| Plane | MSA | CSA | E14 |
| --- | ---: | ---: | ---: |
| `qval` | `64 up(U,8)` B | 4,096 B | 512 B |
| `qscale` | `4 up(U,16)` B | 256 B | unused |
| `weight` | unused | 256 B | unused |
| `kval` | `64 up(J,32)` B | `64 up(J,32)` B | 24,576 B |
| `kscale` | `4 up(J,16)` B | `4 up(J,16)` B | unused |

Use core physical addresses, independent of the host buffer location. For the launch aperture `ddr_bytes` (64 B multiple, 16 MiB through 4 GiB), L2 translates `paddr` to `data_buffer + (paddr − 0x1_0000_0000)`. For every used base `a` require `a mod 64 = 0`, `a ≥ 0x1_0000_0000` and `a + span ≤ 0x1_0000_0000 + ddr_bytes`. Zero-extend **before** additions, shifts and rounding, check the mathematical values including `q0+rows`, and compare end-exclusive addresses in 65 bits. Equality at the aperture end is legal. Allocation includes any unrequested padding. Validate only the visible padded prefix of the resident Keys. Software supplies a consistent immutable backing store, resolves page mappings for attention separately, and avoids overlap with writable outputs. Input planes may alias if all interpretations are valid.

<a id="planes"></a>

### Physical packing and transfer order

For index feature `d`, take `z = floor(d/64)`. Byte within half is `floor((d mod 64)/2)`. Even `d` is the low nibble. Add that byte offset to the following relative addresses.

```text
Q(v,z) = 512 floor(v/8)  + 256 z  + 32 (v mod 8)
K(u,z) = 2048 floor(u/32) + 1024 z + 32 (u mod 32)
scale(vector,d) = 4 vector + floor(d/32)
weight(v) = 4 v
```

Values are signed E2M1, scales are UE8M0 bytes (255 invalid) and weights are signed IEEE binary32. Use [two ordered native K64 steps and the specified CSA fused reduction](proposal.md#3-score-and-selection-semantics). `v` is a row within the job or a CSA index head. `u` is a logical token or compressed ID. Index Keys are contiguous in this prepared representation even when **attention** KV is paged. Charge index repacking/cache maintenance for any other producer layout. Size the launch aperture for the actual cache. At 128 Ki, four full MSA streams need `4 × 131072 × (68 + 512) = 304087040` B for index Keys and BF16 K/V alone. One CSA stream with all original vectors and all compressed vectors retained needs `131072 × 1024 + 32768 × (1024+68) = 170000384` B before maps, queries or outputs. E14 fits in the 16 MiB minimum. Both long-context cases require a larger aperture. Setup reads full Q planes in table order and increasing 64 B line order. For each nonempty job, group `i` reads `K(16i,0) + 64a` then `K(16i,1) + 64a` for `a=0..7` within each half, followed by scale offset `64i`. E14 omits the scale line. A final short CSA group still fetches all 16 vectors and one scale line. A 32-Key allocation with only 16 live entries needs only the first eight lines of each half. Mask before checking operands, reducing or ranking. E14 supplies `qs = [126,128,126,128]` and `ks = [127,127,127,127]` internally and uses row 0 of its replicated Q.

As a check, token 17's high half starts at byte `1024 + 17 × 32 = 1568`, in line 24's upper 32 B. Group 1 maps that line to local Key word 8 within slot 1 and takes scale bytes 4..7 of its scale word.

### Result bytes

The destination is at SMEM offset `0xe000 + 0x800 dest`. LSU adds `0x0800_0000`, while MMA and DXA use SMEM offsets directly. Each slot is 2,048 B. Each list entry is a little-endian signed i32 logical ID. Deliver valid IDs first in ascending order and unused entries as `0xffff_ffff`.

| Mode | Written extent | Meaning |
| --- | --- | --- |
| MSA | `128 ceil(rows/2)` B | Row `r` starts at byte `64r`. Keep up to 15 historical blocks by signed maximum, smaller ID on ties, then append block `floor(q0/128)`. Pad each list to 16 words and any extra half-row entirely. |
| CSA | 2,048 B | Keep `min(J,512)` compressed IDs, larger ID on score ties. Pad to 512 words. The local window is separate. |
| E14 | 128 B | First half-row has the higher-scoring block among 0 and 1 (0 wins ties), then ID 2 and padding. At bytes 64, 68, 72 return the three FP32 maximum bit patterns in block order. Bytes 76..127 are zero. |

With `J=0` MSA publishes only block zero per live row and CSA publishes all padding. Both still write the full stated extent and arrive once. Bytes beyond the written extent are stale. No output is written to DDR by the Indexer. The kernel owns attention, conversion, any inversion into CSR and final stores.

### Faults after admission

Inspect [first fault and metadata](rtl_specs/openbpu4_idx_top.md#fault-priority) after drain. A live numeric error aborts the launch with code 8 and address `0x0800_ff80` if it wins arbitration. At `0x068` read the cookie. At `0x06c` read group `[24:9]`, lane `[8:3]` and field `[2:0]`. Use this record only for code 8. Q scale (0), weight (2) and dot (3) identify vector `v`. K scale (1) and reduction (4) identify local Key `t` in group `i`, logical Key `16i+t`. Select the lowest unsigned `(group,lane,field)` among errors detected on the first fault edge of that core. Check live input fields on the issue decision before cancellation, and live intermediate and final results on capture. Prefetch, padding and stalled candidates cannot cause an input fault.

An abort cancels parked warps and suppresses publication on the fault edge. It cannot undo earlier stores. Discard all output from a failed launch, wait for external drain and use a fresh launch. Neither software waiting on the old parity nor retrying in the aborted CTA can recover the job.

<a id="ordering"></a>

## 3. Barrier ordering and lifetimes

Allocate separate barriers for destinations 0 and 1 (e.g. slots 0 and 1), two panel buffers (2 and 3) and native commits (4). Initialize each with `BAR_INIT(s,1)` and track parity starting at zero. A destination number need not equal its slot number. The following check and lock apply **per barrier**. Software protects SMEM rows.

- Export `idx_claimable_o[15:0]`, `bar_parity_o[15:0]` and registered `idx_locked_o[15:0]` from the barrier unit. Claimable means `valid && init==1 && rem==1 && tx_bytes==0`, no reserved commit, no bound DXA lines, no waiter on this slot and no Indexer lock. Require claimable and equal expected parity on admission. The barrier owns a one-hot-or-zero lock vector set by `idx_start_valid`. The active producer holds its 4-bit slot.
- While locked, reject `BAR_INIT`, `EXPECT_TX`, `ARRIVE_EXPECT_TX`, `MMA_COMMIT` and **bound** `DXA_ISSUE_1D` targeting that slot with the ordinary failure status, even if a queue is full or the final ACK is simultaneous. Add the lock check to `bar_can_arrive_o[s]` alongside validity and `remaining > commit_slot_count_i[s]`. Use the lock directly in the router’s bound-DXA check and barrier-local mutation checks. A parked waiter alone makes a slot unclaimable but must still permit native producers. Rejection cannot snapshot, reserve bytes, enqueue work or consume a producer's arrival. Tests and waits remain legal under the baseline rules.
- The last SMEM ACK pulses `idx_arrive_valid` and `idx_arrive_slot[3:0]` without ready. Extend the [barrier aggregator](../../rtl/openbpu4/baseline/openbpu4_barrier_unit.sv) to subtract one additional arrival and zero bytes. Its reservation excludes other mutations. Flip once, reload one arrival and clear the lock. The next native mutation or new probe can first use that release on `e_ack+1`. With immediate service a new probe started then can claim its slot no earlier than `e_ack+10`. Other slots still accept every simultaneous native delivery.
- For an ACK on `e`, a [phase test](../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#phase-wait) on `e` sees old parity, a wait for the old phase on `e` completes without parking, and an earlier waiter wakes. Preserve a wake before a held status transfers. With both required events complete by `max(e,r)` for response edge `r`, resume no earlier than `max(e,r)+1`, subject to writeback. Do not poll in the reference kernel.

Software owns SMEM aliasing. Freeze the descriptor from the pre-submit `FENCE.ASYNC.SMEM` through successful or failed status. Fence prior local DDR stores with [`FENCE.GMEM`](../openbpu4/rtl_specs/cache/openbpu4_l1d_cache.md#fence-gmem) before IDX or DXA reads. An issuing core's fence does not invalidate a peer L1D. Use immutable shared inputs prepared before launch, or an explicit producer join and consumer invalidation before a shared read. Keep all input spans stable through the completion phase. `WAIT_MMA` and `WAIT_DXA` cover only their native engines. The two custom fences do not join an IDX scan. Standard RV64 `FENCE`, `FENCE.I` and atomic serialization include IDX in memory drain. An IDX write grant invalidates local LR reservations even on another row. A final `END_WARP` drains outstanding IDX work before clearing CTA state even when the owner did not wait. Reserve both destination ranges against DXA, TC and unrelated LSU stores. Do not reuse a destination until all readers have finished and all intended waiters have observed the previous generation. A second flip can hide the first from a delayed waiter. Hardware tracks no reader count.

### Single-owner schedule

Warp 0 can issue and consume everything with full-mask commands. Record a phase per slot. Check each status and branch uniformly on failure to an error epilogue that records the failure, fences global writes and ends the CTA without waiting for missing work. `wait` expects status 1. `publish_descriptor` stores every byte then fences. The scan is serialized with the preceding scan, while its consumer can run concurrently.

```text
START_WARP(1)
initialize_barriers()
if jobs != 0:
    publish_descriptor(job[0])
    submit(dest=0, slot=0, expected=phase[0])
for i in range(jobs):
    p = i mod 2
    wait(p, phase[p])
    phase[p] ^= 1
    if i+1 < jobs:
        publish_descriptor(job[i+1])
        submit(dest=1-p, slot=1-p, expected=phase[1-p])
    consume_all_rows(p)
    release_after_last_use(p)
finish_output_stores()
FENCE.GMEM()
END_WARP()
```

```mermaid
sequenceDiagram
    participant W as Warp 0
    participant I as Indexer
    participant B as Barrier
    participant T as DXA and K16
    W->>I: Submit 0
    W->>B: Wait 0
    I->>B: Last row ACK 0
    B-->>W: Wake 0
    W->>I: Submit 1
    par Scan next job
        I->>B: Last row ACK 1
    and Consume list 0
        W->>T: Issue panels and native MMAs
        T->>B: Commit and byte completions
        B-->>W: Native phases ready
    end
    W->>B: Wait 1
    B-->>W: Return after flip
    W->>I: Reuse destination 0
```

With helper warps, initialize a generation flag in disjoint SMEM and fence before `START_WARP`. Publish a fresh generation only after barrier initialization and successful admission. Publish rejection to every reader instead of starting a phase wait on failed admission. Each reader joins the list phase, finishes its loads and signals a separate release barrier using `ARRIVE_EXPECT_TX(s,0)` with the configured reader count. The owner joins release before reusing the slot. Include the owner if it reads. A waiter that parks before admission would itself prevent the claim. Warp ID zero conveys no scheduling priority.

## 4. Common native path

Both comparison arms run the same consumer. The [SIMT core](../../rtl/openbpu4/baseline/openbpu4_simt_core.sv) takes one branch decision from the first active lane. Use uniform loop bounds and control flow. Select lane-dependent values with arithmetic masks or explicitly change `SIMTMASK` for side effects, then restore `0xff` before a warp command. In particular, suppress masked tail stores, keep lane-specific maxima and rank replacement branchless, and broadcast a selected ID before using it in a uniform DXA request. Audit the generated instructions, including compiler-generated branches, register-window clobbers, stack depth and spills. Materialize constants in registers or load them from mapped data. I-RAM has no LSU port. Reserve separate lane-private DDR stacks for full workloads and include their traffic. The reduced [E14 image](verification.md#e14) uses its own SMEM stacks.

Warp 0 owns the attention DXA, MMA and window instructions. The [executable native CSA producer](#44-executable-csa-schedule) distributes its result windows across warps. The [FP schedule](analysis.md#scalar-service) uses one warp with independent register chains. Up to eight FP operations can be outstanding, including pending GPR destinations, across the whole core. Consume a given result only after its writeback. The scoreboard includes FP sources and destinations and reserves the low FPRs against conflicting `LD16` and `ST16`. Preserve these interlocks in both builds. On U250 each divide uses eight input batches. Allow for the shared request slot when interleaving conversion or FMA work with normalization. Flags accumulate for the issuing warp and masked-off lanes do not contribute. FP control/status accesses and `END_WARP` wait for older FP work in that warp.

Use 128 B aligned panels, `elem_log2=0`, byte coordinates aligned to 64 B, `L=bytes/128` in 1..512, `T=extent/64 ≥ 2L` and `off/64 + 2L ≤ T`. Bind one or several disjoint copies to a fresh panel phase. Issue `ARRIVE_EXPECT_TX(s,total_bytes)` once before the batch, then the bound copies. Join on the old phase before reading. Keep a batch below `2^24` bytes and check each status. A rejected copy after an expectation is a kernel failure. Do not park on the unfulfilled phase. For these byte copies encode `DXA_DESC(base, desc | L<<6 | T<<16)` and `DXA_ISSUE_1D(dst | desc<<16 | slot<<19 | 1<<23, off)` with 64-bit unsigned arithmetic. Use `desc=0..7`, a 64 B aligned physical base, a 32-bit burst count `T`, and require the whole described extent inside DDR and `dst+128L ≤ 65536` inside SMEM. The [DXA](../../rtl/openbpu4/baseline/openbpu4_dxa_engine.sv) snapshots a valid descriptor on issue. Its eight-slot FIFO feeds four active jobs, with four 128 B line buffers and eight 64 B tags. It debits one whole transfer after the last acknowledged SMEM write. Never overwrite a live panel or rely on write order between jobs.

Use the [eight-lane MMA encoding](../openbpu4/supported_instructions.md) and [baseline command helper](../../integration/openbpu4/baseline/msa/kernel.cpp). The older [32-lane header](../../integration/openbpu4/include/openbpu4.h) supplies window and word-conversion helpers for E14, but its MMA wrappers use incompatible encodings. For SMEM A, let `cell(rg,col) = (rg<<9) | col` and form the following fields in unsigned 64-bit registers. D starts on a four-column boundary and fits in 512 columns. A and B each start on a 128 B boundary and fit in SMEM.

```text
rs1 = A | (cell(d_rg,d_col) << 24) | (cell(sa_rg,sa_col) << 40)
rs2 = B | (n_code << 16) | (fmt << 18) | (accum << 21) | (cell(sb_rg,sb_col) << 40)
n_code = 1 for N16, 2 for N32
fmt = 0 for BF16 K16, 2 for MXFP4 K64
```

Windows instead take `(rg<<16) | col` in `rs1` and zero in `rs2`. Each native BF16 A row and B column is 16 increasing K elements, two little-endian BF16 per word. Row `r` starts at `A+32r`, column `c` at `B+32c`. Use `a_tmem=0` and zero the scale and TMEM A fields. For each output use `accum=0` first then `1` in increasing reduction order. An admitted command marks D valid on the admission edge. The [dependency tracker](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) protects actual read visibility until ACK. `MMA_COMMIT` snapshots outstanding uncommitted records of the issuing warp. Commit each panel batch, join its phase before recycling that SMEM panel or reusing its D range for a different purpose. An empty snapshot arrives one edge after acceptance. A nonempty [commit](../../rtl/openbpu4/baseline/openbpu4_tc_commit_tracker.sv) covers the pre-edge uncommitted mask minus same-edge completions, excludes new admissions and delivers one edge after the final covered D acknowledgement. A delivering record still occupies its tracker entry until the next edge. The [four-entry MMA queue](../../rtl/openbpu4/baseline/openbpu4_tc_mma_engine.sv) separately reclaims completed records in order. With a full queue and a head completion at `e`, that record retires at `e+1` and capacity first returns at `e+2`. A younger completion can notify its commit while waiting for an older head. A helper warp cannot commit the owner's work.

SMEM byte offset `off` uses bank `(off>>2)&31`, row `off>>7`. TMEM cell `(rg,r,col)` has bank `8 × (col[2] XOR rg[0]) + r`, word `64 rg + floor(col/8)` and cell `col mod 4`. The [fabric](../openbpu4/rtl_specs/tmem/openbpu4_tmem_fabric.md#tmem-layout) gives C, scale, A and window reads decreasing priority, and D precedes window writes. An aligned `LD16` or `ST16` covers four 8 × 4 blocks. Observe [window hazards](../openbpu4/rtl_specs/tmem/openbpu4_tmem_window.md#window-interlock) including pending `f0..f15` and status GPR writes. `ST16` is visible after the final ACK, even if `rd=x0`. Reuse of the TMEM range starts on the following edge. Overlap compute and copies only on distinct live ranges.

#### Register allocation for the attention estimates

For the maximum pass retain eight partial maxima in `f16..f23` while processing each window in `f0..f15`. Collapse them before computing exponentials. For the second pass hold at most 16 logits or weights in the low registers and overwrite four at a time. Use four high FPRs for the polynomial or converted exponents, three for the peak, denominator and scale, and nine for the two split range constants and seven distinct Horner constants. Before conversion use three of the four scratch registers for the cutoff and exponent-argument constants, reloading their bits from GPRs for the next group. Reuse the logit slots for the reduced arguments. Keep four cutoff masks, four exponents, four raw words and three constant words in GPRs, leaving 16 writable GPRs for temporary values, pointers and control. Accumulate the final exponentials in sequence order. In the dimension pass reuse eight high FPRs for running numerators while processing eight normalized dimensions at a time.

This is a possible allocation for the modeled loops. Validate compiler allocation, constant materialization, scratch traffic and spills before comparing timings. Reusing a register after its last read respects the captured request even when backend acceptance is delayed.

### 4.1 M3 MSA attention

Process one query and one KV stream at a time, in ascending selected-block order. Map 16 attention heads to two eight-row groups `h=0,1`, lane `r` owning head `8h+r`. Use D=128, eight 16-feature chunks `k` and four 32-token panels `a`. Within a panel let `z=0,1` choose 16 tokens and `n=0..3` choose 32 output features.

| Storage | Byte address or TMEM columns | Use |
| --- | --- | --- |
| SMEM Q | `256(8h+k)` | 4 KiB, loaded once per query and stream |
| SMEM probability | `0x1000 + 256(8h+2a+z)` | 4 KiB, rebuilt per block |
| SMEM panel `p` | `0x2000 + 8192p`, `p=0,1` | Alternate free panels. QK B adds `1024k`, PV B adds `1024(4z+n)`. |
| SMEM running numerator | `0x6000 + 4(16d+8h+r)` | 8 KiB for `d=0..127`, dimension-major to avoid lane conflicts |
| SMEM scalar scratch | `[0x8000,0x9000)` | Per-head maxima, denominators and temporary scale factors |
| TMEM `rg=h` | `[0,128)` then `[128,256)` | QK D at `32a`, PV D at `128+32n` |

For logical block `b`, K and V use separate contiguous DDR planes, each with panel base `plane + 32768b + 8192a`. The offsets within each match SMEM. The K panel stores 32 columns (tokens) for each `k`. The V panel stores 32 columns (features) for each `(z,n)`. Each copy is 64 DXA lines. Fetch all four K panels, issuing `2 × 8` M8N32K16 per panel. Copy the next panel into the alternate slot while computing. Wait before reusing either. Apply `1/sqrt(128)` in FP32 and exclude future logits before maxima and exponentials. Allocate the full forced block and zero-fill unpublished K and V. Do not count masked entries in the denominator.

Use two passes of 16 aligned windows apiece per block across both groups, first for the maximum `m` and second for `x_t = stable_exp(logit_t−m)` and `s = sum x_t`. Sum **unrounded FP32** in token order per head. Store `BF16(x_t)` for PV, zero for masked entries. Use round-to-nearest-even on BF16 conversion. Store adjacent pairs per lane, then `FENCE.ASYNC.SMEM` before the first PV. Load four V panels and issue `2 × 2 × 4` M8N32K16 each. Accumulate QK in increasing `k` and PV in increasing `2a+z`. Read 16 output windows and form `y = BF16(PV/s)` per dimension. Use the [stable exponential](../../integration/vortex/msa/stable_exp.h) and binary32 RN for scalar work. Preserve its explicit fused steps, undershoot cutoff and gradual underflow in the power-of-two rescaling. Implement lane-dependent exceptional cases by selection. The E14 normal-range shortcut does not cover general logits. Preserve these rounding points in both arms.

Combine blocks in ID order. Initialize the running peak, denominator and numerator from the first block with `M=m, Z=s, Y[d]=s × y[d]`. For each later block use `m' = max(M,m)`, `a = stable_exp(M−m')` and `b = s × stable_exp(m−m')`. Update `Y[d] = a × Y[d] + b × y[d]`, `Z = a × Z + b` and `M = m'`. Round each written multiply, add and divide separately, with no extra contraction. Store `BF16(Y[d]/Z)`. This implements blockwise normalization. The E14 two-block check uses the explicit two-mass formula in the [fixture plan](verification.md#e14) to avoid reassociating its first numerator.

### 4.2 CSA attention

Use separate paged local and compressed BF16 KV pools, width 512, the same vector for K and V. For logical `x` use `physical = 64 × map[floor(x/64)] + (x mod 64)` and `address = base + 1024 × physical` with that pool's map and base. Software validates table bounds, allocation and request isolation. Gather the local original positions `[max(0,q−127),q]` first and then the live global list. Preserve domain and order even if two logical numbers match. Use 16-entry panels. Pad the **combined** stream to a multiple of 16 with zero vectors and masked logits. Never translate padding. A full query has 640 vectors. For a partial final panel, expect only `1024 × live` bytes and issue only those copies. Zero-fill the other slots locally before use.

Process 16 heads at a time, four batches. Use `h=0,1` for the two groups in a batch and `j` for combined panel ordinal. Preload the batch's BF16 Q in `[0,0x4000)` at `256(32h+k)` for `k=0..31`. After QK completes overwrite it with BF16 probabilities at `256(40h+j)` in `[0,0x5000)`. Other storage is disjoint.

| Region | Lifetime and mapping |
| --- | --- |
| `[0x5000,0x9000)`, `[0x9000,0xd000)` | Raw panel ping-pong, 16 separate 1,024 B DXAs to offsets `1024t` per full panel, one physical slot per copy using one `L=8` descriptor per pool. |
| `[0xd000,0xd400)` | Reusable packed B tile. Wait for both head groups to finish before rewriting it. |
| `[0xd400,0xe000)` | Up to 640 pretranslated u32 physical slots (2,560 B) plus 512 B scratch. Derive the pool from ordinal. Reuse addresses across all eight traversals. |
| `[0xe000,0xf000)`, `[0xff80,0x10000)` | Both ID slots and the submission descriptor stay reserved. |
| `[0xf000,0xff80)` | Per-head scalars and loop scratch. Stream page-table entries via L1D. |
| TMEM QK | `rg=2h+floor(j/32)`, `col=16(j mod 32)`. Up to 640 logits/head. |
| TMEM PV | After final logit reads, reuse `rg=h`, `col=32n`, `n=0..15`. |

For QK pack `B+32t+2i` from raw byte `1024t+2(16k+i)`, `i=0..15`. For each `k` issue two M8N16K16, one per `h`. Materialize all logits before overwriting Q. Compute one stable softmax over the live concatenation **and** one FP32 sink logit per head. Use FP32 scale `1/sqrt(512)`, unrounded FP32 exponentials and sums in sequence order with sink last, including the sink in the maximum. Two logit passes suffice by storing unnormalized FP32 exponentials back to their TMEM cells with `ST16` on pass two. Read those cells once more to write BF16 normalized probabilities. Use the same stable exponential and BF16 rounding rules as MSA. The sink has no V. Require finite inputs and a positive normalizer. For the revision 1 matched software control, use this binary32 implementation of base-two LSE `(m + ln(s))/ln(2)` in both arms. Extract the exponent `e` and significand `u` of `s = 2^e u` with `1 ≤ u < 2`. At least one maximum contributes exactly one. Use RN for each arithmetic operation and constant, with only the explicit FMA fused. Report LSE error against an independent dense calculation.

```text
x = (u - 1) / (u + 1)
z = x * x
p = 1/15
for k in [13, 11, 9, 7, 5, 3, 1]:
    p = fma(p, z, 1/k)
ln_s = fma(float(e), RN(ln(2)), (2*x)*p)
lse = (m + ln_s) / RN(ln(2))
```

For PV repeat the same gathers in the same order. Fence all normalized probability stores before their first MMA read. Pack `B+32c+2t` from raw byte `1024t+2(32n+c)`, `c=0..31`. Issue two M8N32K16 for each `n`. Accumulate in panel order, read final windows and store BF16. Each packed B tile in either phase is produced by LSU, fenced, consumed by both groups and released by their commit before the next pack. Raw panels can alternate during this work. For a full next panel, set one 16,384 B expectation. Issue eight copies early, then interleave the other eight with later k or n iterations of the current panel as FIFO slots open. Join once before reading the new panel. Eight queued plus four active cannot accept 16 at once. An early thirteenth issue can block the owner until a copy retires. Include any exposed gaps in the service time. The [model](analysis.md) charges repacking, three logit reads, exponential stores, gathers and synchronization. This BF16 port requires its own output check. The GPU FP8/K32 path has different rounding.

<a id="output"></a>

### Output stores for both consumers

Use separate 64 B aligned output arrays per query and stream or head batch. In a 16-head batch of width `D`, store the BF16 pair for dimensions `2u,2u+1` of head `8h+r` in one u32 at byte `64u + 32h + 4r`. The lower dimension is in bits 15..0. Each eight-lane store touches one 32 B half-line. Emit a run of consecutive `u` for group `h=0` before revisiting those lines for `h=1`. One aligned 16-column output window already supplies eight such pairs. For CSA store eight FP32 LSE values per group at offset `32h + 4r` in a separate line, with the first group before BF16 output and the second after. The [write tracker](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#axi-ordering) blocks a same-line successor through B. Respect stalls even if the L1D accepts a younger instruction. Consumers needing a different order must pay for the conversion. The E14 record has its own fixed layout.

### 4.3 Matched native scoring control

This is the analytical reference schedule. For the running CSA software and its ablations, use [section 4.4](#44-executable-csa-schedule).

For `J=0` synthesize the same empty-history result and skip all index-plane reads. The attention query and local KV are still required. For other jobs use MXFP4 `M8N32K64` on the same Q and Key bytes. Store the eight Q vectors of group `h` in the two A panels at `512h + 256z`. Spread 32 consecutive Keys into the two already packed B panels at `2048a+1024z` relative to a Key buffer. Use `accum=0` for `z=0` and `1` for `z=1`. Tail lanes are safe-zero filled or replicated and ignored. Use unit scale bytes (127) for padding. Send the same real scale bytes to TMEM with aligned `ST16`. Lane `r` writes A scales for vector `8h+r` in columns `128+z` of the group's row group. Lane `r` writes B scales for block-local token `8i+r` (`i=0..15`) in `rg=0`, column `160+16z+i`, low 16 bits per cell. Each 32-Key B tile starts at `sb_col=160+16z+4a`. All D cells are in columns 0..127, disjoint from scale windows.

For MSA set `R=rows` and take `h=0..ceil(R/8)−1` with `rg=h` and four B tiles per block. Stage one 8,704 B block (separate 8,192 B value and 512 B scale transfers) once for **all** row groups. Use two disjoint SMEM buffers starting at `0x2000` and `0x4800`. When the Q scale plane is only 64 B, read it through LSU and initialize the remaining scale cells locally. Use one A-scale window per row group, two shared B-scale windows per block, then `8 ceil(R/8)` commands and as many final `LD16` windows per block. Fold each 16-column window into eight independent partial maxima per lane. Initialize from the first window by comparing columns `i` and `i+8`. Fold the remaining seven windows into those streams, reduce 8 → 4 → 2 → 1, canonicalize zero and keep a lane-local sorted-by-ID list with worst-rank replacement. Reserve `[0x8000,0x9000)` for 32 × 16 rank/ID pairs. Put adjacent rows at adjacent pair addresses for each list position. Score one decode row with the same M8 shape and only one live lane.

For CSA process 128 Keys per block with eight Q groups. Hold 64 Q vectors in the first 4 KiB. Use `rg=h mod 4` and two successive waves of four groups. Reload A scales on reuse and read each wave before overwriting D. Use two B-scale windows per block. Stage 128 × 64 FP32 scores in 32 KiB by reusing `[0x6000,0xe000)`, with **one** Key buffer at `0x2000`. Store `d[head,token]` in token-major order with eight adjacent lanes. Keep weights and A metadata in `[0x1000,0x2000)`. Use `[0x4400,0x5400)` for 512 rank/ID pairs and `[0x5400,0x5c00)` for 256 new ranks. For each token pair use lanes `0..3` and `4..7` respectively. Within each quartet lane `l` accumulates pairs `(8g+2l,8g+2l+1)` for `g=0..7` in the [specified fused order](proposal.md#3-score-and-selection-semantics). Apply `SHFL.BFLY` with `mask=4, c=3` and successive XOR distances 1 and 2, adding each result in binary32. Keep lanes 0 and 4. Interleave four independent token pairs per batch. The four accumulated sums, eight ReLU vectors, two shared weight vectors, four products and four fused terms occupy at most 22 FPRs after the window stores. Use the same reduction order and rounding on both sides. Pad a short last block locally, score full native panels and discard masked lanes. Copy only allocated full 128 B spans, using LSU for a final scale line if necessary.

For native Top-512, merge each consecutive batch of up to 256 live ranks with the retained prefix. Append directly while the combined count fits. Otherwise process eight consecutive ranks per vector in each of eight descending nibble passes. Count only the chosen prefix. Reserve `[0x5c00,0x5e00)` for 16 bins × eight lane-private u32 counters in bin-major order. Lane `r` updates word `8 × bin + r`, avoiding write collisions. Reduce across lanes with XOR shuffles and select the cutoff nibble uniformly. On the final pass count cutoff equals and discard the earliest surplus equals so larger tied IDs survive. Compute lane prefixes for both equals and survivors with `SHFL.UP` at 1, 2 and 4, zeroing the contribution below each distance. Carry totals across vectors, suppress tail lanes and compact survivors in increasing ID order. Read a whole vector before overwriting its retained entries. These controls establish a reproducible comparison schedule. The native sweep must also test better reuse, interleaving and selection.

### 4.4 Executable CSA schedule

The [E12 kernel](../../experiments/level3-rtl/e12-kernel-performance/csa/) uses the same physical index planes, score order and tie rule as IDX. Section 4.3 records the earlier cost model for comparison. The executable native path uses 64-Key blocks and a global cutoff. Both native variants and IDX share one linked [BF16 consumer](../../experiments/level3-rtl/e12-kernel-performance/csa/attention.S) at the same PC. Each row sees only its causal prefix. The fixture reserves whole native panels, including neutral padding up to the next 64 entries. When the resident sequence extends past the current query, native may compute unused finite dots in the last panel. The scorer exports only the live prefix to selection. The reference checks every live score. This full-row kernel supports 512 through 32,768 visible compressed entries.

#### Directly reducing result windows

Exchange the operands of each MXFP4 dot. A holds eight Keys and B holds 32 heads. The original Key plane is already contiguous within a K64 half. Gather Q once per row in 16 disjoint 256 B DXAs to form two 32-head B tiles, each with two K64 halves. Two more copies fetch scales and weights. Both operands still traverse dimensions 0 through 63 first and 64 through 127 second. The second command reads the first result as C. Every Key lane now owns a complete score, so scalar reduction uses neither a 32 KiB dot spill nor a cross-lane shuffle.

| Resource | Placement and ownership |
| --- | --- |
| SMEM Q and weights | Q at `0x4000..0x4fff`, Q scales at `0x1000..0x10ff`, signed FP32 weights at `0x1100..0x11ff` |
| SMEM Key panels | Two 4,352 B buffers at `0x1200` and `0x2300`, each with 4,096 B of values followed by 256 B of scales |
| TMEM D | For Key `j` within block `b` and head `h`, row group `floor(j/8) mod 4`, lane `j mod 8`, column `128(b mod 2) + 64 floor(j/32) + h` |
| TMEM scales | Row group 0. Q uses columns 256–271 and Keys use 272–287 or 288–303. The second half adds eight columns. |
| Register windows | Each worker reads columns 0, 16, 32 and 48 relative to the packet's D base into `f0..f15`. Four partial sums stay in `f16..f19`. Odd then even weights use `f20..f27`. |
| Score workspace | Per hart, 128 KiB of DDR for up to 32,768 FP32 scores. Consecutive lanes store consecutive Keys. A worker fences its writes before the final join. |

Warp 0 owns DXA, scale windows, MMA and commit. Divide the eight packets of eight Keys into contiguous equal runs among one, two or four workers. Each window covers two consecutive head groups. Issue 16 maxima, eight odd multiplies and eight even fused multiply-adds. Add the lower four terms to the four sums, then the upper four. After four windows form `(s0+s1)+(s2+s3)` in binary32. This keeps each chain in the [specified order](proposal.md#3-score-and-selection-semantics) even when different warps finish out of order.

#### Ownership and reuse

At CTA entry the owner writes the row number, fences its SMEM store and initializes slot 12 last. Helpers poll with `PHASE_TEST(12,0)` until the slot is valid and still in phase zero. The count includes every helper, so the phase cannot flip before the last helper starts. A rejected command after startup traps. Each worker signals slot 12 after completing all blocks and its global fence, then ends. Only the owner uses the score and attention scratch after the join. The final warp closes the CTA before the next native row.

| Phase, for `p=b mod 2` | Producer | First allowed reuse |
| --- | --- | --- |
| 2 | All Q copies and their byte acknowledgements | Read Q after joining the initial phase. Keep through the last MMA. |
| `0+p` | Two Key DXAs totaling 4,352 B | Stage the scales and issue from the panel after its phase flips. The next copy into this panel waits for its old MMA commit. |
| `4+p` | Warp 0 commits all 32 MMAs for the block | Each worker joins before any D read. The old input panel can be overwritten even while the workers still read D. |
| `6+p` | One arrival per direct worker after its packet run | Warp 0 joins all readers before the first D overwrite for block `b+2`. The serialized control joins the preceding block before issuing the next. |
| 12 | One arrival per helper | The owner starts Top-512 after the final join. |

The pre-flip parity for each alternating slot is `floor(b/2) mod 2`. A wait for an older generation uses that generation's parity. A fast worker cannot cause an unobserved double flip because the producer needs every release before using that bank again. A pending waiter is never used as permission to reuse D.

```mermaid
sequenceDiagram
    participant P as Warp 0
    participant M as MMA and TMEM
    participant W as Reduction warps
    P->>M: Block 0, D bank 0
    P->>M: Prefetch alternate Key panel
    M-->>W: Commit 0 flips slot 4
    par Independent D ranges
        P->>M: Block 1, D bank 1
    and Reduce bank 0
        W->>M: LD16 packets
        W->>W: ReLU, multiply, fused pairs, ordered sums
        W-->>P: Every worker arrives on slot 6
    end
    P->>M: Block 2 can overwrite bank 0
```

The staged control keeps Q as A and Keys as B. A separate warp reads D and stores two alternating 16 KiB tiles at `0x4000` and `0x8000`. After its SMEM fence it publishes slot `8+p` and releases D on `6+p`. Before overwriting a tile it waits on `10+p` for all reduction workers. The serialized variant waits for this release before releasing D. Workers assign a quartet to each Key, interleave eight pairs of Keys and fold with XOR distances 1 then 2. Slot 12 includes the reader. Both controls use the same final score workspace and selector.

#### Exact software Top-512

For 512 live entries the answer is the identity list. Otherwise convert finite scores to unsigned monotone keys with `0x80000000 ± abs_bits(score)`, using the sign to choose subtraction for negatives and mapping both zeros together. This encoding preserves the same order as the IDX rank mapping. Search descending digits of widths 9, 8, 8 and 7. Each bin contains eight private lane counters. A vector count uses independent banks, then XOR shuffles sum the lanes for a uniform cutoff. If the cumulative count above and including the chosen prefix is exactly 512, stop refining immediately.

Read score tiles of up to 8,192 entries through DXA into the first 32 KiB of SMEM. Cache converted keys when the entire row fits. Initially the histogram starts at `0x8000`. When the prefix retains at most 3,072 candidates and no more than half the input, compact keys and original IDs once into `[0x8000,0xb000)` and `[0xb000,0xe000)`. Subsequent histograms move to offset zero. The rescan control skips this step. Mask the last vector's padding below every finite key. At the final cutoff discard the earliest surplus equals, then use lane prefixes and masked stores to publish the retained IDs in ascending order. The result at `0xe000` uses the same format as an IDX list.

#### Shared attention and IDX lookahead

IDX uses barriers 14/15 and alternating result slots. After the current publication, the pipelined control submits the next descriptor before consuming the current list. The serialized control delays that submission until the consumer returns. The owner may reuse the final descriptor word for the current row number only after the snapshot response. Every later submit overwrites all 128 bytes including reserved zeros. The consumer never touches the alternate list or the snapshot region. During native execution the same row word survives the selector and consumer.

Both arms copy the selected IDs to a diagnostic DDR region and execute section 4.2. QK preloads eight doublewords per lane into the register file while both MMAs use the current packed B tile. The next tile's stores wait for the commit phase. PV reads packed pairs and staggers the two lane quartets by eight tokens before the halfword transpose. The kernel fences each completed packed tile before its first consumer. No stack, spills to an implicit memory region, new arithmetic or modified RTL service is assumed.
