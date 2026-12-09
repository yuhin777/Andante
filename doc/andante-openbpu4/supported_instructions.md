# Andante-OpenBPU4 instruction and programming model

This extension adds one asynchronous operation to the [OpenBPU4 ISA](../openbpu4/supported_instructions.md). All existing operand layouts, shuffle behavior, warp width, scoreboards, fences and error handling remain in force except for the specified Indexer barrier exclusion. The [architecture](proposal.md) defines results, execution and fault behavior. `ENABLE_IDX=0` is the baseline build (see the [ENABLE_IDX integration delta](rtl_specs/openbpu4_idx_top.md#enable-idx-delta)). Use separate target binaries and a host image capability bit for revision 1. No software emulation of an unknown opcode is implied.

<a id="submit"></a>

## 1. Submission

| Field | Value |
| --- | --- |
| Instruction | `IDX_SUBMIT rd, rs1, rs2`, R type, `.insn r 0x5b, 0, 3, rd, rs1, rs2` |
| Decode | `opcode=0x5b`, `funct7=3`, `funct3=0` |
| `rs1` | 64-bit **physical** address `0x0800_ff80` of the core-local descriptor |
| `rs2` | `[3:0]` completion slot, `[4]` destination 0/1, `[5]` expected pre-flip parity, `[63:6]=0` |
| `rd` | 0 on admission, `0x0000_0000_ffff_ffff` on rejection, all eight lanes. `x0` suppresses only the write. |

The SIMT decoder checks the full opcode and function before routing. Keep `funct7=2` in the shuffle path. Unknown encodings, including this instruction on a disabled target and other `funct3` values for function 3, trap as illegal instructions. On the extended internal path replace `funct7_bit` with `instr[26:25]` in [`custom2_req_t`](../openbpu4/rtl_specs/top/openbpu4_cmd_router.md#router-types), making 148 bits. Do not alias unknown upper bits. The synchronous response stays 42 bits, `{wid:3, rd:5, is_async_win:1, park_warp:1, status:32}`, both flags zero. The issuing warp settles earlier conflicting writes and cannot issue younger instructions from presentation through response transfer, even with `rd=x0`.

### Router transaction

1. Capture through the usual per-warp request register. A mask other than `0xff` (including zero), a nonuniform operand, wrong address or nonzero reserved bits is eligible for immediate rejection even if the probe or Indexer is busy. This path never reads SMEM.
2. A statically legal request needs the idle producer and the sole probe context. When selected by router round robin, latch `{wid:3, rd:5, slot:4, dest:1, parity:1}` (`14` bits) into the router probe register, pulse `idx_probe_req` to [openbpu4_idx_ctrl](rtl_specs/openbpu4_idx_ctrl.md#probe-validation) and consume `req_q[w]` once. With `ENABLE_IDX=1` deassert `req[w].ready` while `req_q[w]` is valid, while `w` owns the active probe, while `rsp_hold_q[w]` is valid or during `cta_closing_q`. With `ENABLE_IDX=0` the baseline can still buffer a native request behind a held response. Both builds prevent reselection until that response transfers. Advance the main round-robin cursor past the chosen warp on probe start and again on the final decision. Only the validation-complete probe re-enters arbitration. Block its warp from reselection meanwhile. `openbpu4_idx_ctrl` requests SMEM row 511 until granted and captures the immutable `1,024`-bit snapshot locally on `g+1`. A pending or stalled probe leaves other warps eligible. Do not claim a barrier yet.
3. `openbpu4_idx_ctrl` checks the snapshot with widened arithmetic (for example one plane per edge) and holds `{idx_probe_done, idx_probe_ok}` (`2` bits) until the original warp wins the same main round robin again. It is eligible even on validation failure. On this **final decision edge** the router rechecks `idx_probe_ok` and all dynamic barrier conditions against pre-edge state using its retained `14`-bit probe fields. The router selects at most one final decision, other dispatch or probe start per edge. A barrier mutation by a sibling during the probe therefore takes effect before this check. No other submission can take the producer meanwhile.
4. On success pulse `idx_start` with `{wid:3, slot:4, dest:1, parity:1}` (`9` bits) so `openbpu4_idx_ctrl` promotes its local `1,024`-bit probe snapshot to the active job, `openbpu4_barrier_unit` locks `slot` and the scan starts exactly once; on rejection pulse `1`-bit `idx_probe_abort` to discard the probe snapshot. Release the probe on either decision independently of response transfer. Only the descriptor read may have occurred on a late rejection. No scan, DDR traffic, writes, arrival, lock or cluster fault result from rejection. Present `{wid, rd, 1'b0, 1'b0, status}` independently of WBU ready. The per-warp held response contains the complete immutable decision. A stall cannot repeat the submission, delay publication or lose a wake.

A software error path must inspect status before waiting. A rejected submission creates no future completion. Do not infer admission from a snapshot read or from a sibling's phase observation.

## 2. Descriptor and result ABI

One 128 B little-endian structure occupies `[0xff80,0x10000)` in SMEM offsets relative to `0x0800_0000`. Integer fields are unsigned unless specified. Fill reserved bytes with zero. Structure validation is part of the final decision.

| Byte | Type | Field | Rule |
| ---: | --- | --- | --- |
| 0 | u16 | `version` | 1 |
| 2 | u8 | `mode` | 0 MSA, 1 CSA, 2 E14 diagnostic MSA |
| 3 | u8 | `rows` | MSA 1..32, otherwise 1 |
| 4 | u32 | `q0` | First original position, `q0+rows ≤ 524288`. MSA first and last positions must have the same `floor(q/128)`. E14 requires 383. |
| 8 | u32 | `C` | CSA compressed capacity in entries, 0..131072. Zero for both MSA modes. |
| 12 | u32 | `cookie` | Software trace ID, echoed in debug state only. No uniqueness or lifetime function. |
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

For every used base `a` require `a mod 64 = 0`, `a ≥ 0x1_0000_0000` and `a + span ≤ 0x1_0000_0000 + ddr_bytes`. Zero-extend **before** additions, shifts and rounding, check the mathematical values including `q0+rows`, and compare end-exclusive addresses in 65 bits. Equality at the aperture end is legal. Allocation includes any unrequested padding. Validate only the visible padded prefix of the resident Keys. Software supplies a consistent immutable backing store, resolves page mappings for attention separately, and avoids overlap with writable outputs. Input planes may alias if all interpretations are valid.

<a id="planes"></a>

### Physical packing and transfer order

For index feature `d`, take `z = floor(d/64)`. Byte within half is `floor((d mod 64)/2)`. Even `d` is the low nibble. Add that byte offset to the following relative addresses.

```text
Q(v,z) = 512 floor(v/8)  + 256 z  + 32 (v mod 8)
K(u,z) = 2048 floor(u/32) + 1024 z + 32 (u mod 32)
scale(vector,d) = 4 vector + floor(d/32)
weight(v) = 4 v
```

`v` is a row within the job or a CSA index head. `u` is a logical token or compressed ID. Index Keys are contiguous in this prepared representation even when **attention** KV is paged. Charge index repacking/cache maintenance for any other producer layout. Size the launch aperture for the actual cache. At 128 Ki, four full MSA streams need `4 × 131072 × (68 + 512) = 304087040` B for index Keys and BF16 K/V alone. One CSA stream with all original vectors and all compressed vectors retained needs `131072 × 1024 + 32768 × (1024+68) = 170000384` B before maps, queries or outputs. E14 fits in the 16 MiB minimum. Both long-context cases require a larger aperture. Setup reads full Q planes in table order and increasing 64 B line order. Each group `i` reads `K(16i,0) + 64a` then `K(16i,1) + 64a` for `a=0..7` within each half, followed by scale offset `64i`. A final short group still fetches all 16 vectors and one scale line. A 32-Key allocation with only 16 live entries needs only the first eight lines of each half. Mask before checking operands, reducing or ranking. E14 supplies `qs = [126,128,126,128]` and `ks = [127,127,127,127]` internally and uses row 0 of its replicated Q.

As a check, token 17's high half starts at byte `1024 + 17 × 32 = 1568`, in line 24's upper 32 B. Group 1 maps that line to local Key word 8 within slot 1 and takes scale bytes 4..7 of its scale word.

### Result bytes

The destination base is `0xe000 + 0x800 dest` in SMEM. Each slot is 2,048 B. A word is a little-endian signed i32 logical ID. Deliver valid IDs first in ascending order and unused entries as `0xffff_ffff`.

| Mode | Written extent | Meaning |
| --- | --- | --- |
| MSA | `128 ceil(rows/2)` B | Row `r` has 16 words from byte `64r` including the forced block. An extra half-row is all padding. |
| CSA | 2,048 B | 512 words. Never place the local window in this list. |
| E14 | 128 B | First half-row has two IDs followed by padding. At bytes 64, 68, 72 return the three FP32 maximum bit patterns in block order. Bytes 76..127 are zero. |

Bytes beyond the written extent are stale. No output is written to DDR by the Indexer. The kernel owns attention, conversion, any inversion into CSR and final stores.

<a id="ordering"></a>

## 3. Barrier ordering and lifetimes

Allocate separate barriers for destinations 0 and 1 (e.g. slots 0 and 1), two panel buffers (2 and 3) and native commits (4). Initialize each with `BAR_INIT(s,1)` and track parity starting at zero. A destination number need not equal its slot number. The following check and lock apply **per barrier**. Software protects SMEM rows.

- Export `idx_claimable[15:0]`, `parity[15:0]` and the registered `idx_locked[15:0]` from the barrier unit. Claimable means `valid && init==1 && rem==1 && tx_bytes==0`, no reserved commit, no bound DXA lines, no waiter on this slot and no Indexer lock. Require claimable and equal expected parity on admission. The barrier owns a one-hot-or-zero lock vector set by `idx_start`. The active producer holds its 4-bit slot.
- While locked, reject `BAR_INIT`, `EXPECT_TX`, `ARRIVE_EXPECT_TX`, `MMA_COMMIT` and **bound** `DXA_ISSUE_1D` targeting that slot with the ordinary failure status, even if a queue is full or the final ACK is simultaneous. Set `bar_can_arrive[s] = valid[s] && rem[s] > commit_count[s] && !idx_locked[s]` per slot and use the lock directly in the router’s bound-DXA Step 3 and barrier-local mutation legality. A parked waiter alone makes a slot unclaimable but must still permit native producers. Rejection cannot snapshot, reserve bytes, enqueue work or consume a producer's arrival. Tests and waits remain legal under the baseline rules.
- The last SMEM ACK pulses `idx_arrive_valid` and `idx_arrive_slot[3:0]` without ready. The [aggregator](../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#same-edge-aggregation) subtracts exactly one additional arrival, zero bytes. Its reservation excludes other mutations. Flip once, reload one arrival and clear the lock. Other slots still accept every simultaneous native delivery.
- For an ACK on `e`, a [phase test](../openbpu4/rtl_specs/barrier/openbpu4_barrier_unit.md#phase-wait) on `e` sees old parity, a wait for the old phase on `e` completes without parking, and an earlier waiter wakes. Preserve a wake before a held status transfers. With both required events complete by `max(e,r)` for response edge `r`, resume no earlier than `max(e,r)+1`, subject to writeback. Do not poll in the reference kernel.

Software owns SMEM aliasing. Freeze the descriptor from the pre-submit `FENCE.ASYNC.SMEM` through successful or failed status. Fence prior local DDR stores with [`FENCE.GMEM`](../openbpu4/rtl_specs/cache/openbpu4_l1d_cache.md#fence-gmem) before IDX or DXA reads. An issuing core's fence does not invalidate a peer L1D. Use immutable shared inputs prepared before launch, or an explicit producer join and consumer invalidation before a shared read. Reserve both destination ranges against DXA, TC and unrelated LSU stores. Do not reuse a destination until all readers have finished and all intended waiters have observed the previous generation. A second flip can hide the first from a delayed waiter. Hardware tracks no reader count.

### Single-owner schedule

Warp 0 can issue and consume everything with full-mask commands. Record a phase per slot. All helper calls below check status, a failed operation branches to the error epilogue without waiting for missing work. `wait` expects status 1. `publish_descriptor` stores every byte then fences. The scan is serialized with the preceding scan, while its consumer can run concurrently.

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

With helper warps, publish a separate start handshake after initialization and admission. Each reader joins the list phase, finishes its loads and signals a separate release barrier using `ARRIVE_EXPECT_TX(s,0)` with the configured reader count. The owner joins release before reusing the slot. Include the owner if it reads. Avoid initialization races by starting helpers on a software flag initialized before use, or use the one-warp schedule. Never rely on a warp running first merely because its ID is zero.

## 4. Common native path

Both comparison arms run the same consumer. Warp 0 owns its DXA, MMA and window instructions. Use 128 B aligned panels, `elem_log2=0`, byte coordinates aligned to 64 B, `L=bytes/128` in 1..512, `T=extent/64 ≥ 2L` and `off/64 + 2L ≤ T`. Bind one or several disjoint copies to a fresh panel phase. Issue `ARRIVE_EXPECT_TX(s,total_bytes)` once before the batch, then the bound copies. Join on the old phase before reading. Keep a batch below `2^24` bytes and check each status. A rejected copy after an expectation is a kernel failure. Do not park on the unfulfilled phase. The [DXA](../openbpu4/rtl_specs/dxa/openbpu4_dxa_engine.md#burst-assembly) snapshots a valid descriptor on issue. Its eight-slot FIFO feeds four active jobs, with four 128 B line buffers and eight 64 B tags. It debits one whole transfer after the last acknowledged SMEM write. Never overwrite a live panel or rely on write order between jobs.

Each native BF16 A row and B column is 16 increasing K elements, two little-endian BF16 per word. Row `r` starts at `A+32r`, column `c` at `B+32c`. Use `a_tmem=0` and zero the scale and TMEM A fields. For each output use `accum=0` first then `1` in increasing reduction order. A legal command marks D valid immediately. The [dependency tracker](../openbpu4/rtl_specs/tensor_core/openbpu4_tc_mma_engine.md#dep-tracker) protects actual read visibility until ACK. `MMA_COMMIT` snapshots outstanding uncommitted records of the issuing warp. Commit each panel batch, join its phase before recycling that SMEM panel or reusing its D range for a different purpose. An empty snapshot can arrive one edge after acceptance. Multiple already completed commands need no record retention. A helper warp cannot commit the owner's work.

SMEM word `off` uses bank `(off>>2)&31`, row `off>>7`. TMEM cell `(rg,r,col)` has bank `8 × (col[2] XOR rg[0]) + r`, word `64 rg + floor(col/8)` and cell `col mod 4`. The [fabric](../openbpu4/rtl_specs/tmem/openbpu4_tmem_fabric.md#tmem-layout) gives C, scale, A and window reads decreasing priority, and D precedes window writes. An aligned `LD16` or `ST16` covers four 8 × 4 blocks. Observe [window hazards](../openbpu4/rtl_specs/tmem/openbpu4_tmem_window.md#window-interlock) including pending `f0..f15` and status GPR writes. `ST16` is visible after the final ACK, even if `rd=x0`. Reuse of the TMEM range starts on the following edge. Overlap compute and copies only on distinct live ranges.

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

Use two passes of 16 aligned windows apiece per block across both groups, first for the maximum `m` and second for `x_t = stable_exp(logit_t−m)` and `s = sum x_t`. Sum **unrounded FP32** in token order per head. Store `BF16(x_t)` for PV, zero for masked entries. Use round-to-nearest-even on BF16 conversion. Store adjacent pairs per lane, then `FENCE.ASYNC.SMEM` before the first PV. Load four V panels and issue `2 × 2 × 4` M8N32K16 each. Read 16 output windows and form `y = BF16(PV/s)` per dimension. Use the [stable exponential](../../integration/vortex/msa/stable_exp.h) and binary32 RN for scalar work. Preserve these rounding points in both arms.

Combine blocks in ID order. Initialize the running peak, denominator and numerator from the first block with `M=m, Z=s, Y[d]=s × y[d]`. For each later block use `m' = max(M,m)`, `a = stable_exp(M−m')` and `b = s × stable_exp(m−m')`. Update `Y[d] = a × Y[d] + b × y[d]`, `Z = a × Z + b` and `M = m'`. Round each written multiply, add and divide separately, with no extra contraction. Store `BF16(Y[d]/Z)`. This implements blockwise normalization. The E14 two-block check uses the explicit two-mass formula in the [fixture plan](verification.md#e14) to avoid reassociating its first numerator.

### 4.2 CSA attention

Use separate paged local and compressed BF16 KV pools, width 512, the same vector for K and V. For logical `x` use `physical = 64 × map[floor(x/64)] + (x mod 64)` and `address = base + 1024 × physical` with that pool's map and base. Software validates table bounds, allocation and request isolation. Gather the local original positions `[max(0,q−127),q]` first and then the live global list. Preserve domain and order even if two logical numbers match. Use 16-entry panels. Pad the **combined** stream to a multiple of 16 with zero vectors and masked logits. Never translate padding. A full query has 640 vectors.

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

For QK pack `B+32t+2i` from raw byte `1024t+2(16k+i)`, `i=0..15`. For each `k` issue two M8N16K16, one per `h`. Materialize all logits before overwriting Q. Compute one stable softmax over the live concatenation **and** one FP32 sink logit per head. Use FP32 scale `1/sqrt(512)`, unrounded FP32 exponentials and sums in sequence order with sink last, including the sink in the maximum. Two logit passes suffice by storing unnormalized FP32 exponentials back to their TMEM cells with `ST16` on pass two. Read those cells once more to write BF16 normalized probabilities. The sink has no V. Report base-two LSE `(m + ln(s))/ln(2)` using the same scalar routine in both arms. Record its implementation and rounding. Require finite inputs and a positive normalizer.

For PV repeat the same gathers in the same order. Pack `B+32c+2t` from raw byte `1024t+2(32n+c)`, `c=0..31`. Issue two M8N32K16 for each `n`. Accumulate in panel order, read final windows and store BF16. Each packed B tile in either phase is produced by LSU, fenced, consumed by both groups and released by their commit before the next pack. Raw panels can alternate during this work. For a full next panel, set one 16,384 B expectation. Issue eight copies early, then interleave the other eight with later k or n iterations of the current panel as FIFO slots open. Join once before reading the new panel. Eight queued plus four active cannot accept 16 at once. An early thirteenth issue can block the owner until a copy retires. Include any exposed gaps in the service time. The [model](analysis.md) charges repacking, three logit reads, exponential stores, gathers and synchronization. This BF16 port requires its own output check. The GPU FP8/K32 path has different rounding.

<a id="output"></a>

### Output stores for both consumers

Use separate 64 B aligned output arrays per query and stream or head batch. In a 16-head batch of width `D`, store the BF16 pair for dimensions `2u,2u+1` of head `8h+r` in one u32 at byte `64u + 32h + 4r`. The lower dimension is in bits 15..0. Each eight-lane store touches one 32 B half-line. Emit a run of consecutive `u` for group `h=0` before revisiting those lines for `h=1`. One aligned 16-column output window already supplies eight such pairs. For CSA store eight FP32 LSE values per group at offset `32h + 4r` in a separate line, with the first group before BF16 output and the second after. The [write tracker](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#axi-ordering) blocks a same-line successor through B. Respect stalls even if the L1D accepts a younger instruction. Consumers needing a different order must pay for the conversion. The E14 record has its own fixed layout.

### 4.3 Matched native scoring control

Use MXFP4 `M8N32K64` on the same Q and Key bytes. Store the eight Q vectors of group `h` in the two A panels at `512h + 256z`. Spread 32 consecutive Keys into the two already packed B panels at `2048a+1024z` relative to a Key buffer. Use `accum=0` for `z=0` and `1` for `z=1`. Tail lanes are safe-zero filled or replicated and ignored. Provide zero or unit metadata for padding. Send the same real scale bytes to TMEM with aligned `ST16`. Lane `r` writes A scales for vector `8h+r` in columns `128+z` of the group's row group. Lane `r` writes B scales for token `8i+r` in `rg=0`, column `160+16z+i`, low 16 bits per cell. Each 32-Key B tile starts at `sb_col=160+16z+4a`. All D cells are in columns 0..127, disjoint from scale windows.

For MSA take `h=0..ceil(R/8)−1` with `rg=h` and four B tiles per block. Stage one 8,704 B block (8,192 B values plus 512 B scales) once for **all** row groups. Use two disjoint SMEM buffers starting at `0x2000` and `0x4800`. When the Q scale plane is only 64 B, read it through LSU and initialize the remaining scale cells locally. Use one A-scale window per row group, two shared B-scale windows per block, then `8 ceil(R/8)` commands and as many final `LD16` windows per block. Keep maxima per lane, use a lane-local sorted-by-ID list with worst-rank replacement, and put the final IDs in the same result layout. Reserve `[0x8000,0x9000)` for 32 × 16 rank/ID pairs. Score one decode row with the same M8 shape and only one live lane.

For CSA process 128 Keys per block with eight Q groups. Hold 64 Q vectors in the first 4 KiB. Use `rg=h mod 4`, two successive waves of four groups, reload A scales on reuse and read each wave before overwriting D. Use two B-scale windows per block. Stage 128 × 64 FP32 scores in 32 KiB by reusing `[0x6000,0xe000)`, with **one** Key buffer at `0x2000`. Store `d[head,token]` in token-major order with eight adjacent lanes. Keep weights and A metadata in `[0x1000,0x2000)`. Use `[0x4400,0x5400)` for 512 rank/ID pairs and `[0x5400,0x5c00)` for 256 new ranks. Apply the defined reduction across four shuffle lanes per token and the same radix cutoff/ID compaction in software. Pad a short last block locally, score full native panels and discard masked lanes. Copy only allocated full 128 B spans, using LSU for a final scale line if necessary. These controls establish a reproducible comparison schedule. The native sweep must also test better reuse and interleaving.
