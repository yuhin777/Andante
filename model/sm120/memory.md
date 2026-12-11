# Global memory path

This extends the [execution plan and event engine](engine.md) with global loads, stores and asynchronous copies (`cp_async`), affine and gathered address generation, per-instruction sector coalescing, an SM request port, a sectored L2 and DRAM channels. It is the **sole owner** of global memory time and traffic. No other component adds a bandwidth delay, hit fraction or gather multiplier. All times are integer core cycles unless a field says otherwise. Every quantity below is a model parameter from the [board profile](engine.md#board-profile). Until probes constrain them, the address hash, queue depths, transport latencies and replacement policy are assumptions.

Loads with `cache = "cg"` (the only mode in `v3`/`v4`) and `cp_async` bypass L1, as with `ld.global.cg` and TMA bulk copies. In `v5` with `profile.v4`, `load` with `cache = "ca"` uses an optional per-SM sectored L1D cache sharing SRAM capacity with resident CTA shared memory. Partial-sector stores follow the byte-mask rule in [L2 and DRAM](#l2-and-dram) and write-invalidate matching sectors in the issuing SM's L1D. The L1D and L2 start empty, and no final flush is added.

```mermaid
flowchart LR
  W[Warp memory op] --> C[Coalescer: 32-byte sectors]
  C --> Q[SM request port]
  Q --> L[L2 partition: lookup, sets, MSHRs]
  L --> D[DRAM channel]
  D --> L
  L --> R[Return to SM]
```

## Plan additions

A plan may hold `"buffers"`, an object from buffer ID to `{"base": int, "bytes": int}`. `base` is a byte address aligned to 256, `bytes >= 1`, `base + bytes <= 2^47`, and buffers must not overlap. The bases are the plan's record of virtual placement. The model assumes that relative aliasing between buffers is preserved and makes no claim about physical placement.

| `op` | Keys | Meaning |
|---|---|---|
| `load` | `unit`, `buffer`, `bytes`, `lanes`, `address`, `after`, `token` (and required `cache` in `v5`) | One warp-wide global load. It issues one group on `unit` like an `issue` op with `n = 1`. In `v5`, `cache` is required and must be `"cg"` (L1-bypass, implicit in `v3`/`v4`) or `"ca"` (per-SM sectored L1D; requires `profile.v4` with `l1_smem_total_bytes > 0`); `cache` is rejected in `v3`/`v4` and on `store`/`cp_async`. L1-bypass and L1-miss sectors enter the SM request port. Its token, or an implicit token if `token` is null, becomes visible when the last sector has returned (or at `now + unit.latency` when `active_lanes == 0`). CTA retirement waits for every load. |
| `store` | `unit`, `buffer`, `bytes`, `lanes`, `address`, `after`, `token` | One warp-wide global store. Its token, or an implicit token if `token` is null, becomes visible when the last sector has been acknowledged (or at `now + unit.latency` when `active_lanes == 0`). CTA retirement waits for every store. |
| `cp_async` | `unit`, `buffer`, `bytes`, `lanes`, `address`, `slot`, `after`, `token` | (`v4`/`v5` only) One asynchronous global-to-panel read bound to CTA panel `(slot, warp.slot_write_gen[slot])`. Fails loudly if `after` is satisfied while the slot is not at the warp's write generation, `now < slot.free_at`, or commit is already scheduled. Issues one group on `unit`. If `token` is non-null, command acceptance releases `token` at `now + unit.latency`. Its sectors enter the SM request port as read requests (`load_sectors`); when the last sector returns (or at `now + unit.latency` when `active_lanes == 0`), it decrements `cta.pending_async_ops` and, if the slot is still at the recorded generation, updates `slot.pending_copies` and `slot.data_ready`. CTA retirement waits until `cta.pending_async_ops == 0`. |

- Per-lane mode (`load`, `store` and `cp_async`): `bytes` is 1, 2, 4, 8 or 16, alignment is `bytes`, and `lanes` is an integer in `1..32` or (in `v4`/`v5`) an `IndexSpec` (`dtype == "int32"`, `lane == 0`) whose runtime value must be in `0..32`.
- Bulk mode (`cp_async` only, `v4`/`v5`): `bytes` is a multiple of 32 in `32..1024`, alignment is 32, and `lanes` is static `1` or an `IndexSpec` (`dtype == "int32"`, `lane == 0`) whose runtime value must be `0` or `1`. Because a 32-byte aligned span of at most 1,024 bytes covers at most 32 sectors, every legal op fits within `sm_queue_sectors >= 32`.
- Active lanes are `0 .. min(lanes_val, threads_in_warp) - 1`, so the last warp of a CTA whose `threads` is not a multiple of 32 has fewer active lanes, and dynamic `lanes_val == 0` issues `1` group on `unit` with `0` sectors and `0` useful bytes.
- `address` has keys `offset`, `cta`, `warp`, `lane`, `loop` (and in `v4`/`v5` required `"gather": null | {"div": int, "mul_q": int, "mul_r": int, "index": IndexSpec}`). `loop` lists one coefficient per enclosing loop, outermost first. Lane `l` of warp `w` of CTA `c` accesses `[a, a + bytes)` with:
  - `a = base + offset + cta * c + warp * w + lane * l + sum(loop[k] * i_k) + g`, where `g = 0` when `gather` is absent/null, and `g = floor(val / div) * mul_q + (val % div) * mul_r` when `gather` is present (`val = int64(array[idx])`, `div in [1, 2^47]`, `mul_q in [0, 2^47]`, `mul_r in [0, 2^47]`).
  - Affine coefficients and `offset` may be negative and may reach `2^47` in magnitude.
- The validator requires `offset`, every affine coefficient, and (if `gather` is present) `mul_q` and `mul_r` to be multiples of the op's alignment (`bytes` in per-lane mode, `32` in bulk mode).
- For every statically reachable op (no enclosing loop has static `max_count == 0`, and `max_lanes > 0`), the validator checks that every access stays inside `[0, buffer.bytes)` through the affine minimum and maximum over:
  - `c` in `[0, max ctas of any grid using the template - 1]`;
  - `w` over the warp indices of the op's role;
  - `l` in `[0, max_lanes - 1]` (where `max_lanes` is `lanes` if static, or `min(max_allowed, max(0, lanes_array.max_val))` if dynamic);
  - `i_k` in `[0, max_count_k - 1]`;
  - and when `gather` is present and `gather_array.max_val >= 0`, adds `g_max = max(f(V), f((V // div) * div - 1) if V >= div else 0)` where `V = gather_array.max_val` and `f(v) = (v // div) * mul_q + (v % div) * mul_r`.
- At runtime, every executed gather lane checks `0 <= idx < array.numel`, `val >= 0`, and `base <= a` with `a + bytes <= base + buffer.bytes`; any violation exits with error.
- Lowered readers repeat all static checks visible in the lowered form: buffers aligned, non-overlapping and in range; `bytes`, `lanes`, `gather` and `depth` legal; alignment; `IndexSpec` bounds; and buffer bounds. Buffer and array IDs are stripped, so readers cannot check ID order.

## Profile additions

| Entry | Unit | Meaning |
|---|---|---|
| `l2_mhz` | `MHz` | L2 clock, 100 to 5,000 |
| `dram_mhz` | `MHz` | Reported DRAM data clock, at least 1, used only to document `dram_service_q16` |
| `l2_partitions`, `l2_sets` | `count` | Powers of two |
| `l2_ways` | `count` | 1 to 31 |
| `l2_mshrs` | `count` | Outstanding read misses per partition, 1 to 1,024 |
| `l2_merge_limit` | `count` | Readers one MSHR may serve |
| `l2_lookup_queue` | `count` | Lookups a partition may hold before rejecting |
| `l2_hash` | `policy` | `linear` or `xor7` |
| `dram_channels` | `count` | DRAM channels |
| `rop_cycles` | `cycles` | Core cycles from SM port acceptance to L2 arrival |
| `return_cycles` | `cycles` | Core cycles from L2 response to the SM for loads and store acknowledgments |
| `dram_latency_q16` | `q16_cycles` | Fixed DRAM access latency in units of 1/65,536 core cycle |
| `dram_service_q16` | `q16_cycles` | Channel occupancy per 32-byte sector in units of 1/65,536 core cycle |
| `sm_sector_q16` | `q16_cycles` | SM request port interval per submitted 32-byte sector in units of 1/65,536 core cycle, at least 1 |
| `sm_line_q16` | `q16_cycles` | Extra SM request port interval for the first sector of each distinct 128-byte cache line in a memory op, in units of 1/65,536 core cycle |
| `sm_queue_sectors` | `count` | Sector capacity of the SM request port, at least 32 so that any single instruction fits |
| `l2_writeback_entries` | `count` | Dirty sectors a partition can hold in flight to DRAM after eviction, at least 4 so that any single line fits |
| `dram_banks` | `count` | Banks per DRAM channel |
| `dram_row_bytes` | `bytes` | DRAM row size, a power of two that is at least 128 |
| `dram_row_miss_q16` | `q16_cycles` | Extra channel occupancy when a transfer opens a different row in its bank |
| `dram_row_window` | `count` | Recently queued rows tracked per DRAM channel for FR-FCFS row-hit batching, 0 to 1,024. `0` disables batching (strict FIFO open-row per bank). |
| `l1_smem_total_bytes` | `bytes` | (`profile.v4`) Unified per-SM L1D + shared-memory SRAM pool, `>= 0` (`0` disables L1D) |
| `l1_sets` | `count` | (`profile.v4`) L1D sets per SM, power of two in `1..1,024` |
| `l1_ways` | `count` | (`profile.v4`) Maximum L1D ways per set, `1..32` |
| `l1_hit_cycles` | `cycles` | (`profile.v4`) L1D hit return latency in core cycles, `>= 1` |

All memory entries are integers except `l2_hash`. Counts are at least 1 except `dram_row_window` (0 to 1,024), and latencies and q16 values are at least 0 except `sm_sector_q16` (at least 1). `xor7` requires 128 partitions and 256 sets.

While an SM request port holds sectors, the engine never jumps past `max(now + 1, retry_cycle, floor(next_q / 65536))`, which that port contributes as an event. The engine jumps to the earliest event of any kind.

## Coalescing

When a `load`, `store` or `cp_async` is granted in cycle `t`, the engine computes the byte span `[a, a + bytes)` of every active lane (if `active_lanes == 0`, zero sectors are produced). It merges the spans into distinct aligned 32-byte sectors with byte masks (full `0xFFFFFFFF` masks for bulk 32-byte aligned `cp_async` spans), in ascending address order. Each distinct sector is requested once per instruction, so an access sequence A, B, A over two sectors in one instruction produces two requests. A later instruction that touches A again requests it again. A store request carries its byte mask, which may cover part of a sector. A sector is marked `new_line` if it is the first sector of the instruction or its 128-byte line address `A & ~127` differs from the previous sector's.

A memory op is granted only when, in addition to the `issue` conditions (and `cp_async` panel ownership), the SM request port has room for all of its sectors (`sm_queue_sectors`). Otherwise the warp records the stall state `memory_queue`, ranked after `barrier` and before `unit_busy`. The sectors are appended to the port's FIFO in grant order: SM, then partition, then arbitration order. They reserve capacity until the port submits them.

## Per-SM L1D cache (`v5`, `cache = "ca"`)

When a plan uses `load(cache="ca")` with `l1_smem_total_bytes > 0`, each SM owns a 128-byte-line sectored L1D cache (`4` x 32-byte sectors per line, linear set index `(addr >> 7) & (l1_sets - 1)`, LRU replacement).

- **Dynamic ways from shared memory:** On SM `s`, `active_ways = min(l1_ways, max(0, (l1_smem_total_bytes - sm.smem_used) // (l1_sets * 128)))`, where `sm.smem_used` is the sum of allocated shared memory across currently resident CTAs on SM `s`. Whenever CTA admission shrinks `active_ways`, excess LRU lines at the back of each set are dropped (clean eviction; L1D never writes back to L2). When `active_ways == 0`, `.ca` bypasses L1D lookup and allocation (matching `.cg` port/L2 traffic and timing) while still counting its coalesced sectors under `l1_misses` so `l1_hits + l1_merges + l1_misses` equals total `.ca` sectors.
- **Read-only readiness check:** Before granting a `load(cache="ca")`, the engine counts only L1D-missing sectors (`n_miss`) without mutating L1D state and checks `sm.port.queued_sectors() + n_miss <= sm_queue_sectors` (`memory_queue` stall otherwise). L1D LRU updates, fill allocation and L1 counters mutate only once the load is granted (`memory_queue`, `unit_busy` and `issue_slot` all satisfied).
- **Hit, merge and miss on grant (`now`):** Coalesced sectors are processed in two passes so misses of one instruction cannot evict lines already hit by that same instruction (guaranteeing exact parity with `n_miss` from the read-only readiness check):
  1. **Pass 1 (Hits and Merges, ascending address order):** For each sector whose tag `A & ~127` is present in `active_ways` and whose sector `(A >> 5) & 3` is valid:
     - **Hit** (`ready_at <= now`): promote line to MRU, increment `l1_hits`, sector completes at `now + l1_hit_cycles`. Does not enter `sm.port`.
     - **Merge** (`ready_at > now`): promote line to MRU, increment `l1_merges`. If `ready_at` is already resolved (finite, accepted by L2), sector completes at `max(now + l1_hit_cycles, ready_at)`; if still queued in `sm.port` (`ready_at == INF`), attach `(op_id, hit_floor = now + l1_hit_cycles)` to that sector's `l1_fill_id`. Does not enter `sm.port`.
  2. **Pass 2 (Misses, ascending address order):** For each remaining sector (tag absent or sector invalid): increment `l1_misses`. If tag `A & ~127` is already present in `active_ways`, reuse that line and promote it to MRU; otherwise allocate a free way if fewer than `active_ways` are occupied, or evict the least-recently-used line in `active_ways` that has no valid sector with `ready_at > now` (if all `active_ways` have a pending fill, bypass L1D allocation and push directly to `sm.port` with `l1_fill_id = 0`). When resident/allocated, mark the sector valid with `ready_at = INF` and a fresh `l1_fill_id`, and push the sector to `sm.port`. `new_line` on the pushed `sm.port` sectors is computed across the pushed miss sequence (true for the first pushed sector or whenever `A & ~127` differs from the previous pushed sector).
- **Fill resolution:** When L2 accepts a `PortSector` carrying `l1_fill_id != 0` (returning at `ret_cycle = ans.ready + return_cycles`), if the line is still resident in `active_ways` and that sector is valid with the same `l1_fill_id`, set its `ready_at = ret_cycle`; in all cases (even if the line was dropped by CTA admission or write-invalidated before acceptance), resolve and clear all attached waiters for `l1_fill_id` using `max(hit_floor, ret_cycle)`.
- **Coherent stores & bypass:** On grant of every `store`, write-invalidate matching sectors in the issuing SM's L1D (`valid = false`, `ready_at = 0`, `fill_id = 0`, leaving LRU order and other sectors of the line unchanged) and still push all coalesced sectors to `sm.port`/L2. `load(cache="cg")` and `cp_async` never read, allocate or invalidate L1D.

## SM request port

The port runs at the end of phase 6, in SM index order. Each SM port keeps a submission time `next_q` in q16 core cycles, starting at 0, and a retry cycle starting at 0. In cycle `now`, while the FIFO is non-empty, `now >= retry_cycle` and `next_q < (now + 1) * 65536`, it tries to submit the sector at the head with access time `now`.

- **Retry:** a rejected sector stays at the head, and the port submits nothing more before the returned retry cycle. Rejection consumes no capacity, does not change `next_q` and advances no cursor.
- **Acceptance:** an accepted sector frees its queue slot at the end of the cycle and sets `next_q = max(next_q, now * 65536) + sm_sector_q16 + (sm_line_q16 if new_line else 0)`.
- **Returns:** a load sector returns at `ready + return_cycles`, and a store sector is acknowledged at `ready + return_cycles`. The instruction's token becomes visible in phase 1 of the cycle when its last sector returns.

## L2 and DRAM

`ticks(x) = ceil(x * l2_mhz / core_mhz)` converts core cycles to L2 ticks, and `cycles(k) = ceil(k * core_mhz / l2_mhz)` converts back. Each partition has `l2_sets` sets of `l2_ways` 128-byte lines with four 32-byte sectors, `l2_mshrs` MSHRs, a lookup tail `lookup`, a fill tail `fill`, an MSHR cursor and a drain calendar. The drain calendar reserves at most one response per L2 tick. Each DRAM channel has a service tail in q16 core cycles. Partition `p` maps to channel `floor(p * dram_channels / l2_partitions)`.

**Address mapping.** For `linear`, `partition = (A >> 7) mod l2_partitions` and `set = (A >> (7 + log2 l2_partitions)) mod l2_sets`. `xor7` is defined only for 128 partitions and 256 sets. It is the FlashGPU-Sim release hash, with `a = A >> 8`:

```text
partition = (seed ^ fold ^ a ^ (a >> 3) ^ (a << 3)) & 127
  seed = ((a & 15) << 3) | ((A >> 7) & 1) | ((a >> 7) & 6)
  fold = (a >> 6) ^ (a >> 7) ^ (a >> 8) ^ (a >> 9) ^ (a >> 10) ^ (a >> 11) ^ (a >> 12)
set = (line ^ fold2) & 255
  line  = ((A >> 12) & 15) | ((A >> 14) & ~15)
  b     = line >> 8
  fold2 = b ^ (b >> 2) ^ (b >> 3) ^ (b >> 4) ^ (b >> 7) ^ (b >> 10) ^ (b >> 12) ^ (b >> 13) ^ (b >> 15) ^ (b >> 17) ^ (b >> 18) ^ (b >> 19) ^ (b << 4)
```

`A`, `line` and the shifts that produce them use unsigned 64-bit arithmetic. `a = A >> 8` and `b = line >> 8` are truncated to unsigned 32 bits immediately, and every later operation, including `a << 3` and `b << 4`, is unsigned 32-bit.

**Access** of sector address `A`, 32-byte aligned, at core cycle `c`, with sector index `s = (A >> 5) & 3`. Every rejection check happens before any state change.

1. **Lookup slot.** Let `arrival = ticks(c + rop_cycles) + 1` and `t = max(arrival, lookup)`. If `t >= arrival + l2_lookup_queue`, reject with tick `t - (l2_lookup_queue - 1)`.
2. **Find or replace the line.** Find the line whose tag `A & ~127` is present in the set, which is kept in most-recently-used order. If it is absent and the set is full, scan from least recently used toward most. Take the first line whose `unlocked` tick is at most `t`, where `unlocked` is the maximum over its sectors of `fill` and `pending_until`. If none qualifies, reject with the smallest `unlocked`. If the chosen victim has `d > 0` dirty sectors, let `busy` be the partition's write-back entries whose completion tick is after `t`. When `busy + d > l2_writeback_entries`, reject with the `(busy + d - l2_writeback_entries)`-th smallest completion tick among them.
3. **Classify.** Let `f` be the sector's fill tick, or 0 for a new line. The outcome is a miss when `f = 0`, a merge when `f > t` and a hit otherwise.
4. **Read MSHR checks.**
   - A read miss needs an MSHR whose `release <= t`. It tries the cursor first, then indices from 0 upward, without wrapping from the cursor. If none is free, reject with the smallest `release`.
   - A read merge whose MSHR already has `l2_merge_limit` readers is rejected with tick `f`.
5. **Commit.** Set `lookup = t + 1`. A new line evicts its victim, or takes an empty way while the set has fewer than `l2_ways` lines. An evicted line with dirty sectors writes them back with `transfer(channel, t, popcount(dirty), victim line address)`, counts them as DRAM write sectors and adds that many write-back entries whose completion tick is the transfer's result. A clean eviction calls no transfer. The line becomes most recently used.
6. **Write** with byte mask `m`.
   - Mark the sector dirty and OR `m` into its written mask. A new line starts with empty masks.
   - If the written mask now covers all 32 bytes, set the sector's fill tick to `t`. Otherwise leave the fill tick unchanged, so a later read of a never-filled sector still misses and fetches it.
   - A read miss (step 8) clears the sector's written mask when it binds the fill, so later partial writes accumulate against the fetched data.
   - Write-back counts each dirty sector once, whatever its mask.
   - Answer `ready = cycles(t + 1)`.
7. **Read hit.** Answer `ready = cycles(t + 1)`.
8. **Read miss.**
   - Count one DRAM read sector.
   - Set `f = max(fill, transfer(channel, t, 1, A))` and `fill = f + 1`.
   - Store `f` as the sector's fill and `pending_until` ticks, bind the sector to the chosen MSHR, and advance the cursor past it modulo `l2_mshrs`.
   - Reset that MSHR to zero readers and `release = 0`.
9. **Every read miss or merge.** Increment the bound MSHR's readers. Set its `release` to the first free drain-calendar tick at or after `max(f, release) + 1`, reserve that tick and answer `ready = cycles(release + 1)`.

**Transfer.**

1. `transfer(ch, k, n, A)` computes `arrival_q = ceil((k + 1) * core_mhz * 65536 / l2_mhz) + dram_latency_q16`.
2. It finds the bank `(A / dram_row_bytes) mod dram_banks` and the row `A / (dram_row_bytes * dram_banks)`. Each bank of each channel remembers its open row, initially none. Each channel also keeps a list of at most `dram_row_window` active `(bank, row, done_q)` entries, initially empty.
3. Prune from channel `ch`'s active list every entry with `done_q <= arrival_q`.
4. The transfer is a row hit (`extra = 0`) if `row` equals the bank's open row or `(bank, row)` is present in channel `ch`'s active list. Otherwise `extra = dram_row_miss_q16` and the bank's open row becomes `row`.
5. It sets `tail[ch] = max(tail[ch], arrival_q) + extra + n * dram_service_q16`.
6. When `dram_row_window > 0`: if `(bank, row)` is already in channel `ch`'s active list, remove it and append `(bank, row, tail[ch])` at the back. Otherwise, if the list has `dram_row_window` entries, remove the front entry, then append `(bank, row, tail[ch])` at the back.
7. It returns `ceil(tail[ch] * l2_mhz / (core_mhz * 65536))` in L2 ticks.

**Retry.** A rejection with tick `k` gives the earliest core cycle at which a new attempt can use that tick:

- `first = floor((k - 2) * core_mhz / l2_mhz) + 1` when `k >= 2`, and `first = 0` otherwise.
- The retry cycle is `max(c + 1, first - rop_cycles if first > rop_cycles else 0)`.

The port retries no earlier than that cycle.

## Lowered additions

- **Profile record.** After the `profile` record, a `memory` record lists these 21 integers in this order: `l2_mhz`, `l2_partitions`, `l2_sets`, `l2_ways`, `l2_mshrs`, `l2_merge_limit`, `l2_lookup_queue`, `l2_hash` (0 for linear, 1 for xor7), `dram_channels`, `rop_cycles`, `return_cycles`, `dram_latency_q16`, `dram_service_q16`, `sm_sector_q16`, `sm_line_q16`, `sm_queue_sectors`, `l2_writeback_entries`, `dram_banks`, `dram_row_bytes`, `dram_row_miss_q16` and `dram_row_window`. `dram_mhz` is descriptive and not lowered.
- **Buffers.** After the units, `buffers <B>` is followed by B `buffer <base> <bytes>` records, indexed in sorted buffer-ID order.
- **L1D record (`v5`).** Right after `memory`, a `l1 <l1_smem_total_bytes> <l1_sets> <l1_ways> <l1_hit_cycles>` record lowers the `profile.v4` L1D entries (`0 1 1 1` when `profile.v3` is used with a `v5` plan that has no `.ca` loads).
- **Ops.** Kinds 4 (`load`), 5 (`store`) and (in `v4`/`v5`) 6 (`cp_async`) use `a = unit`, `b = buffer`, `c = token slot or -1` and `d = 0` (except `load` in `v5`, where `d = 0` for `"cg"` and `d = 1` for `"ca"`), with `after` as deps.
  - In `v3`, each `load` or `store` is followed by `mem <bytes> <lanes> <offset> <cta> <warp> <lane> <depth D> <c_1> ... <c_D>`.
  - In `v4`/`v5`, each `load`, `store` or `cp_async` is followed by `mem <bytes> <lanes_is_idx:0|1> <lanes_val> <offset> <cta> <warp> <lane> <has_gather:0|1> <depth D> <c_1> ... <c_D>` (`lanes_val == 0` when `lanes_is_idx == 1`), followed by `idx ...` when `lanes_is_idx == 1`, followed by `gather <div_val> <mul_q> <mul_r> <array> <offset> <cta> <cta_div> <warp> <lane> <depth D> <c_1> ... <c_D>` when `has_gather == 1`, followed by `slot <base> <warp> <loop> <offset> <mod>` when `kind == 6`.
- **Integer bounds.** Integers in `buffer`, `mem`, `smem`, `idx` and `gather` records may reach `2^47` in magnitude. All other bounds are unchanged.

## Output additions

- Engine output gains a `memory` object after `peak_resident_ctas`, with keys in this order (`andante.sm120.engine-output.v2` for `v3`/`v4`): `useful_bytes`, `load_sectors`, `store_sectors`, `l2_hits`, `l2_merges`, `l2_misses`, `retries`, `dram_read_sectors` and `dram_write_sectors`.
- For `v5` lowered files (`andante.sm120.engine-output.v3` / `andante.sm120.prediction.v3`), `memory` prepends `l1_hits`, `l1_merges` and `l1_misses` before `useful_bytes`:
  - `useful_bytes` sums active-lane bytes across `load`, `store` and `cp_async` (including L1D hits and merges).
  - `load_sectors` counts L2-bound accepted read sectors (`load` `.cg`, `load` `.ca` L1 misses, and `cp_async`), so `load_sectors + store_sectors = l2_hits + l2_merges + l2_misses` always holds.
  - `retries` counts rejected L2 attempts.
- Stall objects gain `memory_queue` after `barrier`.
- The prediction copies `memory`.
