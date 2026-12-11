# Execution plan, board profile and event engine

This defines the execution engine of the [RTX 5090 native model](README.md). The C++ engine in [`runtime/`](runtime/) consumes a validated execution plan and a frozen board profile and predicts elapsed core cycles. The engine has no workload registry and reads no names: Python validates the plan and profile, strips labels and lowers both to integer records. This contract covers grid launches, shared per-SM admission, warp scheduling, pipelined execution units, dependency tokens, named barriers, dynamic/zero-count loops, binary input arrays, CTA panel buffer slots and asynchronous copies. Global loads, stores and asynchronous copies follow the [global memory path](memory.md).

```mermaid
flowchart LR
  P[plan.json] --> V[Python validator]
  F[profile.json] --> V
  V --> L[lowered.txt]
  L --> C[C++ engine]
  L --> R[Python small-step reference]
  C --> S[Sealed prediction]
```

## Execution plan

The validator and lowerer accept `andante.sm120.plan.v3` (legacy Stage 1 plans), `andante.sm120.plan.v4` (binary arrays, gather, dynamic/zero-count loops, dynamic lanes, `cp_async` and CTA panel slots) and `andante.sm120.plan.v5` (adding `shuffle`, `shared_load`, `shared_store`, `atomic` with 32-bank conflict serialization, and `load.cache`). `andante.sm120.plan.v5` is a JSON object with exactly these keys.

| Key | Meaning |
|---|---|
| `schema` | `andante.sm120.plan.v5` (or `andante.sm120.plan.v4`, or `andante.sm120.plan.v3` without `arrays`) |
| `labels` | Free-form descriptive object. Never lowered. |
| `interval` | `{"graph_launch": bool}`. `true` when the measured interval starts at a CUDA graph launch, so the engine charges `graph_launch_cycles` once before any grid can become launchable. |
| `arrays` | (`v4`/`v5` only) Object from array ID to external binary array descriptor, possibly empty. See [Binary arrays and IndexSpec](#binary-arrays-and-indexspec). |
| `buffers` | Object from buffer ID to global buffer, possibly empty. See [memory.md](memory.md#plan-additions). |
| `templates` | Object from template ID to CTA template |
| `grids` | List of grid launches in host submission order |

A **CTA template** has exactly these keys (`panel_slots` is required in `v4`/`v5` and absent in `v3`).

| Key | Meaning |
|---|---|
| `threads` | Threads per CTA, 1 to the profile's `max_threads_per_block`. `warps = ceil(threads / warp_size)`. |
| `regs_per_thread` | Allocated registers per thread from the compiled image, 1 to `max_regs_per_thread` |
| `static_smem`, `dynamic_smem` | Bytes, non-negative |
| `panel_slots` | (`v4`/`v5` only) Number of CTA-scoped panel buffer slots, 0 to 1,024. Must be at least 1 if any role uses `cp_async` or a `panel_*` operation. |
| `roles` | Non-empty list of `{"warps": int, "program": [op]}`. Warp counts sum to `warps`. Warp IDs are assigned to roles in list order. |

A **grid** has exactly these keys.

| Key | Meaning |
|---|---|
| `id` | Unique string |
| `stream` | Non-negative integer |
| `after` | List of earlier grid IDs on any stream that must complete before this grid can launch |
| `template` | Template ID |
| `ctas` | Positive integer |

A grid also waits for the previous grid on the same stream. Labels, array IDs, buffer IDs, grid IDs and template IDs are replaced by indices during lowering. Permuting labels or renaming IDs while preserving order (and array `file` paths) leaves the lowered plan and every prediction unchanged.

### Binary arrays and IndexSpec

In `v4`/`v5`, each entry in `arrays` has exact keys `{"file": str, "dtype": "int32" | "int64", "shape": [int, ...], "sha256": str}`.

- `file` is a non-empty relative POSIX path containing no leading `/`, no `\`, no whitespace, no control characters, and no empty, `.` or `..` path segments. It resolves relative to the arrays directory (defaulting to the plan file's parent directory, or the directory given by `--arrays-dir`). No segment inside `file` may be a symlink, and the target must be a regular file.
- `dtype` is `"int32"` (4-byte little-endian signed integer) or `"int64"` (8-byte little-endian signed integer).
- `shape` is a non-empty list of non-negative integers with `numel = prod(shape) <= 2^31 - 1`. The file on disk must contain exactly `numel * itemsize` bytes.
- `sha256` is the 64-character lowercase hexadecimal SHA-256 digest of the raw file bytes. Both Python validation/lowering and the lowered readers verify the exact byte size and SHA-256 digest.

An **`IndexSpec`** addresses one element of a declared array and has exact keys `{"array": str, "offset": int, "cta": int, "cta_div": int, "warp": int, "lane": int, "loop": [int, ...]}`:

- `array` names an entry in `arrays`.
- `cta_div` is an integer in `[1, 2^31 - 1]`.
- `offset`, `cta`, `warp`, `lane` and each element of `loop` are signed integers with magnitude at most `2^47`.
- `len(loop)` equals the enclosing loop nesting depth `D` at the point of use (for `loop.count`, `D` is the depth outside that loop).
- At CTA `c`, warp `w`, lane `l` and enclosing loop iterations `i_0 .. i_{D-1}`, it evaluates `idx = offset + cta * floor(c / cta_div) + warp * w + lane * l + sum(loop[k] * i_k)` and reads `val = int64(arrays[array][idx])`.
- When used for `loop.count` or `lanes`, `lane` must be `0` and `arrays[array].dtype` must be `"int32"`.
- For every statically reachable op (no enclosing loop has static `max_count == 0`, and for `gather` also `max_lanes > 0`), static validation checks `0 <= idx_min <= idx_max < array.numel` over `floor(c / cta_div)` in `[0, floor((max_ctas - 1) / cta_div)]`, `w` in the role's warp range, `l` in `[0, max_lanes - 1]` (or `0` if `lane == 0`), and `i_k` in `[0, max_count_k - 1]`. Runtime also checks `0 <= idx < array.numel`.

### Panel SlotSpec

A **`SlotSpec`** selects one CTA-scoped panel buffer slot and has exact keys `{"base": int, "warp": int, "loop": int, "offset": int, "mod": int}`:

- `base` and `warp` are signed integers with magnitude at most `2^31 - 1`.
- Either `loop == -1`, `offset == 0` and `mod == 1` (slot independent of loop iteration), or `0 <= loop < D` (enclosing loop depth), `0 <= offset <= 2^31 - 1` and `1 <= mod <= 1024`.
- At warp `w` and enclosing loop iterations `i_0 .. i_{D-1}`, it evaluates `s = base + warp * w + (0 if loop == -1 else (i_loop + offset) % mod)`.
- Static validation requires `panel_slots >= 1` and checks `0 <= s_min <= s_max < panel_slots`, where `s_min = base + min(warp * w_min, warp * w_max)` and `s_max = base + max(warp * w_min, warp * w_max) + (0 if loop == -1 else mod - 1)`.

### Operations

A program is a list of operations executed in order by every warp of the role.

| `op` | Keys | Meaning |
|---|---|---|
| `issue` | `unit`, `n`, `after`, `token` | Issue `n >= 1` independent instruction groups to the named unit. The first group waits until every token in `after` is visible. If `token` is a string, it becomes visible `latency` cycles after the last group is granted. |
| `wait` | `tokens` | Block until every listed token is visible |
| `barrier` | `id`, `warps` | Arrive at named barrier `id` (0 to `barriers_per_cta - 1`) of the CTA. Release every arrived warp once `warps` warps have arrived. All roles using one barrier ID must declare the same `warps`. |
| `loop` | `count`, `body` | Run `body` `count` times. In `v3`, `count` is an integer `>= 1`. In `v4`/`v5`, `count` is an integer `>= 0` or an `IndexSpec` (`dtype == "int32"`, `lane == 0`). Runtime fails loudly if a dynamic count is negative. If the count is `0` (or `body` is empty), the body is skipped at zero cost. Tokens defined in the body are local to the iteration and may only reference body tokens and enclosing tokens. |
| `load`, `store`, `cp_async` | | Global memory and asynchronous copy operations defined in [memory.md](memory.md#plan-additions). `cp_async` is `v4`/`v5` only. |
| `panel_acquire` | `slot` | (`v4`/`v5`, zero-cost) Block (`dependency`) until CTA panel slot `s` is at the warp's write generation, `now >= slot.free_at`, and no commit has been scheduled for this generation. |
| `panel_commit` | `slot`, `producers`, `readers` | (`v4`/`v5`, zero-cost) Declare this producer warp finished issuing `cp_async` work for `slot`'s current write generation (`1 <= producers <= cta_warps`, `1 <= readers <= cta_warps`). Blocks (`dependency`) if `slot.gen != warp.slot_write_gen[s]` or `now < slot.free_at`; fails loudly if a commit is already scheduled or counts conflict with an earlier producer of the same generation. Increments `warp.slot_write_gen[s]` and `slot.producers_arrived` without blocking. When `producers_arrived == producers`, schedules commit visibility for phase 1 of `now + 1`. |
| `panel_wait` | `slot` | (`v4`/`v5`, zero-cost) Block (`dependency`) until `slot.gen == warp.slot_read_gen[s]` and `slot.data_ready` is true (slot committed and all its `cp_async` copies returned). |
| `panel_release` | `slot` | (`v4`/`v5`, zero-cost) Block (`dependency`) until `slot.gen == warp.slot_read_gen[s]` and `slot.committed` is true. Fails loudly if a free event is already scheduled for this generation. Increments `warp.slot_read_gen[s]` and `slot.readers_arrived` without blocking. When `readers_arrived == expected_readers`, schedules slot release for phase 1 of `now + 1`. |
| `shuffle` | `unit`, `n`, `after`, `token` | (`v5` only) Issue `n >= 1` warp shuffle instruction groups to `unit` with the same scheduling and token visibility semantics as `issue`. |
| `shared_load`, `shared_store`, `atomic` | `unit`, `bytes`, `lanes`, `n`, `address`, `after`, `token` | (`v5` only) Issue `n >= 1` shared-memory instruction groups to `unit` with exact 32-bank conflict serialization. See [Shared memory bank conflicts](#shared-memory-bank-conflicts). |

In `v3`, `cp_async`, `panel_*`, `shuffle`, `shared_load`, `shared_store` and `atomic` are rejected with `unsupported operation <op> at template <t> role <r> op <i>`. In `v4`, `shuffle`, `shared_load`, `shared_store` and `atomic` are rejected with the same message.

### Shared memory bank conflicts

For `shared_load`, `shared_store` and `atomic` (`v5`):

- `bytes` is `1, 2, 4, 8` or `16` for `shared_load` and `shared_store`, and `4` or `8` for `atomic`.
- `lanes` is an integer in `1..32` or an `IndexSpec` (`dtype == "int32"`, `lane == 0`, runtime value in `0..32`). `active_lanes = min(lanes_val, threads_in_warp)`.
- `n` is an integer in `[1, 2^31 - 1]`.
- `address` has exact keys `{"offset": int, "warp": int, "lane": int, "loop": [int, ...]}` where `len(loop)` equals the enclosing loop depth `D`, every value has magnitude at most `2^47` and is a multiple of `bytes`, and static reachable `addr_min >= 0` (runtime also rejects negative addresses).
- **32-bank conflict rounds:** If `active_lanes == 0`, `conflict_rounds = 0`. Otherwise let `words_per_lane = max(1, bytes // 4)`, `num_phases = words_per_lane` and `lanes_per_phase = 32 // num_phases`. For each phase `ph in 0 .. num_phases - 1`, inspect active lanes `l in [ph * lanes_per_phase, min(active_lanes, (ph + 1) * lanes_per_phase))`. If the phase has no active lanes it contributes `0` rounds. Otherwise, for each word `j in 0 .. words_per_lane - 1`, compute `word_addr = (addr(l) + 4 * j) >> 2` and `bank = word_addr & 31`:
  - `shared_load` deduplicates identical `word_addr` values within the phase (hardware broadcast coalescing) before counting hits per bank.
  - `shared_store` and `atomic` do not deduplicate (same-word writes and atomics serialize).
  - The phase contributes `max_{b in 0..31} bank_count[b]` rounds, and `conflict_rounds` is the sum over all phases.
- **Effective interval and latency:** `eff_interval = max(unit.interval, conflict_rounds)` and `eff_latency = unit.latency + (eff_interval - unit.interval)`. Each of the `n` groups occupies an instance of `unit`'s underlying resource for `eff_interval` cycles, and `token` (if non-null) becomes visible `eff_latency` cycles after the `n`-th group is granted.

Tokens are warp-local. A token must be defined before it is referenced. A name that is already visible in the current or an enclosing scope cannot be defined again, so shadowing is rejected. Sibling loops may reuse a name. A token that is never referenced is allowed. `wait.tokens` must be non-empty. Duplicate names in `after`, `tokens` or a grid's `after` are rejected. An empty `program` or loop `body` is allowed. A plan must have at least one grid, and every template must be used by a grid.

## Board profile

The validator accepts `andante.sm120.profile.v3` and `andante.sm120.profile.v4`. A profile is a JSON object holding `"schema": "andante.sm120.profile.v4"` (or `v3`) and one entry for each row below and each row of the [memory profile additions](memory.md#profile-additions) (`v4` adds four L1D entries and optional `"resource"` sharing on `units`). Each entry is `{"value": v, "unit": u, "source": s, "evidence": e}`. `source` is `device_attribute`, `probe`, `fit` or `assumption`. `evidence` is a string. It must be non-empty for `device_attribute`, `probe` and `fit`, such as an attribute name or probe ID and run ID, and may be empty for `assumption`. Unknown and missing entries are rejected. Values are integers except `arbitration` and `units`. `warp_size` must be 32. Counts, limits and allocation units are at least 1. Cycle delays, shared-memory sizes and `barriers_per_cta` are at least 0. Measured profiles live in local run directories. The repository holds only the schema and synthetic test profiles whose entries all have `source` `assumption`.

| Entry | Unit | Meaning |
|---|---|---|
| `core_mhz` | `MHz` | Integer core clock, 100 to 5,000. Microseconds equal cycles divided by `core_mhz`. |
| `sms` | `count` | Streaming multiprocessors |
| `partitions_per_sm` | `count` | Warp scheduling partitions. Each partition owns `regs_per_sm / partitions_per_sm` registers, which must divide evenly. A warp is scheduled on the partition that holds its registers. |
| `warp_size` | `threads` | 32 |
| `max_threads_per_block` | `threads` | Per-block limit |
| `max_blocks_per_sm`, `max_warps_per_sm` | `count` | Per-SM limits |
| `regs_per_sm` | `registers` | Register file per SM |
| `max_regs_per_thread` | `registers` | Per-thread limit |
| `reg_alloc_unit` | `registers` | Per-warp allocation unit. A warp holds `ceil(regs_per_thread * warp_size / unit) * unit` registers. |
| `smem_per_sm` | `bytes` | Shared memory available to resident CTAs on one SM |
| `smem_per_block_optin` | `bytes` | Largest `static_smem + dynamic_smem` a single block may request |
| `smem_reserved_per_block` | `bytes` | Driver reservation added to each resident CTA |
| `smem_alloc_unit` | `bytes` | Allocation granularity of `static_smem + dynamic_smem + smem_reserved_per_block` |
| `barriers_per_cta` | `count` | Named barriers per CTA |
| `grid_launch_cycles` | `cycles` | Delay from a grid becoming launchable to its first CTA being dispatchable |
| `cta_launch_cycles` | `cycles` | Delay from CTA admission to its warps becoming eligible |
| `cta_dispatch_q16` | `q16_cycles` | Device-wide interval between CTA admissions in units of 1/65,536 core cycle, at least 1. A value below 65,536 admits several CTAs per cycle. |
| `issue_per_partition` | `count` | Instruction groups a partition can issue per cycle |
| `barrier_release_cycles` | `cycles` | Fixed part of a barrier release delay |
| `barrier_cycles_per_warp` | `cycles` | Part of a barrier release delay per participating warp. Warps released by a barrier of `warps` participants whose last arrival was in cycle `t` become eligible at `t + 1 + barrier_release_cycles + barrier_cycles_per_warp * warps`. |
| `graph_launch_cycles` | `cycles` | Delay before the first grid of a plan whose interval starts at a graph launch can become launchable |
| `arbitration` | `policy` | `oldest` or `round_robin` |
| `units` | `table` | Object from unit name to `{"scope": "partition" or "sm", "count": int, "interval": int, "latency": int}` (and in `profile.v4`, optional `"resource": str`, defaulting to the unit name) |

Each partition-scoped resource has `count` instances per partition. Each SM-scoped resource has `count` instances shared by the SM. Units sharing the same `"resource"` name must declare identical `scope` and `count` and contend on the same busy-timestamp pool while keeping their own `interval` and `latency`. One instance accepts a new group after its previous grant's interval (`interval`, or `eff_interval` for shared-memory ops) has elapsed. Results become visible `latency >= interval` (or `eff_latency`) cycles after the grant.

### Admission

A CTA template is **unlaunchable** if any of these holds:

- `threads > max_threads_per_block`.
- `regs_per_thread > max_regs_per_thread`.
- `static_smem + dynamic_smem > smem_per_block_optin`.
- One CTA exceeds an empty SM's warp, register or shared-memory budget.

The validator rejects the plan with the template ID and the violated limit.

A CTA costs one block, `warps` warps, one register allocation of `reg_per_warp` for each warp and `ceil((static_smem + dynamic_smem + smem_reserved_per_block) / smem_alloc_unit) * smem_alloc_unit` bytes of shared memory. Each SM keeps **one ledger shared by all grids**. It holds the free blocks, warps and shared memory of the SM, and the free registers of each partition.

A CTA is admitted only if all resources fit, and it reserves them atomically. Its warps are placed in index order. Each warp goes to the partition with the most free registers, ties to the lowest index, and the CTA fits only if every warp's allocation fits in its partition. A retiring CTA returns its resources at the end of its retirement cycle. They become available to admissions in the next cycle.

Partition registers bound occupancy more tightly than an SM-wide pool. For a single template, the register limit is `floor(partitions_per_sm * floor(regs_per_partition / reg_per_warp) / warps)` CTAs. The RTX 5090 occupancy sweep in the [occupancy probe](../../experiments/level2-sm120/e04-validation/native/occupancy/) supports this rule over an SM-wide pool. Its run record holds the counts.

`occupancy(template)` is the largest number of CTAs one empty SM can admit. The engine reports it for every template, and the native probe compares it with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.

## Engine semantics

Time advances in integer core cycles. Within one cycle the engine performs these phases in order. Every list is visited in the stated stable order, so results never depend on container iteration or labels.

1. **Completions.** Tokens whose visibility time is the current cycle become visible (stale token events from earlier loop generations are ignored). Unit instances whose interval has elapsed become free. Due panel events execute: `PanelCommitEvent(cta, s, gen)` sets `slot.committed = true` and `slot.data_ready = (slot.pending_copies == 0)` if `slot.gen == gen`; `cp_async` final returns decrement `cta.pending_async_ops` and, if `slot.gen == gen`, decrement `slot.pending_copies` and set `slot.data_ready = (slot.committed && slot.pending_copies == 0)` (stale returns for older generations are ignored for slot readiness); `PanelFreeEvent(cta, s, gen)` advances `slot.gen = gen + 1`, sets `slot.free_at = now` and resets commit/ready/arrival/pending counters if `slot.gen == gen`. Because `data_ready` is recomputed from `(committed && pending_copies == 0)`, commit and copy-return events in the same phase 1 commute.
2. **Retirement.** A CTA retires when all its warps have finished their programs, every token they defined is visible (including implicit tokens of `load`/`store`), `cta.pending_async_ops == 0` and no panel events remain pending for the CTA. A warp that finishes in phase 6 of cycle `t` can therefore retire its CTA no earlier than cycle `t + 1`. A retired CTA stops counting as resident immediately, but its ledger resources return only at the end of this cycle. A grid completes when all its CTAs have retired.
3. **Grid launch.** A grid becomes launchable when its stream predecessor and every `after` grid have completed, which can happen in phase 2 of the same cycle. In submission order, a launchable grid is assigned `dispatch_ready = launchable_cycle + grid_launch_cycles`.
4. **CTA dispatch.** Among grids with `dispatch_ready <= now`, in submission order, CTAs are dispatched in index order. Each CTA goes to the first SM that can admit it in the order `last_sm + 1, last_sm + 2, ...` modulo `sms`. `last_sm` is the SM of the previous admission on the device and starts at `sms - 1`. The device keeps a dispatch time `next_q` in q16 cycles, starting at 0. A CTA may be admitted at cycle `now` only if `next_q < (now + 1) * 65536`, so the scheduled instant falls within the cycle. Each admission sets `next_q = max(next_q, now * 65536) + cta_dispatch_q16`. Thus 32,768 admits two CTAs per cycle, and a throttled device next admits at cycle `floor(next_q / 65536)`. If the next CTA of a grid cannot be admitted anywhere, later CTAs of that grid wait. A later grid may still fill an SM that the earlier grid's CTA cannot use. An admitted CTA's warps become eligible at `now + cta_launch_cycles`.
5. **Barrier release.** A barrier generation closes at the arrival that brings its count to `warps`, in phase 6 visiting order. Later arrivals in the same cycle start the next generation. In phase 5 of the following cycle, the closed generation releases its warps, which become eligible at `now + barrier_release_cycles + barrier_cycles_per_warp * warps`.
6. **Issue.** For each SM in index order, and each partition in index order, eligible warps are considered in arbitration order. `oldest` orders warps by `(CTA admission sequence on the SM, warp index)`. `round_robin` remembers that key for the last warp granted on the partition, updated on every grant. It orders warps with a larger key first, then the rest, ascending, and starts in `oldest` order.
   - **Zero-cost steps.** Every eligible warp, even on a partition with no issue slots left, first advances through steps that cost nothing: a satisfied `wait`, loop entry (skipping 0-count or empty bodies) and exit, barrier arrival, and satisfied `panel_acquire`, `panel_commit`, `panel_wait` and `panel_release`. A warp that arrives at a barrier stops until it is released. A warp whose `wait` or `panel_*` condition is not met stops and records `dependency`.
   - **Grants.** A warp's next `issue` group is granted when its `after` tokens are visible, the partition has issue slots left this cycle and a unit instance is free. The lowest-index free instance is used. A warp receives at most one grant per cycle.
   - **After a grant.** The warp advances through zero-cost steps again. Thus `loop 1 { issue }` costs the same as `issue`, and a warp whose program ends after its last group finishes in that grant's cycle.
   - **Empty programs.** A warp with an empty program finishes in its eligibility cycle.

Elapsed cycles equal the cycle in which the last grid completes. All grids are submitted at cycle 0. When `interval.graph_launch` is true, no grid becomes launchable before cycle `graph_launch_cycles`. The engine jumps to the next cycle with a scheduled event. If no event remains after processing cycle `c` while a warp is unfinished, it fails with `deadlock at cycle <c>: <reasons>`.

### Stall accounting

From its eligibility cycle through its finish cycle, a warp records exactly one state per cycle, chosen in this precedence order:

1. `issued`
2. `dependency`: waiting on a token at a `wait` or at an `issue`/`load`/`store`/`cp_async`/`shuffle`/`shared_load`/`shared_store`/`atomic`'s `after`, or blocked at `panel_acquire`, `panel_commit`, `panel_wait` or `panel_release`
3. `barrier`: arrived and not yet eligible again, including the release delay
4. `memory_queue`: a ready memory op whose sectors do not fit in the SM request port
5. `unit_busy`: the needed unit instances are all busy
6. `issue_slot`: ready, but the partition had no issue slot left

A finish cycle in which the warp neither issued nor stalled records nothing.

`launch` counts cycles from admission to eligibility. Totals are reported per template.

## Lowered plan

The lowered file is ASCII text with one record per line, fields separated by single spaces and integers only after the record tag (except the `sha256` and `relpath` fields on `array` records in `v4`/`v5`). The Python lowering is the only writer, and the C++ engine and Python reference are its readers. `andante.sm120.lowered.v3`, `v4` and `v5` are supported: `(plan.v3, profile.v3)` lowers to `lowered.v3`, `(plan.v4, profile.v3)` lowers to `lowered.v4`, and any pairing involving `plan.v5` or `profile.v4` lowers to `lowered.v5` (`plan.v3`/`v4` paired with `profile.v4` emit `arrays 0` if `v3`, `panel_slots 0` if `v3`, `v5` `mem` records with `d=0` on `load`, the `l1` record, and unit `resource_id`s). Readers reject unknown tags, wrong field counts, out-of-range indices, higher-version constructs under lower headers, and a missing or misordered header. As a second line of defense, they also enforce everything the validator checks that is visible in the lowered form:

- Profile value ranges, L1D parameters (`v5`) and unit resource consistency (contiguous `0..R-1` `resource_id`s with identical `scope` and `count` per `resource_id`).
- A non-zero grid count.
- Launchable templates.
- Valid array file paths, exact byte sizes and SHA-256 digests (`v4`/`v5`).
- Barrier declarations that are consistent and no larger than the CTA.
- Panel slot bounds and `panel_commit` producer/reader counts within CTA warps (`v4`/`v5`).
- Roles whose op ranges are contiguous and in order.
- Token slots defined once per role.
- References only to slots already defined in scope. A slot defined inside a loop body cannot be referenced after the loop, and an op cannot reference its own token.
- No duplicate deps or duplicate grid predecessors.

Every integer is at most `2^31 - 1`, except in `buffer`, `mem`, `smem`, `idx` and `gather` records, which may reach `2^47` in magnitude ([memory.md](memory.md#lowered-additions)). `barriers_per_cta` and `panel_slots` are at most 1,024. These bounds keep time arithmetic from overflowing.

```text
andante.sm120.lowered.v5
profile <23 ints, same as v3>
memory <21 integers, see memory.md>
l1 <l1_smem_total_bytes> <l1_sets> <l1_ways> <l1_hit_cycles>           (v5 only)
interval <graph_launch:0|1>
units <U>
unit <scope:0=partition,1=sm> <count> <interval> <latency> <resource_id> (U lines, sorted unit name; resource_id in v5 only)
arrays <A>
array <dtype:0=i32,1=i64> <numel> <sha256> <relpath>                   (A lines, sorted array ID order; v4/v5)
buffers <B>
buffer <base> <bytes>                                                  (B lines, sorted buffer ID order)
templates <T>
template <threads> <regs_per_thread> <static_smem> <dynamic_smem> <panel_slots> <roles R> <ops N>
role <warps> <first_op> <op_count>                                     (R lines)
op <kind> <a> <b> <c> <d> <deps K> <dep_1> ... <dep_K>                 (N lines, flat op array for the template)
  # auxiliary records immediately following `op` do not count toward `ops N`:
  # kind 3 (loop) with d=1: one `idx` record
  # kinds 4 (load: d=0 cg, 1 ca in v5), 5 (store), 6 (cp_async): `mem` (+ `idx` if lanes_is_idx=1, + `gather` if has_gather=1, + `slot` if kind=6)
  # kinds 7..10 (panel_*): one `slot` record
  # kinds 12..14 (shared_load, shared_store, atomic in v5): one `smem` record (+ `idx` if lanes_is_idx=1)
mem <bytes> <lanes_is_idx:0|1> <lanes_val> <offset> <cta> <warp> <lane> <has_gather:0|1> <depth D> <c_1> ... <c_D>
smem <bytes> <lanes_is_idx:0|1> <lanes_val> <offset> <warp> <lane> <depth D> <c_1> ... <c_D>
idx <array> <offset> <cta> <cta_div> <warp> <lane> <depth D> <c_1> ... <c_D>
gather <div_val> <mul_q> <mul_r> <array> <offset> <cta> <cta_div> <warp> <lane> <depth D> <c_1> ... <c_D>
slot <base> <warp> <loop> <offset> <mod>
grids <G>
grid <stream> <template> <ctas> <after K> <grid_1> ... <grid_K>
end
```

(`andante.sm120.lowered.v4` omits `l1` and `<resource_id>`, requires `d == 0` on `load`, and permits only op kinds `0..10`. `andante.sm120.lowered.v3` also omits `arrays` and `<panel_slots>`, uses the shorter `mem` format, and permits only op kinds `0..5` with `d == 0`.)

Op kinds and fields:

| kind | Op | a | b | c | d | Auxiliary records (`v5`) |
|---|---|---|---|---|---|---|
| 0 | `issue` | unit index | `n` | token slot or -1 | 0 | none |
| 1 | `wait` | 0 | 0 | -1 | 0 | none |
| 2 | `barrier` | barrier ID | `warps` | -1 | 0 | none |
| 3 | `loop` | static `count` or 0 | body op count | -1 | `0=static, 1=dynamic` | `idx` when `d == 1` |
| 4 | `load` | unit index | buffer index | token slot or -1 | `0=cg, 1=ca` (`v5`) | `mem` [, `idx`] [, `gather`] |
| 5 | `store` | unit index | buffer index | token slot or -1 | 0 | `mem` [, `idx`] [, `gather`] |
| 6 | `cp_async` | unit index | buffer index | token slot or -1 | 0 | `mem` [, `idx`] [, `gather`], `slot` |
| 7 | `panel_acquire` | 0 | 0 | -1 | 0 | `slot` |
| 8 | `panel_commit` | `producers` | `readers` | -1 | 0 | `slot` |
| 9 | `panel_wait` | 0 | 0 | -1 | 0 | `slot` |
| 10 | `panel_release` | 0 | 0 | -1 | 0 | `slot` |
| 11 | `shuffle` | unit index | `n` | token slot or -1 | 0 | none |
| 12 | `shared_load` | unit index | `n` | token slot or -1 | 0 | `smem` [, `idx`] |
| 13 | `shared_store` | unit index | `n` | token slot or -1 | 0 | `smem` [, `idx`] |
| 14 | `atomic` | unit index | `n` | token slot or -1 | 0 | `smem` [, `idx`] |

For `issue`, `load`, `store`, `cp_async`, `shuffle`, `shared_load`, `shared_store` and `atomic`, the deps are token slots in `after`, and for `wait` they are the listed tokens. Other kinds have no deps. Auxiliary records (`mem`, `smem`, `idx`, `gather`, `slot`) follow their `op` in the listed order and do not count toward the template's `ops N`. Token slots are small integers assigned per role in definition order and never reused within the role. A loop's body is the next `b` ops in the flat array. Loops may nest, and a role's `op_count` includes body ops. Each loop iteration starts with its body's token slots invisible again.

## Engine output

`runtime/build/sm120-engine run <lowered.txt> [--arrays-dir <dir>]` prints one JSON object to stdout and exits 0. `--arrays-dir` defaults to the directory containing `<lowered.txt>`. On a malformed file, an unsupported record, a missing or corrupted binary array, a runtime bounds/panel violation or a deadlock it prints a one-line message to stderr and exits 2. `sm120-engine occupancy <lowered.txt> [--arrays-dir <dir>]` prints `{"schema":"andante.sm120.occupancy.v1","templates":[{"occupancy":N,"limit":"..."}]}`. The Python reference produces the same object, and tests require exact equality.

`v3` and `v4` lowered files emit `andante.sm120.engine-output.v2` (`prediction.v2`); `v5` lowered files emit `andante.sm120.engine-output.v3` (`prediction.v3`), which prepends `"l1_hits"`, `"l1_merges"` and `"l1_misses"` to `"memory"` ([memory.md](memory.md#output-additions)).

```json
{"schema": "andante.sm120.engine-output.v2",
 "cycles": 0,
 "grids": [{"start": 0, "end": 0}],
 "templates": [{"occupancy": 0, "limit": "blocks",
                "stalls": {"launch": 0, "issued": 0, "dependency": 0, "barrier": 0, "memory_queue": 0, "unit_busy": 0, "issue_slot": 0}}],
 "ctas_per_sm": [0],
 "peak_resident_ctas": 0,
 "memory": {"useful_bytes": 0, "load_sectors": 0, "store_sectors": 0, "l2_hits": 0, "l2_merges": 0, "l2_misses": 0, "retries": 0, "dram_read_sectors": 0, "dram_write_sectors": 0}}
```

- A grid's `start` is the cycle its first CTA is admitted, and its `end` is the cycle it completes.
- `limit` names the resource that bounds `occupancy`. Ties resolve in the order `blocks`, `warps`, `regs`, `smem`.
- Stall counts are warp-cycles summed over all CTAs of the template.
- `ctas_per_sm` counts admissions per SM.
- `peak_resident_ctas` is the largest number of CTAs resident on the device at the end of any dispatch phase.
- Keys appear in the order shown, and arrays are indexed by lowered index.

## Prediction

`python3 -B -m model.sm120 predict <plan.json> <profile.json> <prediction.json>` validates, lowers, runs the engine binary (passing `--arrays-dir` set to `<plan.json>`'s directory when arrays are declared) and writes `andante.sm120.prediction.v2` (for `lowered.v3`/`v4`) or `andante.sm120.prediction.v3` (for `lowered.v5`). Its keys, in order, are `schema`, `plan_sha256`, `profile_sha256`, `lowered_sha256`, `engine_sha256`, `cycles`, `microseconds`, `grids`, `templates`, `ctas_per_sm`, `peak_resident_ctas` and `memory`.

- Plan and profile digests are the canonical JSON digest of the parsed object, so renaming labels changes `plan_sha256` and nothing else.
- `lowered_sha256` and `engine_sha256` hash the file bytes.
- The last six fields copy the engine output.
- The prediction holds no labels and no measured timing.

`lower`, `predict` and `occupancy` write to a new file (mode `x`), or to stdout for `-`. `occupancy <plan> <profile>` is a diagnostic. It prints `{"templates": [{"id": ..., "occupancy": ..., "limit": ...}]}` in lowered template order.
