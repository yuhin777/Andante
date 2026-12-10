# Execution plan, board profile and event engine

This is Stage 1 of the [RTX 5090 native model](README.md). The C++ engine in [`runtime/`](runtime/) consumes a validated execution plan and a frozen board profile and predicts elapsed core cycles. The engine has no workload registry and reads no names: Python validates the plan and profile, strips labels and lowers both to integer records. This change covers grid launches, shared per-SM admission, warp scheduling, pipelined execution units, dependency tokens and named barriers. Global loads and stores follow the [global memory path](memory.md).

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

`andante.sm120.plan.v3` is a JSON object with exactly these keys.

| Key | Meaning |
|---|---|
| `schema` | `andante.sm120.plan.v3` |
| `labels` | Free-form descriptive object. Never lowered. |
| `interval` | `{"graph_launch": bool}`. `true` when the measured interval starts at a CUDA graph launch, so the engine charges `graph_launch_cycles` once before any grid can become launchable. |
| `buffers` | Object from buffer ID to global buffer, possibly empty. See [memory.md](memory.md#plan-additions). |
| `templates` | Object from template ID to CTA template |
| `grids` | List of grid launches in host submission order |

A **CTA template** has exactly these keys.

| Key | Meaning |
|---|---|
| `threads` | Threads per CTA, 1 to the profile's `max_threads_per_block`. `warps = ceil(threads / warp_size)`. |
| `regs_per_thread` | Allocated registers per thread from the compiled image, 1 to `max_regs_per_thread` |
| `static_smem`, `dynamic_smem` | Bytes, non-negative |
| `roles` | Non-empty list of `{"warps": int, "program": [op]}`. Warp counts sum to `warps`. Warp IDs are assigned to roles in list order. |

A **grid** has exactly these keys.

| Key | Meaning |
|---|---|
| `id` | Unique string |
| `stream` | Non-negative integer |
| `after` | List of earlier grid IDs on any stream that must complete before this grid can launch |
| `template` | Template ID |
| `ctas` | Positive integer |

A grid also waits for the previous grid on the same stream. Labels, grid IDs and template IDs are replaced by indices during lowering. Permuting labels or renaming IDs while preserving order leaves the lowered plan and every prediction unchanged.

### Operations

A program is a list of operations executed in order by every warp of the role.

| `op` | Keys | Meaning |
|---|---|---|
| `issue` | `unit`, `n`, `after`, `token` | Issue `n >= 1` independent instruction groups to the named unit. The first group waits until every token in `after` is visible. If `token` is a string, it becomes visible `latency` cycles after the last group is granted. |
| `wait` | `tokens` | Block until every listed token is visible |
| `barrier` | `id`, `warps` | Arrive at named barrier `id` (0 to `barriers_per_cta - 1`) of the CTA. Release every arrived warp once `warps` warps have arrived. All roles using one barrier ID must declare the same `warps`. |
| `loop` | `count`, `body` | Run `body` `count >= 1` times. Tokens defined in the body are local to the iteration. A body may only reference its own tokens and tokens defined before the loop. |
| `load`, `store` | | Global memory operations defined in [memory.md](memory.md#plan-additions) |
| `cp_async`, `atomic`, `shuffle`, `shared_load`, `shared_store` | | Rejected: `unsupported operation <op> at template <t> role <r> op <i>` |

Tokens are warp-local. A token must be defined before it is referenced. A name that is already visible in the current or an enclosing scope cannot be defined again, so shadowing is rejected. Sibling loops may reuse a name. A token that is never referenced is allowed. `wait.tokens` must be non-empty. Duplicate names in `after`, `tokens` or a grid's `after` are rejected. An empty `program` or loop `body` is allowed. A plan must have at least one grid, and every template must be used by a grid.

## Board profile

`andante.sm120.profile.v3` is a JSON object holding `"schema": "andante.sm120.profile.v3"` and one entry for each row below and each row of the [memory profile additions](memory.md#profile-additions): board facts, allocation rules and service parameters. Each entry is `{"value": v, "unit": u, "source": s, "evidence": e}`. `source` is `device_attribute`, `probe`, `fit` or `assumption`. `evidence` is a string. It must be non-empty for `device_attribute`, `probe` and `fit`, such as an attribute name or probe ID and run ID, and may be empty for `assumption`. Unknown and missing entries are rejected. Values are integers except `arbitration` and `units`. `warp_size` must be 32. Counts, limits and allocation units are at least 1. Cycle delays, shared-memory sizes and `barriers_per_cta` are at least 0. Measured profiles live in local run directories. The repository holds only the schema and synthetic test profiles whose entries all have `source` `assumption`.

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
| `units` | `table` | Object from unit name to `{"scope": "partition" or "sm", "count": int, "interval": int, "latency": int}` |

Each partition-scoped unit has `count` instances per partition. Each SM-scoped unit has `count` instances shared by the SM. One instance accepts a new group every `interval` cycles. Results become visible `latency >= interval` cycles after the grant.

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

1. **Completions.** Tokens whose visibility time is the current cycle become visible. Unit instances whose interval has elapsed become free.
2. **Retirement.** A CTA retires when all its warps have finished their programs and every token they defined is visible, including the implicit tokens of memory ops. A warp that finishes in phase 6 of cycle `t` can therefore retire its CTA no earlier than cycle `t + 1`. A retired CTA stops counting as resident immediately, but its ledger resources return only at the end of this cycle. A grid completes when all its CTAs have retired.
3. **Grid launch.** A grid becomes launchable when its stream predecessor and every `after` grid have completed, which can happen in phase 2 of the same cycle. In submission order, a launchable grid is assigned `dispatch_ready = launchable_cycle + grid_launch_cycles`.
4. **CTA dispatch.** Among grids with `dispatch_ready <= now`, in submission order, CTAs are dispatched in index order. Each CTA goes to the first SM that can admit it in the order `last_sm + 1, last_sm + 2, ...` modulo `sms`. `last_sm` is the SM of the previous admission on the device and starts at `sms - 1`. The device keeps a dispatch time `next_q` in q16 cycles, starting at 0. A CTA may be admitted at cycle `now` only if `next_q < (now + 1) * 65536`, so the scheduled instant falls within the cycle. Each admission sets `next_q = max(next_q, now * 65536) + cta_dispatch_q16`. Thus 32,768 admits two CTAs per cycle, and a throttled device next admits at cycle `floor(next_q / 65536)`. If the next CTA of a grid cannot be admitted anywhere, later CTAs of that grid wait. A later grid may still fill an SM that the earlier grid's CTA cannot use. An admitted CTA's warps become eligible at `now + cta_launch_cycles`.
5. **Barrier release.** A barrier generation closes at the arrival that brings its count to `warps`, in phase 6 visiting order. Later arrivals in the same cycle start the next generation. In phase 5 of the following cycle, the closed generation releases its warps, which become eligible at `now + barrier_release_cycles + barrier_cycles_per_warp * warps`.
6. **Issue.** For each SM in index order, and each partition in index order, eligible warps are considered in arbitration order. `oldest` orders warps by `(CTA admission sequence on the SM, warp index)`. `round_robin` remembers that key for the last warp granted on the partition, updated on every grant. It orders warps with a larger key first, then the rest, ascending, and starts in `oldest` order.
   - **Zero-cost steps.** Every eligible warp, even on a partition with no issue slots left, first advances through steps that cost nothing: a satisfied `wait`, loop entry and exit, and barrier arrival. A warp that arrives at a barrier stops until it is released.
   - **Grants.** A warp's next `issue` group is granted when its `after` tokens are visible, the partition has issue slots left this cycle and a unit instance is free. The lowest-index free instance is used. A warp receives at most one grant per cycle.
   - **After a grant.** The warp advances through zero-cost steps again. Thus `loop 1 { issue }` costs the same as `issue`, and a warp whose program ends after its last group finishes in that grant's cycle.
   - **Empty programs.** A warp with an empty program finishes in its eligibility cycle.

Elapsed cycles equal the cycle in which the last grid completes. All grids are submitted at cycle 0. When `interval.graph_launch` is true, no grid becomes launchable before cycle `graph_launch_cycles`. The engine jumps to the next cycle with a scheduled event. If no event remains after processing cycle `c` while a warp is unfinished, it fails with `deadlock at cycle <c>: <reasons>`.

### Stall accounting

From its eligibility cycle through its finish cycle, a warp records exactly one state per cycle, chosen in this precedence order:

1. `issued`
2. `dependency`: waiting on a token at a `wait` or at an `issue`'s `after`
3. `barrier`: arrived and not yet eligible again, including the release delay
4. `memory_queue`: a ready memory op whose sectors do not fit in the SM request port
5. `unit_busy`: the needed unit instances are all busy
6. `issue_slot`: ready, but the partition had no issue slot left

A finish cycle in which the warp neither issued nor stalled records nothing.

`launch` counts cycles from admission to eligibility. Totals are reported per template.

## Lowered plan

The lowered file is ASCII text with one record per line, fields separated by single spaces and integers only after the record tag. The Python lowering is the only writer, and the C++ engine and Python reference are its readers. Readers reject unknown tags, wrong field counts, out-of-range indices and a missing or misordered header. As a second line of defense, they also enforce everything the validator checks that is visible in the lowered form:

- Profile value ranges.
- A non-zero grid count.
- Launchable templates.
- Barrier declarations that are consistent and no larger than the CTA.
- Roles whose op ranges are contiguous and in order.
- Token slots defined once per role.
- References only to slots already defined in scope. A slot defined inside a loop body cannot be referenced after the loop, and an op cannot reference its own token.
- No duplicate deps or duplicate grid predecessors.

Every integer is at most `2^31 - 1`, except in `buffer` and `mem` records, which may reach `2^47` in magnitude ([memory.md](memory.md#lowered-additions)). `barriers_per_cta` is at most 1,024. These bounds keep time arithmetic from overflowing.

```text
andante.sm120.lowered.v3
profile <core_mhz> <sms> <partitions> <warp_size> <max_threads_per_block> <max_blocks_per_sm> <max_warps_per_sm> <regs_per_sm> <max_regs_per_thread> <reg_alloc_unit> <smem_per_sm> <smem_per_block_optin> <smem_reserved_per_block> <smem_alloc_unit> <barriers_per_cta> <grid_launch_cycles> <cta_launch_cycles> <cta_dispatch_q16> <issue_per_partition> <barrier_release_cycles> <arbitration:0=oldest,1=round_robin> <barrier_cycles_per_warp> <graph_launch_cycles>
memory <19 integers, see memory.md>
interval <graph_launch:0|1>
units <U>
unit <scope:0=partition,1=sm> <count> <interval> <latency>            (U lines, unit index = line order)
buffers <B>
buffer <base> <bytes>                                                  (B lines, sorted buffer ID order)
templates <T>
template <threads> <regs_per_thread> <static_smem> <dynamic_smem> <roles R> <ops N>
role <warps> <first_op> <op_count>                                     (R lines)
op <kind> <a> <b> <c> <d> <deps K> <dep_1> ... <dep_K>                 (N lines, flat op array for the template)
mem <bytes> <lanes> <offset> <cta> <warp> <lane> <depth D> <c_1> ... <c_D>   (after each load or store op)
grids <G>
grid <stream> <template> <ctas> <after K> <grid_1> ... <grid_K>
end
```

Op kinds and fields:

| kind | Op | a | b | c | d |
|---|---|---|---|---|---|
| 0 | `issue` | unit index | `n` | token slot or -1 | 0 |
| 1 | `wait` | 0 | 0 | -1 | 0 |
| 2 | `barrier` | barrier ID | `warps` | -1 | 0 |
| 3 | `loop` | `count` | body op count | -1 | 0 |
| 4 | `load` | unit index | buffer index | token slot or -1 | 0 |
| 5 | `store` | unit index | buffer index | token slot or -1 | 0 |

For `issue`, `load` and `store`, the deps are token slots in `after`, and for `wait` they are the listed tokens. Other kinds have no deps. A `mem` record follows each `load` or `store` op and does not count toward the template's `ops N`. Token slots are small integers assigned per role in definition order and never reused within the role. A loop's body is the next `b` ops in the flat array. Loops may nest, and a role's `op_count` includes body ops. Each loop iteration starts with its body's token slots invisible again.

## Engine output

`runtime/build/sm120-engine run <lowered.txt>` prints one JSON object to stdout and exits 0. On a malformed file, an unsupported record or a deadlock it prints a one-line message to stderr and exits 2. `sm120-engine occupancy <lowered.txt>` prints `{"schema":"andante.sm120.occupancy.v1","templates":[{"occupancy":N,"limit":"..."}]}`. The Python reference produces the same object, and tests require exact equality.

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

`python3 -B -m model.sm120 predict <plan.json> <profile.json> <prediction.json>` validates, lowers, runs the engine binary and writes `andante.sm120.prediction.v2`. Its keys, in order, are `schema`, `plan_sha256`, `profile_sha256`, `lowered_sha256`, `engine_sha256`, `cycles`, `microseconds`, `grids`, `templates`, `ctas_per_sm`, `peak_resident_ctas` and `memory`.

- Plan and profile digests are the canonical JSON digest of the parsed object, so renaming labels changes `plan_sha256` and nothing else.
- `lowered_sha256` and `engine_sha256` hash the file bytes.
- The last six fields copy the engine output.
- The prediction holds no labels and no measured timing.

`lower`, `predict` and `occupancy` write to a new file (mode `x`), or to stdout for `-`. `occupancy <plan> <profile>` is a diagnostic. It prints `{"templates": [{"id": ..., "occupancy": ..., "limit": ...}]}` in lowered template order.
