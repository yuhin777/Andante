# SM120 C++17 Event Engine

This directory contains the C++17 event-driven execution engine for Stage 1 of the RTX 5090 (`sm_120`) native model, implementing the contracts in [../engine.md](../engine.md) and [../memory.md](../memory.md).

## Build

Requires a C++17 compiler (`$CXX` or `c++`, verified with Apple Clang 21 and targeted for GCC 11.4+ with `-std=c++17 -O2 -Wall -Wextra -Werror -pedantic`) and standard library only:

```bash
bash model/sm120/runtime/build.sh
```

On success, this builds and prints the paths to:
- `model/sm120/runtime/build/sm120-engine`
- `model/sm120/runtime/build/sm120-engine-tests`

Run the unit and differential tests:

```bash
./model/sm120/runtime/build/sm120-engine-tests
```

## CLI

```bash
./model/sm120/runtime/build/sm120-engine run <lowered.txt>
./model/sm120/runtime/build/sm120-engine occupancy <lowered.txt>
```

- `run` prints a compact single-line JSON object matching schema `andante.sm120.engine-output.v2` (including `stalls.memory_queue` and the `memory` summary) to stdout and exits `0`.
- `occupancy` prints a compact single-line JSON object matching schema `andante.sm120.occupancy.v1` (`{"schema":"andante.sm120.occupancy.v1","templates":[{"occupancy":N,"limit":"..."}]}`) to stdout and exits `0`.
- On invalid CLI arguments, malformed lowered files, unlaunchable templates, or simulation deadlock (`deadlock at cycle <c>: <reasons>`), both commands print a one-line message to stderr and exit `2`.

## Layout & Invariants

- **`lowered.hpp` / `lowered.cpp`:** Strict reader for `andante.sm120.lowered.v3` enforcing 23-field `profile` (including `cta_dispatch_q16`, `barrier_cycles_per_warp`, and `graph_launch_cycles`), 21-field `memory` (power-of-two L2 geometry, `xor7` requiring 128 partitions and 256 sets, `l2_mshrs` in `1..1024`, `sm_sector_q16 >= 1`, `sm_line_q16 >= 0`, `sm_queue_sectors >= 32`, `l2_writeback_entries >= 4`, `dram_banks >= 1`, power-of-two `dram_row_bytes >= 128`, `dram_row_miss_q16 >= 0`, `dram_row_window` in `0..1024`), `interval <graph_launch>`, non-overlapping 256B-aligned buffers up to `2^47`, coefficient alignment, loop-nesting depth matching `mem` records, and 128-bit exact affine buffer bounds checking.
- **`memory/l2.hpp` / `memory/l2.cpp`:** Integer-only sectored L2/DRAM model (`L2Cache`) with `linear` and `xor7` hashing, per-partition lookup queues, MSHRs (up to 1,024), merge limits, drain calendars, per-partition write-back completion buffers (`l2_writeback_entries`), per-sector byte-mask writes (`fill` set only when cumulative written mask reaches all 32 bytes; read miss clears written mask), write-back counting each dirty sector once, per-(channel, bank) DRAM open-row tracking (`dram_row_miss_q16`), per-channel FR-FCFS `dram_row_window` batching with expiry pruning, q16 DRAM channel tails, sparse channel/bank fallback for large bounds, and backpressure retry cycle calculation.
- **`engine.hpp` / `engine.cpp`:** Six-phase event engine with `graph_launch` earliest-launch gating, q16 fractional CTA dispatch cadence (`next_q < (now + 1) * 65536`), per-partition register allocation/scheduling, barrier release delay `barrier_release_cycles + barrier_cycles_per_warp * warps`, warp coalescing into ascending 32-byte sectors with byte masks and `new_line` markers (supporting full and partial-sector stores), per-SM FIFO request ports submitting at the end of phase 6 in SM index order under `next_q < (now + 1) * 65536` (`sm_sector_q16 + new_line * sm_line_q16`), `memory_queue` stall accounting (`issued > dependency > barrier > memory_queue > unit_busy > issue_slot`), implicit and explicit load/store completion tokens gating CTA retirement, bounded memory instantiation, and exact event-skipping (never skipping past `max(now + 1, retry_cycle, floor(port.next_q / 65536))` while any SM port holds sectors, nor past any port acceptance that frees queue space, nor past `next_q / 65536` when dispatch-throttled).

## Not Modeled Yet

- `cp_async`, atomics, warp shuffles, shared memory loads/stores (`shared_load`, `shared_store`), and L1 data caching are outside the current contract and remain rejected.
