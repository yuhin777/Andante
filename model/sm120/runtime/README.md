# SM120 C++17 Event Engine

This directory contains the C++17 event-driven execution engine for the RTX 5090 (`sm_120`) native model, implementing the contracts in [../engine.md](../engine.md) and [../memory.md](../memory.md).

## Build

Requires a C++17 compiler (`$CXX` or `c++`, verified with Apple Clang 21 and targeted for GCC 11.4+ with `-std=c++17 -O2 -Wall -Wextra -Werror -pedantic`) and standard library only:

```bash
bash model/sm120/runtime/build.sh
# or via Makefile:
make -C model/sm120/runtime test
```

On success, this builds:
- `model/sm120/runtime/build/sm120-engine`
- `model/sm120/runtime/build/sm120-engine-tests`

Run the unit and differential tests:

```bash
./model/sm120/runtime/build/sm120-engine-tests
```

## CLI

```bash
./model/sm120/runtime/build/sm120-engine run <lowered.txt> [--arrays-dir <dir>]
./model/sm120/runtime/build/sm120-engine occupancy <lowered.txt> [--arrays-dir <dir>]
```

- `--arrays-dir` sets the root directory used to resolve `v4` binary `array` paths (default: the parent directory of `<lowered.txt>`, or `"."` if `<lowered.txt>` has no directory component).
- `run` prints a compact single-line JSON object matching schema `andante.sm120.engine-output.v2` (including `stalls.memory_queue` and the `memory` summary) to stdout and exits `0`.
- `occupancy` prints a compact single-line JSON object matching schema `andante.sm120.occupancy.v1` (`{"schema":"andante.sm120.occupancy.v1","templates":[{"occupancy":N,"limit":"..."}]}`) to stdout and exits `0`.
- On invalid CLI arguments, malformed lowered files, missing/corrupted arrays, unlaunchable templates, runtime bounds/panel violations, or simulation deadlock (`deadlock at cycle <c>: <reasons>`), both commands print a one-line message to stderr and exit `2`.

## Layout & Invariants

- **`Makefile` / `build.sh`:** Standard-library-only C++17 builds for `sm120-engine` and `sm120-engine-tests` (`Makefile` preserves `-std=c++17` even when `CXXFLAGS` is overridden on the command line).
- **`sha256.hpp`:** Dependency-free FIPS 180-4 incremental SHA-256 implementation with non-mutating `final_bytes()` / `final_hex()`.
- **`lowered.hpp` / `lowered.cpp`:** Strict reader for both `andante.sm120.lowered.v3` and `andante.sm120.lowered.v4`, enforcing cross-version record/field separation, 23-field `profile`, 21-field `memory`, `interval <graph_launch>`, binary `arrays` loading (relpath segment/symlink rejection, exact byte size, SHA-256 verification, little-endian `i32`/`i64`), non-overlapping 256B-aligned buffers up to `2^47`, per-lane and bulk (`32..1024` bytes) alignment, static reachability (`max_count == 0`, `max_lanes == 0`), overflow-free 128-bit `IndexSpec` / affine / `gather` buffer bounds checks, `SlotSpec` bounds `[0, panel_slots)`, and `panel_commit` bounds. Calling the 3-argument `parse_lowered_stream(in, out, err)` without an `arrays_dir` accepts empty-array streams and rejects `v4` streams declaring binary arrays.
- **`memory/l2.hpp` / `memory/l2.cpp`:** Integer-only sectored L2/DRAM model (`L2Cache`) with `linear` and `xor7` hashing, per-partition lookup queues, MSHRs (up to 1,024), merge limits, drain calendars, per-partition write-back completion buffers (`l2_writeback_entries`), per-sector byte-mask writes, write-back counting each dirty sector once, per-(channel, bank) DRAM open-row tracking (`dram_row_miss_q16`), per-channel FR-FCFS `dram_row_window` batching with expiry pruning, q16 DRAM channel tails, sparse channel/bank fallback, and backpressure retry cycle calculation.
- **`engine.hpp` / `engine.cpp`:** Six-phase event engine with `graph_launch` earliest-launch gating, q16 fractional CTA dispatch cadence, per-partition register allocation/scheduling, barrier release delay, static and dynamic/`0`-count loops, dynamic `lanes` (`active_lanes == 0` zero-sector path), `gather` divmod evaluation + runtime bounds checks, bulk and per-lane `cp_async` coalescing, CTA `panel_slots` lifecycle (`panel_acquire`, `panel_commit`, `panel_wait`, `panel_release`) with commutative Phase 1 events and stale-generation immunity, per-SM circular FIFO request ports, `memory_queue` stall accounting (`issued > dependency > barrier > memory_queue > unit_busy > issue_slot`), flat `PendingMemOp` pooling and hoisted hot-loop scratch buffers, bounded memory instantiation, and exact event-skipping.

## Not Modeled Yet

- `atomic`, `shuffle`, `shared_load`, `shared_store`, and L1 data caching remain unsupported and rejected.
