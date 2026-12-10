# SM120 C++17 Event Engine

This directory contains the C++17 event-driven execution engine for Stage 1 of the RTX 5090 (`sm_120`) native model, implementing the contract in [../engine.md](../engine.md).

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

- `run` prints a compact single-line JSON object matching schema `andante.sm120.engine-output.v1` to stdout and exits `0`.
- `occupancy` prints a compact single-line JSON object matching schema `andante.sm120.occupancy.v1` (`{"schema":"andante.sm120.occupancy.v1","templates":[{"occupancy":N,"limit":"..."}]}`) to stdout and exits `0`.
- On invalid CLI arguments, malformed lowered files, unlaunchable templates, or simulation deadlock (`deadlock at cycle <c>: <reasons>`), both commands print a one-line message to stderr and exit `2`.

## Invariants

- **Strict lowered input only:** The runtime consumes only integer records in `andante.sm120.lowered.v1` and contains no workload registry or labels.
- **Exact six-phase cycle semantics:** Every processed cycle executes (1) completions, (2) CTA retirement and grid completion, (3) grid launch readiness, (4) CTA dispatch, (5) barrier release, and (6) partition issue (with pre- and post-grant zero-cost steps).
- **Shared per-SM admission & per-partition register ledger:** All grids share one ledger per SM holding free `blocks`, `warps`, and `smem` SM-wide plus free registers per partition (`regs_per_sm / partitions`, which must divide evenly). At admission, warps are tentatively placed in index order onto the partition with the most free registers (ties to lowest partition index), committed atomically, and scheduled on the partition holding their registers. Retired CTAs leave the resident count in Phase 2 (`peak_resident_ctas` excludes them), while their SM and per-partition register resources return at the end of the retirement cycle so they become available on the next cycle.
- **Bounded memory:** Grids keep only $O(1)$ counters; only currently resident CTAs, active warps, and pending events are instantiated.
- **Exact event-skipping stall accounting:** When no grant, retirement, dispatch throttling, or barrier closure forces `now + 1`, the engine jumps directly to the minimum scheduled future event (`next_event`). Across `[now + 1, next_event - 1]`, every unfinished resident warp remains in a constant skippable state (`launch`, `dependency`, `barrier`, or `unit_busy`), so multiplying by `next_event - now - 1` produces bit-for-bit identical totals to cycle-stepped execution.

## Not Modeled Yet

- Memory operations (`load`, `store`, `cp_async`, `atomic`, `shuffle`) and the sector cache / global memory return path (`runtime/memory/`) are outside Stage 1 and are rejected prior to lowering.
