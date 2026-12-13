# SM120 native capture and timing engine

For the [five-profile SRAM-CIM architecture](../../doc/andante-sm120/README.md), use
`CIM_PROFILES` and the [E7 request scheduler](../../experiments/level2-sm120/e07-design-space/README.md#request-throughput).
The [selected 512 Ki comparison](../../experiments/level2-sm120/e07-design-space/README.md#selected-512-ki-comparison)
uses [compare_throughput](prefill.py) to check the serial stage estimate and
compare the scheduled completion rate with the measured RTX 5090 pipeline.
For the earlier conditional B1, P2 and P3 prefill study, see the
[experiment and scheduling assumptions](../../experiments/level2-sm120/e05-operator/prefill/README.md).
The `prefill` command shares this executable and uses a separate tile protocol.
The native plan and memory model below remain available for focused checks.

This package implements the untimed capture contract and the core + global memory execution model for the RTX 5090 native model:

- **Untimed capture validation** ([capture.md](capture.md), [endpoints.json](endpoints.json)): checks trace-conditioned selections, page tables, producer boundaries and reconstructed address-stream sector totals without timing.
- **Execution plan, board profile, lowering and timing prediction** ([engine.md](engine.md), [memory.md](memory.md)): validates `andante.sm120.plan.v3` and `andante.sm120.plan.v4` execution plans and `andante.sm120.profile.v3` board profiles, computes CTA admission and per-partition occupancy, lowers plans to label-free integer records (`andante.sm120.lowered.v3` / `v4`) and runs the C++ event engine (`andante.sm120.prediction.v2`).
- **Global memory path** ([memory.md](memory.md)): models virtual buffer placement, affine and gathered address bounds/alignment checks, dynamic lane counts, asynchronous panel copies (`cp_async`), per-instruction 32-byte sector coalescing, partial-sector store masks, the q16-paced SM request port, sectored L2 lookup/MSHR/write-back/drain service and bank/row-aware FR-FCFS DRAM channel transfers.

Everything in the Python layer uses only Python 3.10+ and the standard library.

```bash
python3 -B -m model.sm120 endpoints
python3 -B -m model.sm120 check "$BUNDLE" ["$REPORT"]
python3 -B -m model.sm120 occupancy "$PLAN" "$PROFILE" ["$OCCUPANCY"] [--arrays-dir "$DIR"]
python3 -B -m model.sm120 lower "$PLAN" "$PROFILE" ["$LOWERED"] [--arrays-dir "$DIR"]
python3 -B -m model.sm120 predict "$PLAN" "$PROFILE" ["$PREDICTION"] [--arrays-dir "$DIR"]
python3 -B -m unittest discover -s model/sm120/tests -t .
```

For `check`, `occupancy`, `lower` and `predict`, omit the output path or pass `-` to print to stdout. Writing to a file opens with mode `x` and refuses to overwrite an existing file.

## Scope

- **Capture bundles** record trace-conditioned selections, page tables, valid counts and stage boundaries from one native execution without timestamps, SM placement, cache outcomes or profiler counters. Native exporters live under [`experiments/level2-sm120/e04-validation/native/`](../../experiments/level2-sm120/e04-validation/native/).
- **Execution plans and board profiles** strip labels, array IDs, buffer IDs, template IDs and grid IDs before timing. Array and buffer indices follow sorted IDs, template indices follow first reference in `grids`, grid indices follow list order, unit indices follow sorted profile unit names, and per-role dependency tokens are lowered to flat integer slots. `load`, `store` and (`v4`) `cp_async` model global memory; `atomic`, `shuffle`, `shared_load` and `shared_store` remain rejected with their template ID, role index and op path.

## Package layout

| Path | Role |
| --- | --- |
| [capture.md](capture.md) | Authoritative untimed capture schema, workload invariants and report fields |
| [endpoints.json](endpoints.json) | Stage sequences, array producers/consumers and endpoint status per workload |
| [engine.md](engine.md) | Authoritative plan, profile, lowered IR, occupancy and engine semantics contract |
| [memory.md](memory.md) | Authoritative global memory, coalescing, L2 and DRAM model contract |
| [ir/](ir/) | Capture bundle reader/writer (`bundle.py`), profile validator (`profile.py`), plan validator and occupancy (`plan.py`), deterministic lowering and lowered reader (`lower.py`) |
| [frontend/](frontend/) | Independent CSA contract checks (`csa.py`), Stage 2 CSA consumer schedule compiler (`csa_schedule.py`) and reusable schedule builders (`templates.py`) |
| [predict.py](predict.py) | Prediction runner invoking `runtime/build/sm120-engine` and emitting `andante.sm120.prediction.v2` |
| [profiles/](profiles/) | Profile schema rules and provenance requirements |
| [tests/](tests/) | Pure-Python capture tests, plan/profile/lowering/occupancy/memory validation tests, template tests and engine parity tests |
| [runtime/](runtime/) | C++17 event engine (`sm120-engine`) consuming `andante.sm120.lowered.v3` and `andante.sm120.lowered.v4` |
