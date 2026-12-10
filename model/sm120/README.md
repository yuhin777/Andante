# SM120 native capture and Stage 1 engine

This package implements Stage 0 and Stage 1 of the RTX 5090 native model:

- **Untimed capture validation** ([capture.md](capture.md), [endpoints.json](endpoints.json)): checks trace-conditioned selections, page tables, producer boundaries and reconstructed address-stream sector totals without timing.
- **Stage 1 plan/profile validation, lowering and timing prediction** ([engine.md](engine.md)): validates `andante.sm120.plan.v1` execution plans and `andante.sm120.profile.v1` board profiles, computes CTA admission and occupancy, lowers plans to label-free integer records (`andante.sm120.lowered.v1`) and runs the C++ event engine (`andante.sm120.prediction.v1`).

Everything in the Python layer uses only Python 3.10+ and the standard library.

```bash
python3 -B -m model.sm120 endpoints
python3 -B -m model.sm120 check "$BUNDLE" ["$REPORT"]
python3 -B -m model.sm120 occupancy "$PLAN" "$PROFILE" ["$OCCUPANCY"]
python3 -B -m model.sm120 lower "$PLAN" "$PROFILE" ["$LOWERED"]
python3 -B -m model.sm120 predict "$PLAN" "$PROFILE" ["$PREDICTION"]
python3 -B -m unittest discover -s model/sm120/tests -t .
```

For `check`, `occupancy`, `lower` and `predict`, omit the output path or pass `-` to print to stdout. Writing to a file opens with mode `x` and refuses to overwrite an existing file.

## Scope

- **Capture bundles** record trace-conditioned selections, page tables, valid counts and stage boundaries from one native execution without timestamps, SM placement, cache outcomes or profiler counters. Native exporters live under [`experiments/level2-sm120/e04-validation/native/`](../../experiments/level2-sm120/e04-validation/native/).
- **Execution plans and board profiles** strip labels, template IDs and grid IDs before timing. Template indices follow first reference in `grids`, grid indices follow list order, unit indices follow sorted profile unit names, and per-role dependency tokens are lowered to flat integer slots. Memory operations (`load`, `store`, `cp_async`, `atomic`, `shuffle`) are rejected with their template ID, role index and op path until the memory path is added.

## Package layout

| Path | Role |
| --- | --- |
| [capture.md](capture.md) | Authoritative untimed capture schema, workload invariants and report fields |
| [endpoints.json](endpoints.json) | Stage sequences, array producers/consumers and endpoint status per workload |
| [engine.md](engine.md) | Authoritative Stage 1 plan, profile, lowered IR, occupancy and engine semantics contract |
| [ir/](ir/) | Capture bundle reader/writer (`bundle.py`), profile validator (`profile.py`), plan validator and occupancy (`plan.py`), deterministic lowering and lowered reader (`lower.py`) |
| [frontend/](frontend/) | Independent CSA and MSA contract checks and address/sector reconstruction |
| [predict.py](predict.py) | Prediction runner invoking `runtime/build/sm120-engine` and emitting `andante.sm120.prediction.v1` |
| [profiles/](profiles/) | Profile schema rules and provenance requirements |
| [tests/](tests/) | Pure-Python capture tests, plan/profile/lowering/occupancy validation tests and Stage 1 engine tests |
| [runtime/](runtime/) | C++17 event engine (`sm120-engine`) consuming `andante.sm120.lowered.v1` |
