# SM120 native capture and reconstruction

This package implements the first change of the RTX 5090 native model plan:
the untimed capture contract, endpoint manifest and independent bundle reader.
It verifies captured selections, page tables, producer boundaries and
address-stream totals using only Python 3.10+ and the standard library. There is
no timing model yet.

```bash
python3 -B -m model.sm120 endpoints
python3 -B -m model.sm120 check "$BUNDLE" ["$REPORT"]
python3 -B -m unittest discover -s model/sm120/tests -t .
```

Choose a new file for `REPORT`, or pass `-` (or omit it) to print the JSON
report to stdout. Writing to a file opens with mode `x` and refuses to overwrite
an existing report.

## Scope

Capture bundles record trace-conditioned selections, page tables, valid counts
and stage boundaries from one native execution without timestamps, SM placement,
cache outcomes or profiler counters. Native exporters live under
[`experiments/level2-sm120/e04-validation/native/`](../../experiments/level2-sm120/e04-validation/native/).
The independent reader in this package never imports driver, backend or
reference code, and the exporter never computes physical addresses.

## Package layout

| Path | Role |
| --- | --- |
| [capture.md](capture.md) | Authoritative untimed capture schema, workload invariants and report fields |
| [endpoints.json](endpoints.json) | Stage sequences, array producers/consumers and endpoint status per workload |
| [ir/](ir/) | Strict binary bundle writer and reader (`write_bundle`, `read_bundle`) |
| [frontend/](frontend/) | Independent CSA and MSA contract checks and address/sector reconstruction |
| [tests/](tests/) | Pure-Python fixture generators, mutation checks and CLI smoke tests |
| `runtime/` *(future)* | C++17 event queue, SM admission and memory path added in later milestones |
| `profiles/` *(future)* | Frozen RTX 5090 board profile and probe provenance added in later milestones |
