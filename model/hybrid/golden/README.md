# Golden model oracles

These files are numerical regression baselines for the hybrid model. Each one
pins model outputs only, such as predicted cycles, simulation summaries and
input hashes. They contain no measured, held-out or profiled times, and no
request bodies. `model/hybrid/test_golden.py` checks them. Integers must match
exactly. Floats must have exactly the same `repr`, with no tolerance, because
the model is deterministic on stdlib Python.

All oracles were generated from a clean `git archive` export of source revision
`0ab0945` (recorded as `source_revision` in each file).

- `dag_cases.json` pins the full `SimulationSummary` of 18 `execute_dag`
  scenarios on the `rtx5090_sm120` profile with a synthetic calibration card.
  `dag_scenarios()` in the test module defines the scenarios. They cover double
  buffering at depths 1 and 2, heterogeneous CTA balance, the Andante K64
  indexer with attention on the base and extension boards, L2 fit, low
  associativity and eviction chains, non-dividing DRAM transfer sizes, a fan-in
  DAG with kernel and cooperative launches, sector-gather access patterns,
  graph-node launches, selector and index modes, an on-chip pinned buffer, and
  multi-wave occupancy. `andante_pools` marks the scenarios whose output
  depends on the Andante extension pools.
- `synthetic.json` pins `core.evaluate` (prediction and analysis) for a
  synthetic CSA request built from the `workloads/csa/test_baseline.py` and
  `test_software.py` fixtures (software arms B0 and B1), and for a synthetic
  Copy request. No committed fixture provides verified P2 and P3 replays, so
  the joint CSA path is pinned at the composition functions
  (`architecture.timeline`, `distribute`, `critical_path`, `break_even` and
  `attribution`) instead.
- `csa_study.json` and `copy_study.json` pin `(case, design, method, cycles)` for
  the archived production requests in the main checkout's local
  `experiments/` directory, together with the request file hash, request and
  calibration digests, and the hardware hash. These tests skip unless the
  archive is reachable through `ANDANTE_EXPERIMENTS` or the default local path.
  They check the request file hash before comparing cycles.

To regenerate, run `python3 -B -m model.hybrid.test_golden --regenerate` from
the repository root. Any change that regeneration produces is a change in
model output. Justify each one in the round README before committing it.

A passing oracle shows that the model output has not changed since the pinned
revision. It does not show that the model matches the hardware.
