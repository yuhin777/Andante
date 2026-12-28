# E5. V11 Ports projection

Estimate the [prepared sparse batch](../../README.md#prepared-input-sparse-attention-batch-speedup)
with [V11 Ports](../../../sm120/model/v11/README.md). Keep the same eight
private requests, input offset and 1,024-row suffix across all three arms.
The 170 SMs and 170 dedicated Indexers are simulated. [E4](../e4-operator/README.md)
measures the single-stream Native comparator on an RTX 5090. At 128 Ki use
the supplemental B=8 measurement. The four-policy B=4 anchor has a different
batch size.

## Reproduce both schedules

From the repository root with Python 3.11+, Make and C++17, point `MAIN`
at the checkout with the original [archive](../../archive-ids.md). Use a
fresh output directory. No GPU is required.

```sh
e5=experiments/level2-sm120/e5-projection
python3 -B "$e5/test_projection.py"
python3 -B "$e5/run.py" "$MAIN/experiments/level2-sm120" "$PWD/build/e5" --workers 2
```

[Study](../../../sm120/model/replay.py) verifies the service inputs,
calibration, Native measurements and per-case KV maps against their
recorded hashes. It consumes the original B=8 Native times from the
serial sweep. No earlier Andante prediction enters either schedule.
The [standalone model](../../../sm120/model/README.md#run-the-model)
can also replay one case.

- `serial/` and `async/` contain raw timelines and a case table for each
  schedule. Serial waits for each consumer to retire before admitting
  another request. Async permits overlap across independent requests.
  Both use the same shared heap, traffic model and timing parameters.
- `by-offset.csv` contains seven workloads at four lengths and three
  offsets each. Divide Native by Serial, Serial by Async and Native by
  Async within each triple. A ratio below one indicates a slowdown.
- `summary.csv` reports the median of the three ratios for each shape.
  The medians need not multiply. Preserve offsets and slowdowns when
  reporting the geometric mean across the 28 shapes.

This matrix reuses request zero's Main map for all eight requests. Keep
the [E9](../../level4-serving/e9-serving/README.md) component study and
its per-request maps separate. Concurrent service may underpredict
Attention slowdown under high pressure. Use the [validation notes](../../../sm120/model/v11/README.md)
to bound the claims.
