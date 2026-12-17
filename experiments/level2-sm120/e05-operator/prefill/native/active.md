# Native controls with independent resident requests

Run [active.py](active.py) with the immutable source bundle produced by
[stage.py](stage.py). Follow the [source download](README.md#prepare-the-sources) and [native environment](README.md#gpu-environment) setup.
Keep the runner beside the bundle so the source inventory remains unchanged.

```sh
native=experiments/level2-sm120/e05-operator/prefill/native
python3 -B "$native/stage.py" --sglang "$RUN/triton_sparse_mla_prefill.py" --output "$RUN/package4"
cp "$native/active.py" "$RUN/"
python -u -B "$RUN/active.py" --mode check --output "$RUN/check" \
  --context 131072 262144 524288 --max-b 2 --repeats 2
```

Each request owns a prepared 1,024-row suffix, index history, main KV,
outputs and graph storage. Fixture i uses seed `713 + offset + 97i` for CSA
or `20261210 + offset + 97i` for DSA. With the default `--seed-offset 0`,
fixture zero matches the single-request control. Save the actual seeds
and freeze a disjoint range before a holdout run. Offsets 0 and 100000
are development inputs. Exclude both ranges from holdout selection.
CSA uses compact local storage for the union of reachable windows plus
the compressed history. Its fixture seed also changes synthetic projection
weights. All preparation and independent eager checks occur before replay.

Use `--alternate` to cycle two banks of B private histories across B active
slots. Slot s alternates fixtures `2s` and `2s+1`. This reserves **2B**
resident fixtures, including both sets of graph storage, but produces B
requests per pass. Without that flag, slot s repeats fixture s. Both
schedules use the same bank ordering.

```sh
python -u -B "$RUN/active.py" --mode check --alternate --seed-offset 100000 \
  --context 131072 --max-b 2 --repeats 8 --output "$RUN/alternate"
python -u -B "$RUN/active.py" --mode check --context 524288 \
  --max-b 32 --output "$RUN/long-sweep"
```

## Scheduling and checks

Both schedules use the same two graphs per request. The first computes
fresh IDs. The second maps them where required and performs actual attention
through the final BF16 stores and required CSA base-2 LSE. Serial execution
queues both graphs on one stream. The second schedule allows overlap across
requests. One producer stream records a ready event per request. A single
consumer stream waits for that event, runs the second graph and records
consumption. Before starting the next pass through a slot, the producer
waits for the previous reader of that slot, even when the next history
lives in the other bank. A final join covers every outstanding output.
There is no host synchronization inside the repetition loop.

Both schedules must regenerate poisoned IDs, mappings, attention and CSA LSE
bit-for-bit after one pass through the first bank and after a repeated
window through all banks. The checks observe the last writes to each bank.
Each request passes the same independent references as [capture.py](capture.py).
The runner rejects identical ID or output hashes across the resident set.

## Capacity and later measurement

Sweep the prefixes of B = 1, 2, 4, 8, 16, 32 in order. Before adding each
request, release unused allocator cache. For m remaining fixtures needed
at the target B, budget the largest observed incremental PyTorch preparation
peak plus `(m - 1)` times the largest resident increment. Reserve an additional
10% of visible device memory. Stop that sweep and record `capacity_stop` if
free memory cannot cover both terms and the reserve. The first request has
no prior peak. This guard includes the validation workspace. Treat actual
allocation or backend errors as failed runs.
Run the full sweep in check mode first and retain each capacity limit.

Only use measurement mode on a designated physical RTX 5090. The capture
gate requires its expected UUID, 170 SMs, the matching product and capability.
Use separate output directories for the two window sizes. The command
below uses development seeds. To evaluate a frozen holdout, supply its
distinct `--seed-offset` to both runs and retain the same scheduling policy.

```sh
for repeats in 8 32
do
  python -u -B "$RUN/active.py" --mode measure --uuid "$EXPECTED_UUID" \
    --context 131072 262144 524288 --max-b 32 --repeats "$repeats" \
    --output "$RUN/active-$repeats"
done
```

Each schedule warms up for ten passes. Record 21 pairs in alternating
order with device events around the full window and telemetry around
the series. Each interval covers B × 1,024 × repeats completed rows,
including graph submission gaps visible on the GPU timeline. Retain the
raw intervals and compare only common feasible counts. Both modes
cycle resident inputs. They exclude new history preparation, request
replenishment and inter-layer work. They cannot establish a steady-state
plateau or offload speedup. Two streams permit overlap. Demonstrating
simultaneous kernel execution requires a separate trace.
