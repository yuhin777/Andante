# V7 service probes

These probes calibrate a prepared-input projection. Preserve both stock
hardware and modeled results. The [control](control.cu) is a request
graph surrogate for a hypothetical extension and includes no new ISA.
Use the [prepared bundle](prepared.md) without changing its manifest.
Run on the reserved RTX 5090 in the same environment as the four-arm
measurement. Verify the physical device, CUDA and package inventory and
a clean reservation first. Set `bundle`, `uuid` and an unused `out`
outside the bundle. From this directory run the following commands.

```bash
set -euo pipefail
mkdir "$out"
nvcc -O3 -std=c++17 -arch=sm_120 control.cu -o "$out/control"
for i in 1 2 3; do "$out/control" >"$out/control$i.csv"; done
probes=../../../e04-validation/native/probes
for kind in launch memory; do
    nvcc -O3 -std=c++17 -arch=sm_120a -Xcompiler -Wall \
        "$probes/probe_$kind.cu" -o "$out/probe_$kind"
    "$out/probe_$kind" >"$out/${kind}_probe.csv"
done
python3 -B solo_service.py "$bundle" "$out/conditions" --uuid "$uuid" --offset 400000
python3 -B validate_curve.py "$bundle" "$out/mistral" --context 131072 \
    --workload mistral --uuid "$uuid" --offset 400000
python3 -B validate_curve.py "$bundle" "$out/glm" --context 262144 \
    --workload glm --uuid "$uuid" --offset 400000
```

* For each B, compare the submission graph with a chain that adds a
  handoff kernel per request. Verify every tile descriptor and request
  notification. Alternate arm order across 101 timed pairs per repetition.
  Use the median chain event time at B. Keep the submission-only time,
  host timings and quantiles separate. Differences near timer resolution
  need not be monotone. Never charge both graphs or add host synchronization
  to a device event interval.
* From validated memory probes take the medians of `read_cg_mib16_c170_w16`
  and `read_cg_mib512_c170_w16`. These read streams supply the effective
  L2 and DRAM capacities for the combined read/write model. Writes use
  the same budget. No cache hit rate follows from the timing probes.
* [Solo conditioning](solo_service.py) rechecks the original marked service
  and the unmarked consumer following indexing or preparation. The latter two
  use identical event locations and consumer graphs on one stream. Cycle
  arm order for 21 rounds after 12 warmups. The comparison varies the
  predecessor and its cache and clock state. It cannot attribute a duration
  change to a particular cache without hardware counters.
* [Native validation](validate_curve.py) measures every prefix of 16 private
  requests, using the original single-stream graph and two-stream control.
  Check every prepared input, ID, mapped address, output and LSE after
  poisoning and replay. Keep these two diagnostic curves separate from the
  earlier four-arm capture and the two anchors used to predict each policy.
* Use the [direct layout study](direct.md) to measure the cost of writing
  canonical inputs. The [stock pressure experiment](pressure.md) challenges
  the contention assumption. A stock scan occupies SM resources. Its slowdown
  cannot be charged to the private indexer's memory interface.

## Counter transfer

Use [solo_counters.py](solo_counters.py) with Nsight Compute application
range replay, cache and clock control disabled. Capture the L2 read and
write sector sums and the DRAM read and write byte sums in
[pressure_ncu.py](pressure_ncu.py). Use one warmed replay of Mapping and
Attention per range. Order inputs and range IDs identically. Preserve
counter permission errors, rejected input digests and any incomplete runs.

Supply a JSON object indexed by `offset/length/profile`. Each entry has
the prepared bundle manifest digest in `bundle`, the target run's digest
in `raw_sha256` and the matching request-zero record in `request`.
Use a fresh output path. Supply the frozen target address directory to a
proxy board if seeded generation differs. Verify both the candidate digest
and physical support digest against the target, then verify all output
bytes against the proxy's own eager output. Keep the original device and
address-matched device labeled separately. Read count times 32 converts
L2 sectors to bytes. Do the same for writes before summing. Keep the
[transfer limitations](../../../../../doc/sm120/grid-service.md) with any
result.
