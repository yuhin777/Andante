# Fixed external service

The default is the E12 two-request, four-row diagnostic. Keep each request's full index and eight attention heads. The adapter changes only the simulation host. It never changes an RV64 image, device state machine or counter. Use a fresh Linux checkout, the same Vortex tree and the same RV64 toolchain as E12.

```bash
src=experiments/level3-rtl/e13-ppa/service
JOBS=3 ARMS=0 RATIOS='1/1 5/4 3/2' "$src/run.sh"
python3 -B "$src/audit.py" service /path/to/frozen/e12/out
```

To exercise the 32 Ki CSA case with 16 rows per request and all eight batches of eight attention heads, use a separate directory and the matching E12 matrix archive. The shape, input, code and reference logs must match this larger case.

```bash
CSA64=1 JOBS=5 ARMS=0 RATIOS='1/1 51/50 21/20 11/10 5/4' "$src/run.sh"
python3 -B "$src/audit.py" service /path/to/matrix/out --csa64
```

Let the shared service frequency be the slower of the two candidate frequencies. It may also be a lower external limit if both arms are replayed. Set `CORE_NUM/CORE_DEN = core frequency / service frequency` as a positive rational at least one. In the example the enabled cluster runs at the service frequency and the native cluster runs at the swept ratios. With a faster enabled device, use `ARMS=1` and optionally set `ACTIVE_MODES='idle serial mixed'`. The audit's cross-arm ratio always uses the **other** arm at 1/1. For a common external frequency below both cores, compare each arm's `service_ticks` directly.

External slot `k = floor(core_tick × CORE_DEN / CORE_NUM)` starts on its first eligible core edge. AR, AW and W use the original 4/5, 6/7 and 2/3 availability patterns, advancing once per slot. Missed offers expire. Read and write delays start on the actual accepted AR or paired AW/W edge. Round the ID-dependent delay up to a whole number of core edges. Each return channel may start at most one new response per slot, including when a response first becomes due inside that slot. Hold asserted VALID until READY. The eligibility time is never early. The unloaded response quantization is less than one core period. Waiting for backpressure, arbitration or a used return slot adds to it. An AXI beat still carries 64 B. Host register accesses continue at core frequency.

Keep the identity run at 1/1. The auditor checks the entire log reduction, all non-wall counters, program and input hashes, and every output buffer at this ratio. For other clock ratios, verify the same numerical, launch and traffic invariants and report any raw hash differences. A frequency sweep is a sensitivity until matched physical timing and electrical checks support the chosen clocks. The replay does not model PHY overhead, DRAM scheduling, synchronizer latency or a board clock.
