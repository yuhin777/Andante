# E7. Two-core ASIC area, timing and power

Compare the [current Native and Andante profiles](../README.md#hardware-configuration)
at the same nominal 3,333 ps period. Generate the SRAM catalog from the
[active bindings](../../../openbpu4/asic/README.md). Native has 111 macros.
Andante adds nine per core, including two synchronous 1,024 × 104-bit
heap banks with independent 52-bit writes. The same two K64 lanes serve
scoring and Native arithmetic in each Andante core.

## Check the build inputs

From the repository root use Python 3.11+, a C++17 compiler, the
[pinned NeuroSim sources](../../../openbpu4/asic/neurosim/) and the
[FPU recipe](../../../openbpu4/tools/README.md). Choose new directories
outside the archived runs. The fixture tests exercise staging, changed
inputs and incompatible catalogs. They do not measure hardware.

```sh
e7=experiments/level3-rtl/e7-asic
python3 -B "$e7/test_pair.py"
python3 -B openbpu4/asic/memory.py "$OUT/models" --source "$NEUROSIM"
python3 -B "$e7/run.py" stage "$OUT/check" --banks "$OUT/models/banks.json"
python3 -B "$e7/run.py" check "$OUT/check"
```

The [driver](run.py) uses one FPU for both arms. To supply a trusted
build, add `--fpu FILE --fpu-sha256 SHA256` to stage or run. Each job
records its RTL manifest, bound SRAM sources and scenario. Check the
input hashes against the checkout and preserve both jobs with the run.

## Synthesize and screen timing

Use a reserved Linux ASIC host and the [pinned tools and libraries](../../../openbpu4/asic/technology.py).
Run the command below from the same revision. It stages a fresh pair,
maps each full cluster, runs STA, applies the common repair flow and
repeats STA. Keep the initial and repaired reports, including every
failed screen. A successful pair writes `summary.csv` with each final
netlist hash, area, macro inventory, setup slack and hold slack. These
are nominal pre-layout estimates.

```sh
python3 -B "$e7/run.py" run "$OUT/pair" --banks "$OUT/models/banks.json"
```

## Power and activity

Supply a separate gate-level SAIF with the generating netlist hash and
scope for each final graph. For example, after generating Native activity
on the exact closed graph, run

```sh
(cd "$OUT/pair/native/closed" && python3 -B flow.py power "$NATIVE_SAIF" "$SCOPE" "$NETLIST_SHA256")
```

Archive each activity report before pricing another window. Check the
annotated pins, clock period and lifetime. The logic report excludes
SRAM. Use [memory.energy_pj](../../../openbpu4/asic/memory.py) for each
physical bank's reads, writes, enabled bits, concurrent accesses and
standby. Count only enabled halves of the heap. Account separately for
scorer distribution wires and any unmodeled clock or interconnect cost.

For the representative energy window, use two CSA requests at 24 Ki with
four rows, Top-512 and 16 of 64 Main heads. Match input, service and
Main binary. Include both complete requests, synchronization and drain.
Retain Total Energy and the clock-running idle baseline for each arm.
Subtract that arm's idle power times its own pair duration before dividing
by two for active energy per request. Report total cluster energy only
with matching logic, memory and wire evidence. Staging and STA cannot
supply activity. Use [the original checkout](../../archive-ids.md) for
the old sealed C2 captures and their gate-level replay.
