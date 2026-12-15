# E4 · RTX 5090 CSA instruction and native checks

Use FlashGPU-Sim for short instruction replays and independent native runs
to check the workload and its numerical outputs. The [E7 comparison](../../../e07-design-space/README.md#selected-512-ki-comparison)
uses the measured E5 pipeline.

Use an absolute, new run directory under the main checkout's
`experiments/level2-sm120/e04-validation/results/<run-id>/`. Preserve the
source revisions, build hashes, environment, commands and results there.
Use separate scratch directories for simulation and native execution.
Collect both sets of outputs before removing scratch.

## 1. Build and replay in the simulator

Follow the [publication prerequisites](../../../../../tools/flashgpu-sim/rtx5090/README.md#build-the-publication-runtime).
Use Linux and Python 3.10 or newer. Set `FI` to FlashInfer at
`4f3c43cf9029a5028fb0b8e039e91f75b44d6fee` with its submodules.
Set `OBJECT` to the registered `attention.o`, `CAP` to the full
[seed-713 capture](../sparse/), and `HOLDOUT` to the
[seed-642807 fixture](../rtx5090-joint/release-forward.md) with its
`ref-q84` and `ref-q86` directories. The archived seed-713 inputs originate
on SM120 and serve only as a functional oracle. Use RTX 5090 geometry for all timing probes.

Run from the repository root with `R` set to an existing absolute scratch
directory. The commands create fresh subdirectories. The simulator must
resolve both CUDA API libraries to the selected build.

```bash
set -eo pipefail
V="$PWD/experiments/level2-sm120/e04-validation/rtx5090"
C="$V/csa"
bash tools/flashgpu-sim/build.sh rtx5090-csa "$R/build"
bash "$V/sparse/build.sh" --object "$OBJECT" "$R/apps"
bash "$C/build.sh" "$FI" "$CAP" "$R/build" "$OBJECT" "$R/modules"
bash "$C/run.sh" "$R/build" "$R/modules" "$CAP" "$R/joined" 2
bash "$C/waves.sh" "$R/build" "$R/apps/attention_sim" "$HOLDOUT" "$R/waves"
```

The resident driver uses the [shared SM120 launchers](../../../../../sm120/kernels/csa/). It accepts an even query prefix from 2 to 1,024. It preserves
the prepared operand extents, causal origin, page tables, pools and device
code. The host limits the row count and CTA grids. The default two-row
case exercises one complete query block. The observer records the first
K64 start and tracks each BF16 byte through the shader store acknowledgment.
The checker requires all six ordered kernels, causal bounds, class masks,
exact IDs, counts, lengths and both slot lists. Every BF16 value must be
finite and within `0.005 + 0.03 × abs(reference)`, with relative RMS below
0.05. The wave checker also validates the raw native BF16 and LSE references.

For the shared-address regression, compile [shared-offset.cu](shared-offset.cu)
with the same toolkit and run it in a fresh copy of the sparse profile.
Check the printed lane count, failed lanes and high-address control.

```bash
nvcc -std=c++17 -O3 -cudart shared -gencode arch=compute_120a,code=sm_120a \
    -gencode arch=compute_120a,code=compute_120a "$C/shared-offset.cu" -o "$R/probe"
cp -R "$R/build/sparse-5090" "$R/offset"
(
    cd "$R/build/simulator"
    source setup_environment
    sha256sum -c "$R/build/runtime.sha256" "$R/build/runtime-tools.sha256"
    cd "$R/offset"
    "$R/probe" >simulation.log 2>&1
)
```

The output observer accepts single-write buffers and aligned 8- or 16-byte
vector stores contained in one 32-byte sector. For those stores the simulator
marks only the leading scalar per lane. The observer recovers each active
lane's vector width at its original ACK without changing memory traffic.
Run [vector-store.cu](vector-store.cu) twice. The full case must acknowledge
every byte. With the last lane masked, half of the last sector stays unwritten
and the observer must withhold completion. Both tests check the data as well.

```bash
nvcc -std=c++17 -O3 -cudart shared -gencode arch=compute_120a,code=sm_120a \
    -gencode arch=compute_120a,code=compute_120a "$C/vector-store.cu" -o "$R/vector"
(
    cd "$R/build/simulator"
    source setup_environment
    for tag in full hole; do
        cp -R "$R/build/sparse-5090" "$R/vector-$tag"
        cd "$R/vector-$tag"
        args=()
        if [[ $tag == hole ]]; then args+=(--hole); fi
        LD_PRELOAD="$R/modules/observe.so" "$R/vector" "${args[@]}" >simulation.log 2>&1
    done
)
```

## 2. Measure native execution

Use the [Level 1 environment](../../../../level1-rtx5090/) with the same
FlashInfer revision, PyTorch 2.13.0+cu130, Triton 3.7.1, pynvml and NumPy.
The collector checks for the full 170-SM configuration. Use an idle GPU,
keep Python assertions enabled and set `R` to an existing absolute run directory.

```bash
C="$PWD/experiments/level2-sm120/e04-validation/rtx5090/csa"
E1="$PWD/experiments/level1-rtx5090/shared-baseline"
for h in 128 256 512; do
    python "$C/execute.py" --baseline "$E1" --length-k "$h" \
        --output "$R/traces/b32-h${h}k-q1024.json"
done
for h in 128 256 512; do
    python "$E1/sweep.py" --batch 32 --rows 1024 --length-k "$h" --output "$R/native"
done
```

The untimed graph poisons destination buffers and regenerates every result.
It checks causal ordering, counts and both page translations. To inspect
reused selection scratch it runs each aligned group of requests separately
and requires identical IDs to the intact graph. These extra launches are
outside both measured series. The independent sweep checks ordered FP32
selection, newly appended cache entries and attention against the E1 oracles,
then collects 21 plain and 21 marked samples. Each series ends with a fresh
poisoned replay and a comparison of all per-request hashes.

## Optional count and map cross-check

Collect a second series at seed 1009 using query counts bracketing Q1024 and
two other context lengths. Apply the same functional checks as the main series.

```bash
for h in 96 384; do
    for q in 768 1280; do
        python "$C/map_control.py" --baseline "$E1" --length-k "$h" \
            --rows "$q" --output "$R/map-controls"
    done
done
```
