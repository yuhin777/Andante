# Build and verify sparse attention prefixes

The simulator, native profiler and untimed reference launchers use the same sink-enabled FlashInfer kernel. An explicit query count changes grid X to two CTAs per query and preserves the original 1,024-query device allocations. The native driver adds a graph warmup and an L2 sweep before each timed launch.

## Prepare the launchers

Use Linux, GCC 13, the CUDA 13.2 toolkit and the FlashInfer checkout at `4f3c43cf9029a5028fb0b8e039e91f75b44d6fee` with its submodules. Set `FI` to a new absolute checkout path and `APPS` to a new absolute directory with an existing parent. From the Andante root, run the build and check the registered attention CUBIN and PTX in the object and all three launchers.

```bash
export V="$PWD/experiments/level2-sm120/e04-validation/rtx5090"
export SHARED="$V/sparse"
git clone --no-checkout https://github.com/flashinfer-ai/flashinfer.git "$FI"
git -C "$FI" checkout --detach 4f3c43cf9029a5028fb0b8e039e91f75b44d6fee
git -C "$FI" submodule update --init --recursive
bash "$SHARED/build.sh" "$FI" "$APPS"
```

CUDA 13.2 derives file-local device symbol names from a logical source pathname. The build passes the original spelling to the CUDA front end as metadata and reads the [shared launcher](../../../../../sm120/kernels/csa/attention.cu) from this checkout. The build fails if any image lacks the registered raw PTX or CUBIN. It records the extracted file hashes in `device-images.txt` and the complete host file hashes in `launchers.sha256`. For an exact repetition, use the original object to relink the launchers in a fresh directory, or use copies of the frozen binaries. Set `OBJECT` to the archived production `attention.o`. This mode verifies its registered SHA-256 before linking and needs only the CUDA toolkit. Check the historical image hashes and the complete host binary hashes separately.

```bash
bash "$SHARED/build.sh" --object "$OBJECT" "$FROZEN_APPS"
(cd "$FROZEN_APPS" && sha256sum -c "$SHARED/registered.sha256")
```

If host link details change a rebuilt executable hash, use a copy of the registered executable for protocols that require it. The registered simulator executable was archived under the name `attention_row`. Copy it as `attention_sim` for the hash check above. For a new campaign record the compiler, source revision, image check and emitted `launchers.sha256` before predicting or collecting native activities. Supply the sealed host hash to `measure-prefix.py --expected-app-sha256`. Report that campaign under its own identities. [Registered launcher identities](registered.sha256)

## Prepare seed 713

Point `CAP` at the full archived capture. The E1 reference requires an RTX 5080 for regeneration. Use the pinned FlashInfer package and recorded environment (Python 3.12.3, PyTorch 2.11.0+cu130, Triton 3.6.0, NumPy and pynvml). The capture and holdout generator use the [shared CSA kernels](../../../../../sm120/kernels/csa/) directly. Their preparation, device kernels and [timing helpers](../../../../level1-rtx5090/shared-baseline/run.py) match the original E1 fixture. The post-run packing oracle now uses an exact binary threshold instead of rounded log2. Capture retains the original RTX 5080 gate and manifest fields. Use revision `6502902` for the historical driver and oracle. Save fixture files, including the native timing outputs, under the main checkout's calibration results directory.

```bash
# Run only when generating a new capture. CAP must not exist yet.
python3 "$SHARED/capture.py" --seed 713 --output "$CAP"
```

Verify the full capture, including the Triton image hashes. Manifests can vary across installations, so use the registered capture for exact comparisons.

```bash
python3 "$SHARED/verify_capture.py" "$CAP"
(cd "$CAP" && echo 'c4b96c16049ada76a318a64b6db9db04960d77cb3839c5b55dcccd6751ca73fc  manifest.json' | sha256sum -c -)
```

For independent seeds, the [holdout generator](../rtx5090-holdout/) uses the same E1 modules and the untimed reference launcher. The [release protocol](../rtx5090-joint/release-forward.md) specifies the measured interval, numerical checks and timing gates.


## Replay a freshly built launcher

Set `BUILD` to the [publication runtime build](../../../../../tools/flashgpu-sim/rtx5090/#build-the-publication-runtime), `APPS` to the launcher build above, and `RUN` to a fresh absolute calibration results directory. Use the full verified seed-713 fixture. Record all identities and run the first-query numerical check in a fresh simulator process.

```bash
SIM="$BUILD/simulator"
mkdir "$RUN"
cp "$BUILD/sparse-5090"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} "$RUN/"
(cd "$APPS" && sha256sum -c launchers.sha256) || exit 1
(
    cd "$SIM" || exit 1
    source setup_environment || exit 1
    sha256sum -c "$BUILD/runtime.sha256" "$BUILD/runtime-tools.sha256" || exit 1
    cd "$RUN" || exit 1
    ldd "$APPS/attention_sim" > runtime.txt
    lib=$(awk '$1=="libcudart.so.13" {print $3}' runtime.txt)
    [[ "$(realpath "$lib")" == "$(realpath "$SIM/lib/$GPGPUSIM_CONFIG/libcudart.so")" ]] || exit 1
    sha256sum "$APPS/attention_sim" "$CAP/manifest.json" "$lib" *.config *.icnt *.rules > identities.sha256
    OMP_NUM_THREADS=4 timeout -k 3 597 "$APPS/attention_sim" "$CAP" 1 > simulation.log 2>&1 || exit 1
    grep -qx 'gpu_tot_issued_cta = 2' simulation.log &&
        grep -qx 'PASS all 64 heads of the first query' simulation.log &&
        sha256sum bf16.bin lse.bin > outputs.sha256
)
```

This run checks the rebuilt host launcher against the fixture. The publication protocol additionally checks the pinned host executable, native BF16 and LSE identities, and the observer interval before timing comparisons.
