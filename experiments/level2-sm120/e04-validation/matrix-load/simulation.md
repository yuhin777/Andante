# Reproduce the one-SM simulator controls

All three checkouts use FlashGPU-Sim commit `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd`. The upstream checkout is clean. The patched checkout carries the [E4 integration](../../../../model/flashgpu-sm120.patch). The diagnostic checkout carries the [six-line grant bypass](diagnostic-handshake.patch) on top of upstream. It skips the byte request only for local PTX x4 matrix loads at a zero byte budget after dispatch completes. Both positive budgets and all other instructions follow the original path.

Use the compiler dependencies and CUDA 13.2 toolkit from the [model build instructions](../../../../model/README.md). For the recorded build hashes, use Andante revision `827901d`. In a Bash shell, set `repo` to that checkout and `scratch` to an empty working directory. Set `binary` to the absolute path of the native executable [built for this comparison](native/). On ProArt the inventory identified GCC 13.3.0. `CUDA_INSTALL_PATH` below denotes the augmented CUDA toolkit, and `DEPS_PREFIX` denotes its sibling extracted Ubuntu dependency tree.

```bash
export CUDA_INSTALL_PATH="$HOME/.local/share/remote-rtx5080/envs/andante-csa-sim-b3378cb/toolkit"
export DEPS_PREFIX="$HOME/.local/share/remote-rtx5080/envs/andante-csa-sim-b3378cb/deps"
export PATH="$DEPS_PREFIX/usr/bin:$CUDA_INSTALL_PATH/bin:$PATH"
export BISON_PKGDATADIR="$DEPS_PREFIX/usr/share/bison" M4="$DEPS_PREFIX/usr/bin/m4"
export CPATH="$DEPS_PREFIX/usr/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$DEPS_PREFIX/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
here="$repo/experiments/level2-sm120/e04-validation/matrix-load"
cd "$scratch"
for model in upstream patched handshake; do
    git clone https://github.com/FlashGPU-Sim/FlashGPU-Sim.git "$model"
    git -C "$model" checkout --detach b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd
done
git -C patched apply "$repo/model/flashgpu-sm120.patch"
git -C handshake apply "$here/diagnostic-handshake.patch"
for model in upstream patched handshake; do
    (cd "$model" && source setup_environment && make -j8)
done

mkdir simulation
for model in upstream patched handshake; do
    budgets=(0 63 128)
    if [[ $model == handshake ]]; then budgets=(0); fi
    for budget in "${budgets[@]}"; do
        for loops in 4 16 128 256; do
            bash "$here/run-sim.sh" "$model" "$repo/model/rtx5080" "$binary" "$budget" "$loops" \
                "simulation/$model-$budget-$loops"
        done
    done
done
```

The [archive](simulation.tar.gz) holds complete simulator logs, PTX, ptxas resource reports, PTX line execution statistics, the actual timing configuration, dynamic library resolution and executable/runtime hashes for each run. Its `source-identity.txt` lists source diffs and preset file hashes. Each simulation launches twelve 256-thread CTAs. The simulator reports a register limit of five resident CTAs. The verifier checks that all eight PTX matrix-load sites execute exactly once per lane and loop iteration, the per-lane output check passes, and the binary, PTX and configuration (apart from budget) match across the full sweep. It reproduces [the slope table](simulation.csv) from the shipped archive with the command below.

```bash
cd "$here"
python3 summarize-sim.py simulation.tar.gz | diff - simulation.csv
```

`gpu_sim_cycle` measures the launch interval. To remove fixed work, the table differences two loop counts. The long slope divides 50,331,648 useful matrix payload bytes by the extra cycles for 98,304 warp matrix loads. The short slope uses 4,718,592 bytes and 9,216 extra warp loads.
