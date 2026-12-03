# SM120 architecture model

This directory is the home for the shared Level 2 model. Keep the FlashGPU-Sim revision pin, integration patches or source changes, and reusable RTX 5080 hardware configuration here. Andante extensions belong here as well, including K64 FP4 resource reallocation, scoring, TopK, and asynchronous queue and memory behavior.

The Level 2 experiments consume a specific revision of this model. For example, the default TopK service rate belongs with the modeled unit. The values swept in a sensitivity study, its launch commands, and the resulting curve belong in E8. [Level 2 experiments](../experiments/level2-sm120/)

E4 supplies the measurements and validation record for each calibrated baseline. A run record identifies the model revision and any experiment-specific parameter overrides so another experiment can reproduce the same configuration. [E4 validation](../experiments/level2-sm120/e04-validation/README.md) · [Run record](../experiments/run-record.md)

The [simulator review handoff](FLASHGPU_SIM_REVIEW_HANDOFF.md) records the changes from the pinned RTX 5090 model, their rationale, the measured effects and the open validation questions.

## RTX 5080 sparse-attention model

The model uses FlashGPU-Sim `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd` with the CSA integration for the index bridge, attention, low-precision MMA, indexer, PTX scheduling, optional producer and shared-memory transfers. The software attention kernel runs with the Andante producer disabled. [Simulator source](https://github.com/FlashGPU-Sim/FlashGPU-Sim/tree/b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd) · [Integration patch](flashgpu-sm120.patch)

The preset models 84 SMs, eight memory channels, 64 MiB L2 and 16 active TMA transactions per SM. Its core/interconnect/L2/DRAM clocks are 2,857/2,857/2,317/14,801 MHz. Kernel launch latency is zero. The MXFP4 K64 tensor instruction uses a 25-cycle result latency and a 17-cycle initiation interval. The host implementation evaluates the scaled dot products in double precision and rounds the accumulator to FP32. Execution uses PTX with SASS-guided reordering. [Preset](rtx5080/gpgpusim.config) · [Opcode hints](rtx5080/sass_primary_hints.rules)

### Optional launch-time instruction preloading

An opt-in RTX 5080 simulator build models launch-associated instruction reads, waits for the corresponding L2 returns and reuses resident code on later launches. It uses the native text footprint from the SASS guide. Enable it with `E4_GCC_LAUNCH=1` on the patched runtime. The experiment records the model assumptions, the build procedure and the original E4 timing and traffic controls. [GCC launch model](../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/)

### SASS-guided instruction order

The RTX 5080 preset recognizes the production spelling of the x4 matrix load, BF16 K16 MMA and E4M3 K32 MMA. These map to `LDSM.16.M88.4`, `HMMA.16816.F32.BF16` and `QMMA.16832.F32.E4M3.E4M3` in the CUDA 13.2 SM120a attention cubin, and `classify_sass_opcode` classifies `QMMA` (and `OMMA`) alongside `HMMA`/`IMMA`/`DMMA`/`WGMMA`/`MMA` as tensor instructions. The rule file retains the upstream CUDA 12.8 metadata for its original mappings. [Opcode hints](rtx5080/sass_primary_hints.rules) · [Production instruction comparison](../experiments/level2-sm120/e04-validation/schedule-check/hotloop/)

The optional `[shared_load_crossing]` rules (`hoist_guided_shared_loads`) use pre-fusion `source_line_counts` to require a unique PTX instruction and unique unpredicated SASS anchor on that source line, excluding predicated PTX and predicated SASS instructions. When the matched SASS load precedes adjacent independent register operations in the same straight-line region, the scheduler hoists the scalar shared load across arbitrary pure-register scalar ALU/CVT/SFU ops (`is_pure_scalar_alu_inst`, excluding warp-collective and carry-flag ops). A native label, synchronization, predicated instruction, or unrecognized instruction separates regions. The pass checks register aliases, load addresses, destinations and predicates, preserves the order and number of all PTX memory accesses (including volatile reads), and emits a stderr diagnostic counting rule-covered shared loads missing a unique unpredicated SASS anchor. Omitting the rule section disables this step.

The RTX 5080 preset also enables `group_readonly_b16 = sass-guided` (with compatible alias `group_readonly_loads`) in the hint file's `[policy]` section. Using pre-fusion `source_line_counts`, when the SM120a cubin issues independent unpredicated `LDG.E.*.CONSTANT` instructions ahead of the first consumer, the PTX scheduler brings forward the corresponding unpredicated, non-volatile, unordered `ld.global.nc.*` and its address calculation. The pass preserves global-load order, checks register dependencies, and can cross non-volatile unordered `st.shared.*` and pure-register scalar ALU/CVT/SFU ops (`is_pure_scalar_alu_inst`, excluding predicate-byte extract). Predicates, other memory instructions and synchronization delimit the interval, and unmapped candidate loads or blocked groups emit stderr miss diagnostics. Removing the policy entry restores the previous order. [Scheduler and tests](../experiments/level2-sm120/e04-validation/query-calibration/attention/q-stage-model/) · [Q staging, full-wave and GEMM validation](../experiments/level2-sm120/e04-validation/query-calibration/attention/q-stage-model-check/)

The RTX 5080 policy `group_shared_max_loads = sass-guided` lets a scalar `ld.shared.b32` issue ahead of an adjacent, independent `max.ftz.f32` when the compiler issued their native instructions in that order. Each original PTX line (via pre-fusion `source_line_counts`) must identify one native instruction. Both instructions must belong to a contiguous group of unpredicated `LDS` and `FMNMX.FTZ` instructions with the unconditional maximum selector `!PT` on each maximum. A native label ends the group. The scheduler checks register and address dependencies and retains PTX load order and maximum order. A store, another kind of memory access, branch, barrier, or clock read stops the crossing. Removing this policy entry restores the prior scheduler behavior. [Production model replay](../experiments/level2-sm120/e04-validation/query-calibration/attention/reduction-model-check/) · [Source diagnostic](../experiments/level2-sm120/e04-validation/query-calibration/attention/post-atomic-reduction/)

With `schedule_guarded_loads = sass-guided`, the scheduler uses pre-fusion `source_line_counts` to recognize a short forward-branch diamond skipping a non-volatile, unordered `ld.global.*` (1-instruction scalar/vector diamonds) or a `ld.global.*` followed by a `setp` testing its destination register (2-instruction diamonds). Each PTX line must identify one native instruction in the same straight-line guard region: an unpredicated PTX load on the branch fall-through mapped to a predicated `LDG.E*` and, for 2-instruction diamonds, a matching native `SETP` (`ISETP`, `FSETP`, `DSETP`, `HSETP2` or `UISETP`) across arbitrary scalar integer, bit or floating-point comparisons in either Form A (unpredicated `.AND` carrying the load's guard) or Form B (predicated with the same guard and `PT` or the guard operand), without `-1`/`-0x1` hardcoding. The simulator applies the PTX branch's fall-through predicate so skipped lanes keep the previous destination values. The branch must be the sole reference to its join label, and an indirect branch (`brx`) anywhere in the function disables this transformation.

The scheduler places each matched instruction after the last reachable, uniquely mapped unpredicated tensor MMA (`HMMA`, `QMMA`, `OMMA`, etc.) that precedes it in the native region. It checks register reads and writes, including the address, predicate, MMA fragments and aliases. Using property-based crossing, guarded global loads may pass pure scalar ALU (`is_pure_scalar_alu_inst`), non-volatile unordered `ld.shared.*` and `ldmatrix` (and sign tests may pass converted global reads) while global loads keep their relative order. A store, fence, clock read or surviving PTX control boundary ends the search. In production the two index loads follow MMA 42 and their sign tests follow MMA 60. The four-clock QK probe places them after MMA 37 and MMA 55 respectively. Setting the policy to `predication-only` applies the lane predicates at the original sites; omitting it restores the baseline. The pass reports explicit site and move counts on stdout and emits stderr miss diagnostics when `rejected_diamonds` or `unplaced_guarded` is nonzero. [Production and probe replays](../experiments/level2-sm120/e04-validation/query-calibration/attention/validity-model-check/) · [Lane masks and issue timing](../experiments/level2-sm120/e04-validation/query-calibration/attention/validity-model-controls/)

On ProArt, the updated simulator passed 72 GoogleTests (62 scheduler/parser/decode tests and 10 `SmemService` tests), the standalone divergent-predicate `redux.sync` CUDA test (114 cases / 3,648 lane checks), and E4 query-zero replays (seeds 713 and 714) matching the prior calibrated baseline at 188,107 and 188,299 core cycles (`outside_tolerance=0`, `PASS all 64 heads`, byte-equal `bf16.bin`/`lse.bin`). [Query replays and scheduler controls](../experiments/level2-sm120/e04-validation/schedule-check/)

### Shared-memory service

The preset models a single 128 B/SM-cycle physical budget. An independent full-warp stream of `ldmatrix.sync.aligned.m8n8.x4.shared.b16` sustained 127.29 B/SM-cycle on the RTX 5080. The ordinary-load calibration uses separate streams of scalar and four-element 32-bit PTX shared loads. These throughput probes measure independent instructions. Dependent-load latency and concurrent TMA arbitration require separate measurements. [Matrix measurements](../experiments/level2-sm120/e04-validation/matrix-load/README.md) · [Ordinary-load measurements](../experiments/level2-sm120/e04-validation/shared-load-fix/)

| Request on the RTX 5080 preset | Maximum grant per SM core edge | When byte service starts |
| --- | ---: | --- |
| Local ordinary PTX `ld` with one live 32-bit word per lane (scalar or 1-live `.v4`) | 64 B | During dispatch |
| Local ordinary PTX `ld` with four live 32-bit words per lane, or local `ldmatrix.x4` | 128 B | During dispatch |
| Local discarded 32-bit shared atomic matched to SASS | 128 B | During dispatch, concurrently with bank service |
| Other LSU operations using the local byte service (including 2/3/0-live `.v4` 32-bit loads), TMA landing, DSM ingress and the optional index unit | 63 B in aggregate | LSU requests after dispatch, other clients on their existing request paths |

At each core edge the rotating arbiter samples the LSU dispatch register and outstanding client requests. A head promoted during an LSU subcycle becomes eligible at the next core edge. The grant reduces that instruction's remaining bytes while its existing dispatch delay counts down. Bank conflicts can keep the instruction in dispatch after all bytes are paid. Downstream backpressure retains the paid transfer. Active lanes and live vector components determine the returned payload. A broadcast charges its returned payload while the existing bank calculation handles repeated addresses.

In `pre_decode()`, `ptx_word_load_elements` classifies 32-bit `ld.shared` instructions by live non-sink destination elements: scalar loads and sparse `.v4` loads with 1 live element (`ptx_word_load_elements = 1`) use scalar 64 B/SM-cycle service (`-gpgpu_shmem_scalar_load_bytes_per_cycle 64`), `.v4` loads with 4 live elements (`ptx_word_load_elements = 4`) use the 128 B/SM-cycle physical ceiling (`-gpgpu_shmem_ldmatrix_bytes_per_cycle 128`), and sparse `.v4` loads with 2, 3, or 0 live elements (`ptx_word_load_elements = 0`) retain serial 63 B/SM-cycle service (`-gpgpu_shmem_bytes_per_cycle 63`). For sparse shared vector loads, bank-conflict probing (`generate_mem_accesses()`) inspects only the live element addresses (`memreqaddr_count` entries) instead of contiguous `vector_elements` slots, and 0-live sink loads charge zero bank-conflict/dispatch delay and retire cleanly in `ldst_unit::writeback()` without stalling on output registers. Signed, unsigned, bit and floating-point 32-bit elements use the same service. Other element counts and widths retain their prior timing pending calibration. `-gpgpu_shmem_bytes_per_cycle 63` sets the aggregate serial-client cap. For example, a TMA grant of 63 B leaves up to 65 B for a vector or matrix load, or 64 B for a scalar load.

Omitting the scalar option or setting it to zero restores serial byte service for ordinary loads. Omitting the physical option or setting it to zero restores serial byte service for every local load. The historical E4 runtime and preset can also be extracted together as described below.

### Discarded shared atomic maximum

With `time_discarded_shared_max = sass-guided` (with compatible alias `time_discarded_shared_atomic`), non-volatile unordered 32-bit `atom.shared.*` instructions (`.b32`, `.u32`, `.s32`, `.f32` across `max`, `min`, `add`, `and`, `or`, `xor`, `cas`, `exch`, `inc`, `dec`, `popc`) can retire when local shared-memory service completes. Eligibility requires a unique pre-fusion PTX source line mapped to one matching 32-bit `ATOMS.*` native instruction with destination `RZ` (excluding 64/128-bit and 16-bit packed forms). Missing, ambiguous, mismatched or live-result mappings retain their previous timing. The pass preserves the `discarded shared max sites=...` stdout log line and emits a stderr miss diagnostic (`candidates`, `sites`, `live_dest`, `ambiguous_or_unmapped`, `mismatch`) when candidates fail mapping or hit live destinations. Removing the policy from the hint file restores the earlier model.

For each subwarp, the bank calculation counts active writers to the busiest bank, including multiple writers to the same word. The RTX 5080 preset services a complete warp in one subwarp, applies the two-cycle shared-load dispatch floor, and charges four bytes per active lane against the shared physical budget during dispatch. At service completion, the simulator executes the existing PTX lane callbacks, releases the warp's outstanding atomics and scoreboard registers, and retires the instruction. The warp remains blocked until its callbacks have read their operands and applied the results. The model charges no register-result return latency for `RZ`. [Shared atomic packet measurement and controls](../experiments/level2-sm120/e04-validation/query-calibration/attention/shared-atomic-model/)

### Load result latency

After dispatch and byte service, a local scalar 32-bit PTX load or a 1-live `.v4` 32-bit PTX load (`ptx_word_load_elements = 1`) enters the shared return pipeline at depth 23 (`-gpgpu_smem_scalar_word_latency`). A local four-element 32-bit PTX load with all 4 live elements (`ptx_word_load_elements = 4`) enters at depth 32 (`-gpgpu_smem_v4_word_latency`). The common depth is 29 (`smem_latency`) for sparse `.v4` 32-bit loads with 2, 3 or 0 live elements (`ptx_word_load_elements = 0`) and for other shared-load forms, including matrix loads. The optional `-gpgpu_smem_unsigned_halfword_latency 21` matches the measured 28-cycle dependent-chain slope for scalar local `b16` and `u16` loads. The preset leaves this override disabled because it increased both query-zero replay times. A zero override inherits the common depth. The per-warp dependent-load interval also includes issue and writeback. The calibration uses a single warp chasing addresses through shared memory. [Latency measurement](../experiments/level2-sm120/e04-validation/query-calibration/latency/)

The memory decoder uses IPoly across 32 subpartitions. A fixed-work GEMM stride sweep on RTX 5080 supported this choice over consecutive mapping. The physical address hash remains unknown. [Stride measurements](../experiments/level2-sm120/e04-validation/partition-stride/) · [Halfword latency and E4 validation](../experiments/level2-sm120/e04-validation/final-calibration/)

### Warp-reduction execution

In `redux_impl`, `redux.sync` dispatches once at the last active lane whose PTX predicate evaluates true and partitions executing lanes by their member masks. `remaining` keeps only active lanes at or below that final lane whose PTX predicate holds (`threads[i]->predicate_allows(*pI)`), filtering out predicate-false lower-numbered lanes so predicated-off lanes are neither read nor overwritten even when included in another lane's member mask. On ProArt, a standalone divergent-predicate `redux.sync` CUDA test (114 cases, 3,648 lane checks) passed under FlashGPU-Sim.

### Frozen E4 replay

Andante revision `827901dde2bae2ab08bfc33113e50982316de6ac` contains the historical integration and 63 B/SM-cycle preset used for the original E4 tables. Extract the matching patch, build script and all preset files together to reproduce that runtime.

```bash
mkdir -p "$frozen"
git archive 827901dde2bae2ab08bfc33113e50982316de6ac model | tar -x -C "$frozen"
```

### Build and replay

On Linux use CUDA 13.2 with `nvcc`, `cuobjdump` and `nvdisasm`, GCC/G++ 13, Make, flex, bison, m4, makedepend, zlib and GL/X11 development headers. From the Andante repository root, point `sim` at a fresh destination. When upgrading from the frozen patch, build in a new simulator checkout so that existing experiments can keep using their archived runtime. If build tools and headers are installed under a private `dpkg-deb` extraction, export `DEPS_PREFIX` with its root. On ProArt the augmented toolkit resides at `$HOME/.local/share/remote-rtx5080/envs/andante-csa-sim-b3378cb/toolkit` and the corresponding package extraction at its sibling `deps`.

```bash
git clone https://github.com/FlashGPU-Sim/FlashGPU-Sim.git "$sim"
git -C "$sim" checkout --detach b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd
export CUDA_INSTALL_PATH=/usr/local/cuda-13.2
bash model/build.sh "$sim"
```

For the frozen build, invoke `bash "$frozen/model/build.sh" "$sim"` and use the preset files from `$frozen/model/rtx5080/`. Each replay needs its own directory containing all three files from the selected preset. Source `setup_environment` from the simulator checkout in a Bash shell before starting the application and verify `ldd` resolves `libcudart` into that checkout. Leave `ANDANTE_GROUPS` and `ANDANTE_PRODUCER` unset for the software baseline. [E4 validation and replay commands](../experiments/level2-sm120/e04-validation/README.md)

### Shared-memory regression checks

All 10 `SmemService` Google Tests passed with GCC 13.3 on ProArt. The suite covers the four-grant 512 B transfer, both aggregate caps under contention, progress for competing clients, repeated LSU requests within one core cycle and simultaneous scalar and TMA grants. From the repository root, set `gtest` to the GoogleTest source directory containing `include/gtest` and `src/gtest-all.cc`, then run the focused suite.

```bash
scratch=$(mktemp -d)
g++ -std=c++17 -O2 -pthread -I"$gtest" -I"$gtest/include" \
    "$sim/tests/src/unit/smem_service_test.cc" \
    "$gtest/src/gtest-all.cc" "$gtest/src/gtest_main.cc" -o "$scratch/smem_service_test"
"$scratch/smem_service_test"
```

A secondary configuration uses two LSU subcycles per core cycle and eight LDSM queue entries. The 4→16 loop check tests the grant limit across LSU subcycles. Each launch checked the outputs of all 3,072 lanes.

| Instruction and timing mode | 4-loop core cycles | 16-loop core cycles | Payload B/SM-cycle |
| --- | ---: | ---: | ---: |
| Scalar 32-bit, current preset | 9,703 | 28,206 | 63.75 |
| Four 32-bit words, current preset | 16,827 | 54,067 | 126.71 |
| Matrix x4, matrix-only control | 17,344 | 54,461 | 127.13 |

Set `bw_dir` to the directory containing the SM120a probe executables `bw0`, `bw1` and `bw2`. [Probe source](../experiments/level2-sm120/e04-validation/matrix-load/attention_bandwidth.cu) · [Ordinary-load replay](../experiments/level2-sm120/e04-validation/shared-load-fix/) · [Matrix-only replay](../experiments/level2-sm120/e04-validation/matrix-fix/run-bandwidth.sh)

```bash
cp -R model/rtx5080 "$scratch/ports2"
cat >> "$scratch/ports2/gpgpusim.config" <<'CFG'
-gpgpu_mem_unit_ports 2
-gpgpu_mio_ldsm_queue_depth 8
CFG
for loops in 4 16; do
    for form in 0 1 2; do
        mode=preset-loads
        if [[ $form == 2 ]]; then mode=matrix-only; fi
        bash experiments/level2-sm120/e04-validation/matrix-fix/run-bandwidth.sh \
            "$sim" "$scratch/ports2" "$bw_dir/bw$form" 128 "$loops" \
            "$scratch/result-$form-$loops" "$mode"
    done
done
```
