# Matrix-load service and captured E4 attention

The corrected model sustained **128.01 B/SM-cycle** on the isolated x4 matrix-load stream, compared with **127.29** on the physical RTX 5080. In the production attention replay it needed **19.33–19.62% fewer simulated cycles** to retire 1,596 of 2,048 CTAs. At the last corrected progress sample it had already consumed **2.023 ms**, at least **30.53% longer** than the complete hardware kernel's 1.550 ms. [Bandwidth slopes](results/bandwidth.csv) · [Matched progress samples](results/progress.json) · [RTX 5080 kernel timing](../native/results/attention-only-5080/seed-713.log)

## Isolated attention interval

Both simulators run the same seed-713 attention executable in a fresh process with the 84-SM RTX 5080 geometry. The executable links the sink-enabled E4 `attention.o` used for the physical kernel measurement. It uploads the captured BF16 query, both KV pools, both physical slot lists, both length arrays and the attention sinks. Exactly one production kernel runs with 2,048 CTAs, 384 threads per CTA and 97,936 bytes of dynamic shared memory per CTA. The output buffer starts with a NaN bit pattern. The driver checks all 33,554,432 BF16 values after kernel completion. Both full-grid runs were stopped before this check. Both simulators use `-gpgpu_perf_sim_memcpy 0`, so these uploads leave the modeled caches cold. The simulator reports progress in core cycles at a configured 2,857 MHz. [Driver](attention_only.cu) · [Object and executable identities](results/attention-build.sha256) · [Input integrity](results/capture-713.json)

The physical comparison uses the same seed and object on the RTX 5080. Its 21 CUDA event samples bracket the attention kernel, each following a checked 192 MiB L2 sweep. The median is 1,549.919922 µs and all outputs match bitwise. Hardware eviction and fresh simulated caches approximate the same cold-input condition. The original E4 joined run executes five preceding kernels before attention and has a separate timing record. [Native attention-only measurement](../native/results/attention-only-5080/seed-713.log) · [Joined E4 timing](../results/full-713.json)

The progress log samples every 10,000 cycles. The brackets below cover the first sample reaching each completed-CTA count and the preceding sample. Neither model reached a final kernel interval or a full-grid numerical comparison. [Verified cycle brackets](results/progress.json) · [Frozen log](results/frozen-partial-713.log.gz) · [Corrected log](results/corrected-partial-713.log.gz) · [Timestamped log and binary identities](results/partial-identity.txt)

| CTAs retired | Frozen cycles (low, high] | Corrected cycles (low, high] | Reduction in cycles |
| ---: | ---: | ---: | ---: |
| 84 | (340,000, 350,000] | (280,000, 290,000] | 14.71–20.00% |
| 840 | (3,330,000, 3,340,000] | (2,680,000, 2,690,000] | 19.22–19.76% |
| 1,596 | (6,310,000, 6,320,000] | (5,080,000, 5,090,000] | 19.33–19.62% |

At their respective final samples, the frozen process had retired 1,596 CTAs and completed 1,067,477 TMA reads in 6,560,000 cycles. The corrected process had retired 1,764 CTAs and completed 1,166,592 TMA reads in 5,780,000 cycles. The last common completed-CTA milestone supplies the timing comparison. To reproduce the bounds and counter checks, run `python3 summarize-progress.py results` in this directory.

The first-query control runs the two CTAs for query zero with the original token count and the captured sink vector. The frozen and corrected simulations took 343,509 and 278,475 cycles respectively. Both completed 1,280 TMA reads and returned six BF16 encodings different from the capture across 32,768 elements. Maximum absolute error was 0.0000610351562, relative RMS error was 0.0000355676698, and every value met the E4 tolerance. [Frozen first-query log](../replay/results/attention-row-713/simulation.log.gz) · [Corrected first-query log](results/corrected-row-713.log.gz)

## Shared-load controls

The one-SM sweep uses the prior probe's 12 CTAs, 256 threads per CTA, eight PTX load sites per iteration, disabled PTX reordering and scalar/vector/matrix input patterns. Each native or simulated executable is specific to its instruction form. The x4 simulator binary is byte-identical to the archived RTX 5080 microbenchmark. The ordinary service stays at 63 B/SM-cycle. The corrected build sweeps the matrix setting through 0, 63, 128 and 256 B/SM-cycle on x4 and uses the 128 setting on the scalar and vector controls. The summary checks each dynamic PTX site and each run's lane checksum, then differences two loop lengths to calculate steady-state payload bytes per SM cycle. [Benchmark source](../matrix-load/attention_bandwidth.cu) · [Native slope measurements](../matrix-load/native/results/summary.json) · [Sweep verifier](summarize-bandwidth.py)

| Shared access or matrix setting | Frozen B/SM-cycle | Corrected B/SM-cycle |
| --- | ---: | ---: |
| Scalar 32-bit | 25.61 | 25.61 |
| Vector of four 32-bit words | 39.37 | 39.37 |
| Matrix x4, wide service disabled | 39.39 | 39.39 |
| Matrix x4, 63 B/SM-cycle | 39.39 | 56.89 |
| Matrix x4, 128 B/SM-cycle | 39.39 | 128.01 |
| Matrix x4, 256 B/SM-cycle | 39.39 | 128.01 |

The table uses the 128→256 iteration slope. With a 63-byte matrix grant, the 512-byte payload takes nine service cycles. At 128 bytes it takes four, matching the dispatch floor. Increasing the grant to 256 bytes leaves the measured four-cycle interval unchanged. The archived hardware slope on the RTX 5080 is 127.29 B/SM-cycle. Both scalar and vector probes reproduced the frozen kernel cycles at every loop length. The verifier checked all 36 simulated launches, including the eight measured PTX sites and the checksums for 3,072 output lanes per launch. [Checked slopes](results/bandwidth.csv) · [Complete microbenchmark logs, PTX and statistics](results/micro.tar.gz)

All eight pinned FlashGPU-Sim integration cases in `tests/src/integration/ldst_matrix_test.cu` passed on both runtimes. Each launches one 32-lane warp and checks register or shared-memory contents. The x1 and x2 loads, x1 transposed load, x1/x2/x4 stores and x1 transposed store had identical kernel cycles across builds. The single x4 load case changed from 1,386 to 1,377 kernel cycles. These intervals include initialization, output stores and pipeline drain. [Per-test logs, runtime identities and configurations](results/width-tests.tar.gz)

## Reproduction on the RTX 5080 host

Use the [model build environment](../../../../model/README.md) for both simulator checkouts. The frozen run uses Andante revision `827901dde2bae2ab08bfc33113e50982316de6ac` for the patch and 5080 preset. The matrix-corrected run uses the patch and preset at Andante revision `632be9e`. Both apply to FlashGPU-Sim `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd`. Build the sink-enabled attention object with the [E4 replay build script](../replay/build.sh) and validate the [seed-713 capture](../replay/verify_capture.py). The original raw results are on ProArt under `/home/lyx/work/e4-matrix-fix-verify-20261201/`.

Set `here` to this directory, `output` to an empty results directory, `bin` to the E4 replay build directory and `capture` to the seed-713 capture directory. Supply the corresponding simulator and preset directories for each model. The measured runs used the CUDA 13.2 toolkit, six OpenMP threads per full-grid process and distinct six-core CPU sets for the two concurrent jobs.

```bash
nvcc -std=c++17 -O3 -arch=sm_120a -cudart shared \
    "$here/attention_only.cu" "$bin/attention.o" -o "$output/attention_only"
export OMP_NUM_THREADS=6 OMP_PROC_BIND=close OMP_PLACES=threads
bash "$here/run-attention.sh" "$frozen_sim" "$frozen_preset" "$output/attention_only" \
    "$capture" "$output/frozen-713"
bash "$here/run-attention.sh" "$corrected_sim" "$corrected_preset" "$output/attention_only" \
    "$capture" "$output/corrected-713"
OMP_NUM_THREADS=1 bash "$here/../replay/probe_row.sh" "$corrected_sim" "$corrected_preset" \
    "$bin" "$capture" "$output/corrected-row-713"
```

For the one-SM controls, extract the archived native x4 binary and build the scalar and vector forms with the same CUDA 13.2 compiler flags. The archived scalar and vector executables used for the reported measurements came from a prior build of the identical source. The archive records the module and executable identity for every run.

```bash
cd "$here/../matrix-load"
gzip -dc native/results/bw2.gz > "$output/bw2"
chmod +x "$output/bw2"
for op in 0 1; do
    nvcc -std=c++17 -O3 -DACCESS="$op" -cudart shared \
        -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a \
        attention_bandwidth.cu -o "$output/bw$op"
done
mkdir "$output/micro"
for op in 0 1 2; do
    widths=(frozen 128)
    if [[ $op == 2 ]]; then widths+=(0 63 256); fi
    for width in "${widths[@]}"; do
        sim=$corrected_sim
        preset=$corrected_preset
        if [[ $width == frozen ]]; then sim=$frozen_sim; preset=$frozen_preset; fi
        for loops in 4 16 128 256; do
            bash "$here/run-bandwidth.sh" "$sim" "$preset" "$output/bw$op" "$width" \
                "$loops" "$output/micro/bw$op-$width-$loops"
        done
    done
done
tar -czf "$output/micro.tar.gz" -C "$output" micro
python3 "$here/summarize-bandwidth.py" "$output/micro.tar.gz"
```

To reproduce the instruction-width tests, set `gtest` to the `googletest` source directory from release 1.13.0. Use the same test executable and the per-runtime one-SM configuration generated above.

```bash
mkdir "$output/width-tests"
cd "$output/width-tests"
g++ -std=c++17 -I"$gtest" -I"$gtest/include" -c "$gtest/src/gtest-all.cc" "$gtest/src/gtest_main.cc"
nvcc -std=c++17 -O3 -I"$gtest/include" -cudart shared \
    -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a \
    "$corrected_sim/tests/src/integration/ldst_matrix_test.cu" gtest-all.o gtest_main.o -o ldst_matrix_test
for spec in frozen corrected; do
    (
        sim=$corrected_sim
        config="$output/micro/bw0-128-4"
        if [[ $spec == frozen ]]; then sim=$frozen_sim; config="$output/micro/bw0-frozen-4"; fi
        cd "$sim"
        source setup_environment
        mkdir "$output/width-tests/$spec"
        cd "$output/width-tests/$spec"
        cp "$config"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
        OMP_NUM_THREADS=1 ../ldst_matrix_test > simulation.log 2>&1
    )
done
```
