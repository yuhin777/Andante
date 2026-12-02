# Query-zero attention on RTX 5080

On query zero, the native attention kernel took **62.026 µs** and the model with both measured load latencies took **84.002 µs** (+35.43%). Overlapping ordinary shared-load service reduced modeled time by 13.12%. The scalar latency correction removed another 1,863 cycles (0.77%). Increasing the vector load return depth from 29 to 32 cycles changed total kernel time by only 73 cycles (0.03% faster). These measurements cover the two CTAs serving one query on the 84-SM preset.

| Configuration | Kernel duration (µs) | Error vs native | Kernel cycles | Whole simulator cycles |
| --- | ---: | ---: | ---: | ---: |
| Native RTX 5080 | 62.026 | — | — | — |
| Before ordinary-load overlap, 632be9e | 97.470 | +57.14% | 278,473 | 278,475 |
| With ordinary-load overlap, a8fe4d8 | 84.680 | +36.52% | 241,930 | 241,932 |
| Scalar word latency 23 | 84.028 | +35.47% | 240,067 | 240,069 |
| Scalar word latency 23, v4 word latency 32 | 84.002 | +35.43% | 239,994 | 239,996 |

| Simulator counter | Before overlap | With overlap | Scalar 23 | Scalar 23, v4 32 |
| --- | ---: | ---: | ---: | ---: |
| Shared-memory stalls (`gpgpu_n_stall_shd_mem`) | 267,971 | 180,353 | 180,341 | 180,231 |
| Bank conflicts (`gpgpu_n_shmem_bkconflict`) | 255,065 | 166,600 | 166,589 | 166,606 |

All four simulations issued two CTAs, executed 10,733,550 thread instructions, completed 1,280 TMA reads and recorded 16,345 L2 misses from 28,738 accesses. Each simulator process started with fresh caches and `-gpgpu_perf_sim_memcpy 0`. Kernel time uses `gpu_kernel_sim_cycle[1]` at the preset's 2,857 MHz. The shared counters accumulate events across SMs and can count concurrent stalls. [Before log](results/before/simulation.log.gz) · [Overlap log](results/current/simulation.log.gz) · [Scalar latency log](results/scalar23/simulation.log.gz) · [Scalar and vector latency log](results/v4-32/simulation.log.gz) · [Scalar and vector build](results/v4-32/identity.sha256)

A control run paired the scalar-latency runtime with the original a8fe4d8 preset. Its default value of zero inherited the previous pipeline depth and reproduced exactly 241,930 kernel cycles, 180,353 shared stalls and the same BF16 error. [Inheritance control](results/inherited/simulation.log.gz) · [Runtime and preset identities](results/inherited/identity.sha256)

The native duration is the median of 21 Nsight Systems kernel activities (61.737–62.345 µs). Each graph replay ran a checked 192 MiB L2 sweep before the attention interval, following one second of warmup and five settling repeats. This approximates the simulator's cold input data. The native CUDA-event median in a separate unprofiled run was 65.120 µs. SM and memory clocks sampled around both measurement windows were 2,880 and 14,801 MHz. The native kernel interval starts at the attention activity's start timestamp and ends at its end timestamp. It excludes the sweep and inter-node gaps. [Per-launch intervals](results/native/activity.csv) · [Nsight report](results/native/trace.nsys-rep) · [CUDA events](results/native/events.log) · [Clocks in UTC](results/native/clocks.csv.gz)

All runs use the existing query-zero harness and sink-enabled E4 attention object. The wrapper narrows the 2,048-CTA grid to its first two CTAs. Each has 384 threads and 97,936 bytes of dynamic shared memory. The descriptor retains 1,024 queries, 128 local slots, 512 extra slots and both captured sink arguments. The same query prefix, full KV pools, row-zero slot lists and counts, and 64 nonzero FP32 sinks feed each run. All 25 seed-713 capture files passed manifest validation. All four simulator configurations checked all 32,768 BF16 outputs against the captured prefix and recorded maximum absolute error 0.0000610351562 and relative RMS error 0.0000355676698. The native result matched all 32,768 words bitwise. [Row harness](../../replay/attention_row.cu) · [Capture identity](results/native/capture-check.json) · [Native object and harness identities](results/native/identity.sha256) · [Identical production PTX and cubin in each executable](results/kernel-images.sha256)

## Reproduction

Use an RTX 5080, the sink-enabled full replay's `attention.o`, and the archived seed-713 capture. Run the native command with the native CUDA runtime on the library path. Provide the path to Nsight Systems to capture kernel-node activities and extract their intervals.

```bash
NSYS=/path/to/nsys bash native.sh "$FULL_REPLAY_BUILD/attention.o" "$CAPTURE" native-713
```

For each simulator revision, supply its built FlashGPU-Sim tree, matching checked-in preset and a CUDA toolkit with nvcc, cuobjdump and nvdisasm. Run from this directory and use a fresh output directory per revision.

```bash
CUDA_INSTALL_PATH="$SIM_TOOLKIT" bash ../../replay/probe_row.sh "$SIM_TREE" "$PRESET" \
    "$FULL_REPLAY_BUILD" "$CAPTURE" "$SIM_RESULT"
```

To check the native record independently, re-export the archived report and compare the 21 activity pairs.

```bash
"$NSYS" export --type sqlite -o trace.sqlite results/native/trace.nsys-rep
python3 extract_trace.py trace.sqlite | diff - results/native/activity.csv
```
