# RTX 5080 sparse-interval captures

The two captures use the E1 compact B1 fixture with 131,072 final tokens, 1,024 incoming queries, 32,768 compressed keys and Top-512. Seed 713 reproduces the archived E1 fixture, selected IDs, compressed slots and BF16 output byte for byte. Seed 714 changes the winner set at every one of the 1,024 query positions. Matching positions share 1–17 of their 512 winners, with 8,232 shared IDs across all queries. Each run repeats the E1 independent checks over 524,288 IDs and 33,554,432 output elements. The output relative RMS errors against dense FP32 attention were 0.01865 and 0.01870 respectively. E1's FP8 weight bound held for every element. Its tighter archival elementwise tolerance missed 14 and 18 elements respectively. [Pinned E1 sources](https://github.com/yuhin777/Andante/tree/aef7b257104152779fae76744c79b978e355568f/experiments/level1-rtx5080/e01-full-batch)

| Median native interval, µs | Seed 713 | Seed 714 |
| --- | ---: | ---: |
| Warm plain sparse graph, CUDA events | 2,889.728 | 2,874.304 |
| L2-swept sparse graph, CUDA events | 2,847.264 | 2,847.232 |
| L2-swept sparse graph, row-setup kernel start through attention kernel end | 2,815.521 | 2,816.945 |
| L2-swept sparse graph, row setup through inactive resident score completion | 2.112 | 2.112 |
| L2-swept isolated count and map, CUDA events | 9.824 | 9.824 |
| L2-swept isolated count and map, count kernel start through map kernel end | 7.519 | 7.391 |

Each median uses 21 samples. `measurement.json` records the uninstrumented warm graph and a second graph with external CUDA event nodes at the stage boundaries. Each warm series begins after E1's one-second warmup and five additional replays. `nodes.sqlite.gz` contains a separate warm replay of the production graph. The first row-setup kernel and the resident score probe can overlap in the native trace. Durations spanning both use their timestamps.

`evicted.json` records a separate CUDA event series for each interval. Every replay first loads a distinct 192 MiB buffer of one-byte values initialized to 1 through L2 and writes the per-block checksums, then executes the interval on the same stream. The isolated count/map pair starts with the saved selection resident in device memory and executes both native kernels consecutively. The standalone map starts with native counts in device memory. The sweep is excluded from all reported durations. The hardware cache state after a sweep is inferred from its access pattern.

`evicted.sqlite.gz` contains 21 profiled replays of each variant, each with its own sweep. These graphs omit the CUDA event nodes. `profile_intervals.py` groups the CUDA activity by graph and correlation ID, checks the kernel order and reports first-kernel start through last-kernel end. `profile-clocks.json` records the SM clock immediately after each replay. Multiplying each duration by its observed clock gives an estimate of elapsed SM clock cycles. For intervals shorter than ten microseconds the event endpoints and kernel-activity endpoints can differ by several microseconds.

## Reproduce

Use the E1 CUDA environment and source revision linked above. The manifests identify the SM120 FlashInfer revision and source hashes, PyTorch, CUDA runtime, Triton and driver. The captures used CUDA Toolkit 13.2 and Nsight Systems 2026.2.1. Run the following from this directory with `E1` pointing to the pinned `e01-full-batch` checkout.

```bash
for seed in 713 714; do
  dir="captures/seed-$seed"
  python capture.py --e1 "$E1" --seed "$seed" --output "$dir"
  profile=(nsys profile --sample=none --cpuctxsw=none --trace=cuda
           --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node)
  "${profile[@]}" -o "$dir/nodes" python capture.py --e1 "$E1" --seed "$seed" --output "$dir" --profile
  nsys export --type sqlite -o "$dir/nodes.sqlite" "$dir/nodes.nsys-rep"
  gzip "$dir/nodes.sqlite"
  python ../held_out_trace.py "$dir/nodes.sqlite.gz" > "$dir/nodes.json"
  python evicted.py --e1 "$E1" --capture "$dir" --output "$dir/evicted.json"
  "${profile[@]}" -o "$dir/evicted" python evicted.py --e1 "$E1" --capture "$dir" \
    --output "$dir/profile-clocks.json" --profile
  nsys export --type sqlite -o "$dir/evicted.sqlite" "$dir/evicted.nsys-rep"
  gzip "$dir/evicted.sqlite"
  python profile_intervals.py "$dir" > "$dir/profile-intervals.json"
done
```

`capture.py` saves contiguous little-endian tensor files for the packed index queries, keys, scales, head weights, ragged bounds, causal offset, both page tables, both DSv4 cache pools, BF16 attention query and sink. Native expected results include selected IDs and scores, valid counts, local and compressed physical slots and BF16 attention output. Scores come from a separate diagnostic dispatch checked against the timed dispatch's IDs. Each tensor's manifest entry gives its dtype, shape, byte count and SHA-256. The two seeds produced identical Triton binaries. The kernels directory retains the exact count and map PTX and cubins, including compiler debug paths. Each manifest records the corresponding launch metadata and digests. [Captured kernel images](kernels) Large tensor binaries can be regenerated with the commands above. [Seed 713 records](results/seed-713) · [Seed 714 records](results/seed-714)

## Isolated full-grid attention on another SM120 GPU

Use the two saved fixture directories and the attention object built by [the full replay](../replay/build.sh). The standalone runner uploads the captured BF16 query, both KV pools, local and compressed slot IDs, lengths, counts and sink. It launches the replay object's DSv4 specialization with 2,048 CTAs, 384 threads per CTA and 97,936 bytes of dynamic shared memory. Selection, counting and mapping finish before this boundary in the production graph.

```bash
./run_attention_only.sh /path/to/replay-build/attention.o /path/to/captures /path/to/results
```

The runner verifies both manifests against the archived copies and checks all captured files. Each graph replay streams 192 MiB through L2, then records CUDA events immediately before and after the attention kernel. The runner verifies sweep checksums, warms the graph for one second plus five replays and reports all 21 measured event durations per seed. It compares all 33,554,432 BF16 output elements with the saved result and reports unequal bit patterns, maximum absolute error, relative RMS error and the replay's elementwise tolerance check. The clock logs contain UTC timestamps, GPU UUIDs and observed clocks. The sample window in each run log uses Unix microseconds. Keep the compiled attention object across boards and compare its recorded SHA-256 digest.

On the RTX 5080, both seeds had a median isolated attention time of 1,549.920 µs. All BF16 output bits matched for both seeds. Four SM clock observations fell inside each measurement window, all at 2,857 MHz. The board identity, launch, raw timing series and capture digests accompany the [RTX 5080 measurements](results/attention-only-5080/).
