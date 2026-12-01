# RTX 5080 matrix-load benchmark

The 128→256-loop increase in kernel activity took 395,416 estimated core cycles for 50,331,648 additional payload bytes per SM, or **127.29 B/SM-cycle**. The shorter 4→16-loop pair gave **126.58 B/SM-cycle**. The independent CUDA event series gave 126.96 and 137.22 B/SM-cycle, respectively. Its 4-loop intervals ranged from 8.064 to 55.296 µs, compared with 5.184 to 5.216 µs for the kernel activity. The kernel activity samples measure the GPU work between dispatch and completion. [Summary](results/summary.json) · [CUDA events](results/events.log) · [Kernel timestamps and clocks](results/kernel-activities.json)

Each warp reads eight aligned, disjoint 512-byte regions of a 4 KiB tile per iteration. Each thread accumulates all four words from each load. The kernel initializes the tile and writes one checksum per thread. Every invocation validated all 258,048 final lane checksums. CUDA 13.2.78 emitted eight distinct loop-body `LDSM.16.M88.4` instructions, a backward branch, 45 registers per thread and zero spills. On the RTX 5080 the CUDA driver's occupancy query returned a maximum of five resident 256-thread CTAs per SM for the extracted kernel image. The grid contains 12 CTAs per SM on average. [SASS](results/sass.txt.gz) · [Embedded PTX](results/embedded.ptx.gz) · [Occupancy](results/occupancy.txt) · [Compiler report](results/ptxas.txt)

Each process warmed the kernel for 2.5 seconds, discarded three timed launches and retained the next ten. Unprofiled event timing used four rounds with varied loop-length order, yielding 40 samples per length. Each event time was multiplied by the median SM clock sampled over the final 0.5 seconds of that process. Nsight Systems 2026.2.1 traced a separate process per length. For each of its final ten launches, the extractor used the kernel's midpoint and the trace's UTC epoch to find the nearest 20 ms clock poll. Both series use the median of the individual cycle estimates at each length. These are elapsed-clock estimates. The profiler does not directly count SM cycles in this experiment. [Unprofiled clocks](results/clocks.csv.gz) · [Profiled clocks](results/profile-clocks.csv.gz)

## Reproduce

From the parent `matrix-load` directory on the RTX 5080, put CUDA 13.2 binaries, including `nvdisasm`, and Nsight Systems on PATH. The original Linux executable is retained for exact replay. Run `bash native/build.sh "$out"` instead of the first three shell commands to compile a new copy in a fresh output directory. Set `out` to an unused absolute path.

```bash
mkdir "$out"
gzip -dc native/results/bw2.gz > "$out/bw2" && chmod +x "$out/bw2"
cp native/results/binary.sha256 "$out/"
bash native/run.sh "$out"
bash native/profile.sh "$out/bw2" "$out/profile"
python3 native/extract_profile.py "$out/profile" > "$out/kernel-activities.json"
gzip -k "$out/clocks.csv"
python3 native/summarize.py "$out"
```

To reproduce the occupancy check, extract the kernel cubin from the same executable. CUDA's driver library on this WSL system is in `/usr/lib/wsl/lib`.

```bash
g++ -std=c++17 native/occupancy.cpp -I/usr/local/cuda-13.2/include -L/usr/lib/wsl/lib -lcuda -o "$out/occupancy"
(cd "$out" && cuobjdump --extract-elf all bw2 && ./occupancy bw2.2.sm_120a.cubin)
```

ProArt retains the unprofiled run under `~/.local/share/remote-rtx5080/runs/e4-matrix-native-20261201T1420Z/artifacts/results` and the Nsight reports and exported SQLite databases under `~/.local/share/remote-rtx5080/runs/e4-matrix-profile-20261201T1422Z/artifacts/profile`. Each retained timestamp series identifies its full SQLite file by SHA-256. These runs used GPU 0 with an exclusive managed reservation. [GPU and driver](results/gpu.csv) · [Executable](results/bw2.gz) · [Executable SHA-256](results/binary.sha256) · [Source SHA-256](results/source.sha256)
