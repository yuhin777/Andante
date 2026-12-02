# Dependent ordinary shared-load latency

One CTA of 32 threads chases a ring of seven shared-memory rows on the RTX 5080 and in FlashGPU-Sim. Each lane reads the address of its next load from its current load. Scalar lanes read adjacent 32-bit words. Vector lanes read adjacent aligned 16-byte records, with the next address in the first word. The host checks the final ring position for every lane and the three other words of each final vector. The same CUDA 13.2 executable supplies the hardware SASS and simulator PTX. [Probe](chase.cu) · [Archived executable, disassembly, effective configurations and launch logs](evidence.tar.gz)

| Access | RTX 5080 cycles/load | Baseline cycles/load | Global 23-cycle diagnostic | Scalar 23 | Scalar 23 and vector 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ld.shared.b32` | 28.00 | 34.00 | 28.00 | 28.00 | 28.00 |
| `ld.shared.v4.b32` | 40.00 | 36.72 | 30.72 | 36.72 | 39.72 |

The slope divides the increase in the in-kernel `clock64` interval by the number of additional dependent loads. Both 64→192 and 192→320 loads yield the slope shown for each case. Each group executes 32 loads and one loop back edge. All 32 post-warmup native samples at each length agreed exactly. The native medians at 64, 192 and 320 loads were 1,912, 5,496 and 9,080 scalar cycles, and 2,688, 7,808 and 12,928 vector cycles. Simulated whole-kernel cycle differences independently reproduce the in-kernel slopes. [Raw intervals and adjacent slopes](results.csv)

The baseline scalar chain costs six excess cycles per dependent load. Setting the common return latency to 23 reduces both slopes by six cycles, which moves the vector result farther from its measured 40 cycles. The first change assigns a return depth of 23 to scalar word loads. The second adds a depth of 32 for ordinary four-word vector loads. This raises the vector slope by 3.00 cycles, leaving a 0.28-cycle gap to hardware (0.70%). All three scalar clock intervals and whole-kernel totals match the first change exactly. Both changes keep the common return depth at 29. Independent-load throughput, matrix loads and the frequency with which the attention kernel exposes these dependencies require separate measurements.

Each native kernel has two reads of the SM clock and 32 static `LDS` or `LDS.128` instructions in its loop. Each instruction's first destination register supplies the next instruction's address, including across the back edge. The executable makes exactly one CTA resident on one SM per launch. The simulator uses one cluster with one core, the preset's PTX reordering and SASS guidance, and 32 active lanes. Each simulated kernel reports seven shared initialization stores per lane plus the requested number of loads. All target workloads use the same executable digest recorded in each simulator's identity and the native record. [Verifier](verify.py)

## Reproduction

Run on ProArt with the CUDA 13.2 compiler, shared runtime, cuobjdump and nvdisasm. Select the real CUDA runtime for the native measurements. The archive contains the original executable, PTX and SASS to reproduce the instruction stream exactly. The commands below show a fresh build. Supply the absolute simulator and preset paths for the baseline, scalar-only candidate and combined candidate. Use a full toolkit path containing nvdisasm.

```bash
export CUDA_INSTALL_PATH=/path/to/complete/cuda-13.2
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
nvcc -std=c++17 -O3 -cudart shared \
    -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a \
    chase.cu -o chase
cuobjdump -ptx chase >ptx.txt
cuobjdump -sass chase >sass.txt
for words in 1 4; do
    for groups in 2 6 10; do
        ./chase "$words" "$groups" 33 >"native-w$words-g$groups.log"
    done
done
bash run-sim.sh "$baseline_sim" "$baseline_preset" chase baseline
bash run-sim.sh "$baseline_sim" "$baseline_preset" chase global23 23
bash run-sim.sh "$scalar_sim" "$scalar_preset" chase candidate
bash run-sim.sh "$combined_sim" "$combined_preset" chase vector32
python3 verify.py >recomputed.csv
diff -u results.csv recomputed.csv
```

The last two commands check the archived measurements. The timing summary drops the first native sample of each width/length combination. The host also checks all warmup outputs. The original results are in `~/work/e4-20261202-latency-query` on ProArt.
