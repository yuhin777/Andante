# RTX 5090 timing controls

Build each short program with the same native CUDA 13.2 toolkit on the RTX 5090. Use shared CUDA runtime linkage and include both PTX and machine code, so exactly the same executable can run against the release simulator. Save the executable digest and the three staged profile files for each replay. Compile with each source's own name. [Release build, observer and replay commands](../release-forward.md)

```bash
mkdir "$OUT/images"
for src in "$J"/timing/*.cu; do
    name=$(basename "$src" .cu)
    nvcc -O3 -std=c++17 -lineinfo --cudart shared \
        -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]' \
        "$src" -o "$OUT/images/$name" || exit 1
done
for slices in 8 24; do
    nvcc -O3 -std=c++17 -lineinfo --cudart shared -DFIXED_SLICES="$slices" \
        -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]' \
        "$J/timing/k64-tile5.cu" -o "$OUT/images/k64-tile5-$slices" || exit 1
done
```

Run the native executable in a fresh process, retaining each record and its checksum or fragment checks. Repeat the same arguments on the simulator with one sample per input in a new directory containing the staged sparse profile. Source its environment, verify the runtime and adjacent helper against the build manifests, and check the executable's resolved library before running. Each duration below uses the in-kernel SM clocks, with the host launch excluded.

| Program | Arguments | Measurement |
| --- | --- | --- |
| `address-edges` | No arguments | Five shared-load tests cover affine displacements, an observable intermediate, a rewritten base, a predicate and a control-flow merge. |
| `pack-edges` | No arguments | Check packed words across producer, width, shift, alias, predicate and escaping-operand variants. |
| `half-select` | Selection 0/1/2, repetitions | Low half, high half or both. Divide the difference between 20 and 4 iterations by 128 dependent operations. Every lane checks the floating-point feedback. |
| `shared-dependent` | Form 0, word stride, repetitions, active lanes | One dependent scalar load per step. Compare strides 0, 1, 2, 4, 8, 16 and 32. Stride 99 gives two lanes the same word. Vary the active lanes over 1, 8, 16 and 32. |
| `shared-independent` | Warps, stride 1/8, repetitions | Compare 1, 4, 8 and 16 resident warps issuing eight independent loads. Divide the span difference by 128 loads and the number of warps. Verify each lane's checksum. |
| `bf16-straight` | Warps, chains, count 32/96, samples | Compare dependent and saturated dense BF16 K16 service. Run 1 warp/1 chain, 1 warp/4 chains and 8 warps/4 chains. |
| `tensor-rearranged` | 2 warps, mode 5, count 64/192, samples | Two adjacent warps execute four K64 then four K32 instructions that reuse each other’s accumulators. Compare the long-minus-short slope. |
| `warp-mix` | Partner warp 1/4, class mask 0–3, count 32/96, samples | Warp 0 and its partner each issue a single instruction class. Mask bits 0 and 1 select K64 for warp 0 and the partner respectively. Compare occupancy on different and shared tensor partitions. All 1,024 accumulator values are checked. |
| `k64-straight` | Warps, chains, count 32/96, samples | Native calibration uses straight-line OMMA code at 1 warp/1 chain, 1/4, 4/4 and 8/4. Divide the span difference by 64 additional instructions per warp. |
| `k64-tile` | K64 slices 12/36, samples | 32×24 tile with three warps. The host checks all FP32 outputs against the independent matrix product. |
| `k64-tile5`, `k64-tile5-8`, `k64-tile5-24` | K64 slices 8/24, samples | 16×40 tile with two warps. Compare looped and fixed-length compilations, keeping all 1,280 output values. Divide the span difference by 80 additional OMMAs per warp. |
| `k64-mixed` | Warps 1/8, mode 1/2/3/4, count 64/192, samples | Four independent chains interleave K32 and K64 or use a single instruction type. Check the actual SASS order and every output before interpreting service slope. |

For K64, use the registered 21 paired blocks and 21 post-warmup spans per length. Keep per-block values and report the median paired slope. Verify that the disassembly of the actual embedded function contains the intended instruction sequence. The loader prints the verified function-text digest, number of mapped static MMA instructions and issue edges. Keep the fallback message when native ordering cannot be verified. [Registered K64 service control](../../rtx5090-k64/)
