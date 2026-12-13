# Persistent SM120 attention

[The simulator entry](persistent.cu) executes the preceding scan's consumer on the
same ordinal. Only launch it under the Andante simulator with a matching
[manifest](../manifest.py). The inline controls have no hardware implementation.

## Build and check

Run these commands from `tools/flashgpu-sim/andante-sm120` in a CUDA 13.2 build environment.
Set `FI` to a read-only [FlashInfer checkout at 4f3c43c](https://github.com/flashinfer-ai/flashinfer/tree/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee)
and `OUT` to a fresh absolute build directory outside the source tree.
The adapter checks the three files from which it extracts native fragments.
Use the pinned checkout for all transitive includes. The generated fragments
retain the upstream notices and stay in the build directory.

```bash
set -e
mkdir -p "$OUT"
python3 attention/adapt.py "$FI/include" "$OUT/generated"
g++ -std=c++17 -Wall -Wextra -Werror -pedantic attention/panels_test.cpp -o "$OUT/panels_test"
"$OUT/panels_test"
flags=(-std=c++17 -O3 --expt-relaxed-constexpr --use_fast_math
       -gencode arch=compute_120a,code=sm_120a
       -gencode arch=compute_120a,code=compute_120a
       -I"$FI/include" -I"$OUT/generated")
for p in 1 2; do
    nvcc "${flags[@]}" -DANDANTE_PANELS=$p -Xptxas=-v -c attention/persistent.cu -o "$OUT/p$p.o"
    nvcc "${flags[@]}" -DANDANTE_PANELS=$p -cudart shared "$OUT/p$p.o" attention/tail.cu -o "$OUT/tail$p"
    python3 manifest.py create "$OUT/tail$p" andante_attention "$OUT/tail$p.json" \
        --schedule attention/tail.json --panels "$p"
    mkdir "$OUT/image$p"
    (cd "$OUT/image$p" && cuobjdump -xptx all -xelf all "$OUT/tail$p")
    selected=$(grep -l andante_idx_submit: "$OUT/image$p"/*.sm_120a.ptx)
    python3 manifest.py verify "$OUT/tail$p" "$selected" "$OUT/tail$p.json"
done
```

Check ptxas register allocation, stack size and spill loads/stores for each
build. A surviving `setmaxnreg` instruction does not establish register
residency. Inspect both MMA forms, panel fences, byte counts, status branches
and the back edge for the two passes. PTX simulation can omit local-memory
traffic introduced by ptxas. Account for spills and any missing native issue
guidance before using timing results.

The host test checks separate list tails and phase progression for every
local length 1–128 and compressed length 0–512 with both panel counts.
To run the CUDA fixture, set `BUILD` to the absolute Andante simulator build
directory. Use a fresh copy of the staged profile for each replay.

```bash
for p in 1 2; do
    for mode in tail fault; do
        args=()
        if [[ $mode == fault ]]; then args=(--fault); fi
        cp -R "$BUILD/sparse-5090" "$OUT/$mode-run$p"
        (
            cd "$BUILD/simulator"
            source setup_environment
            cd "$OUT/$mode-run$p"
            ANDANTE_MANIFEST="$OUT/tail$p.json" "$OUT/tail$p" "${args[@]}"
        )
    done
done
```

[The fixture](tail.cu) runs one ordinal at positions zero and five, followed by
drain. It checks the ID prefix and all padding, separate page mappings, BF16
values and sink-inclusive base-two LSE across 64 heads. All logits are zero.
The local list has one entry in the first query and six in the second. Only
the second query has a compressed entry. Invalid KV rows contain poison.
The fault case poisons a scale visible only during the second scan. It checks
that the already admitted consumer finishes both passes and that the failed
tile never reaches mapping or attention. Discard all operator outputs on
failure. The analytic check covers a small exact case. For general inputs, compare
against the [original consumer](../../../../experiments/level2-sm120/e04-validation/rtx5090/sparse/attention.cu)
with identical slots and `lse_scale = 1`.

## Launch contract

Pass `andante_attention(schedule, waves, scratch, first_generation, status)`
a device array of [Tile pointers](tile.h) indexed by
`wave_index * gridDim.x + blockIdx.x`. Start at generation one. A null pointer
omits a scan. A zero-row descriptor still submits. Include the all-null drain
in `waves` and provide one final status word per ordinal. Each pointer and its
input ranges must remain valid through consumption. Supply tile-relative
query and output bases, request-relative page tables, separate page pools
and disjoint writable ranges. Page entries are nonnegative and mapped slots
fit signed 32 bits. Follow the [descriptor and residency contract](https://github.com/yuhin777/Andante/blob/567de5f2795287917ef709647cd56ebff4e745a7/doc/andante-sm120/supported_ptx.md).
Use 384 threads, one CTA per participant, and the matching dynamic allocation.

| Panels | Scratch byte offset | Dynamic shared bytes |
| --- | ---: | ---: |
| 1 | 67,328 | 67,584 |
| 2 | 98,048 | 98,304 |

The kernel counts nonnegative IDs with warp reductions in released scratch,
publishes both mapped lists at a CTA barrier and reuses them for both head
passes. Only actual 64-entry tiles advance the cursor. I/O arms exactly
`448 * valid_entries` bytes, zeroes absent operands locally and waits for
all math releases before reuse. The math path retains the QK rotary words
through FP8 XV, overlays the dead panel for transposed BF16 XV reads and
joins I/O before staging output. This preserves the pinned numerical order
while changing the panel lifetime and memory access pattern.

## Operand staging and register allocation

The two math warp groups raise their per-thread limit to 216 only inside
the math branch. The I/O group lowers its limit to 72 inside its branch.
Each group restores 168 before reconvergence. Both arrangements use
64,512 registers across the CTA. A low limit carried through a common
loop header can force the compiler to spill math state in both branches.
Compare the marked image with the [native controls](../../../../experiments/level2-sm120/e05-operator/andante/README.md).

The input query is already rotated. When its address is 16-byte aligned,
each lane copies eight BF16 values at a time into the padded non-rotary
array or the rotary array. The group and row strides preserve alignment.
The fallback uses the pinned scalar copy. Both paths finish at the same
math barrier before reading fragments.

Group adjacent E4M3 weights in one conversion and aligned two-byte store.
For rotary XV, permute each 16-byte column by XOR with the low three row
bits. Apply the same permutation to each writer and matrix-load address.
The transposed two-matrix load supplies the B fragment. The four-matrix
load supplies A. These permutations preserve the logical operands,
the two passes and the reduction order.
