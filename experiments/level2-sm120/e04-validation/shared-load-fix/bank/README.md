# Predicated scalar shared-load checks

The RTX 5080 and both simulators returned the expected value for all 32 lanes in every case. The same executable runs one CTA with a single warp. Each iteration issues one predicated `ld.volatile.shared.u32`. Active lanes read a known shared word and inactive lanes retain a sentinel. The embedded SM120a machine code contains one predicated `LDS`. The native GPU ran each case for nine repeats as an output check. Each simulator ran one and nine repeats in separate processes with one modeled SM. [Probe](bank.cu) · [CUDA 13.2 compiler identity, PTX, SASS and logs](evidence.tar.gz)

| Word addresses and active lanes | Kernel cycles at 9 repeats, previous → corrected | Shared bank stall counter per extra iteration, previous → corrected |
| --- | ---: | ---: |
| Consecutive words, all lanes | 1,817 → 1,789 | 4 → 1 |
| One broadcast word, all lanes | 1,817 → 1,789 | 4 → 1 |
| Stride 32, all lanes | 2,087 → 2,059 | 34 → 31 |
| Stride 32, lanes 0 and 31 | 1,799 → 1,789 | 2 → 1 |
| Stride 32, all lanes masked | 1,781 → 1,781 | 0 → 0 |

With a 32-word stride, the warp reads 32 distinct words in the same bank. On the corrected model, this takes 270 more kernel cycles at nine repeats than the broadcast. The two-lane case reaches the configured two-cycle dispatch floor. For the PTX path, `gpgpu_n_shmem_bkconflict` includes stalls from this floor, so the conflict-free case also increments the counter once per load. Subtracting the one-repeat total from the nine-repeat total removes the fixed initialization stores. The timing column covers the whole kernel, including loop control and dependencies. [Per-launch checks and counters](results.csv)

## Reproduction

Use CUDA 13.2 and a separate result directory per simulator. The previous preset and runtime use Andante revision `632be9e`. The corrected preset includes the 64-byte scalar load and 128-byte wide-load settings.

```bash
nvcc -std=c++17 -O3 -cudart shared \
    -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a \
    bank.cu -o bank
for args in '1 0xffffffff' '0 0xffffffff' '32 0xffffffff' '32 0x80000001' '32 0'; do
    ./bank $args 9
done
bash run.sh "$previous_sim" "$previous_preset" bank previous
bash run.sh "$corrected_sim" "$corrected_preset" bank corrected
python3 summarize.py previous corrected
```

To verify the archived output, extract `evidence.tar.gz` in an empty directory and pass its `previous` and `corrected` subdirectories to [summarize.py](summarize.py). The verifier checks one CTA and all 32 outputs for every launch. It also checks that the shared lane-instruction count equals the two 32-lane initialization stores plus the number of enabled lane loads.
