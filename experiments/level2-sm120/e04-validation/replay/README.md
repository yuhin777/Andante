# B1/H128K/Q1024 sparse replay

The host adapter launches the kernels from FlashInfer revision `4f3c43cf9029a5028fb0b8e039e91f75b44d6fee` and the Triton modules compiled by the native capture. Every launch uses stream zero. The 1,024 new queries start at raw token 130,048. The resident selector sees 32,768 compressed keys and produces 512 ordered IDs per query.

| Stage | Grid × block | Dynamic shared bytes | Inputs and device result |
| --- | --- | ---: | --- |
| Row metadata | 4 × 256 | 0 | Consume cumulative lengths and causal offset. Write 1,024 bound pairs and four class masks. |
| Resident class 0, four slots | 84 × 384 | 86,640 | All four masks exclude this class, so its grid retires without writing any IDs. |
| Resident class 1, two slots | 84 × 384 | 86,640 | Process 512 two-query work units with one scratch slice per resident CTA. Write IDs from MXFP4 Q/K, packed scales and FP32 head weights. |
| Triton count | 1,024 × 128 | 16 | Count generated valid IDs for each query. |
| Triton map | 1,024 × 128 | 0 | Read those IDs and counts, index both original page tables and write both physical slot lists and the local lengths. |
| DSv4 dual-cache attention | 2,048 × 384 | 97,936 | Consume generated slots and lengths, the 18-page local KV pool, 512-page compressed KV pool, BF16 queries and 64 FP32 sinks. Write 33,554,432 BF16 head values. |

The indexer and attention code instantiate upstream kernels with their original templates. The host setup follows the pinned resident dispatch and prefill descriptor. Count and map are packaged with both the captured PTX and native ELF images. In the full mode the capture supplies device inputs before the sparse boundary and expected results for host comparison after completion. The harness poisons intermediate and destination buffers before the first launch. It checks every ID, count, local length and physical slot exactly. Across every BF16 value it requires finiteness, absolute error at most `0.005 + 0.03 × abs(reference)`, and relative RMS error below 0.05.

## Run on the RTX 5080 host

Create both seeds with the [native capture driver](../native/). Use Andante revision `827901d` to reproduce the frozen timing results. Use the same [SM120 preset](../../../../model/rtx5080/) and patched simulator build for both. Supply the CUDA 13.2 toolkit with nvcc, ptxas, fatbinary and nvdisasm. The run verifies the capture manifest and the packaged module and executable hashes.

```bash
bash build.sh "$flashinfer" "$captures/seed-713" "$bin"
for seed in 713 714; do
    for mode in metadata mapping full; do
        OMP_NUM_THREADS=4 bash run.sh "$sim" "$preset" "$bin" \
            "$captures/seed-$seed" "$mode" "$output/$mode-$seed"
    done
done
```

The metadata diagnostic runs the first two launches and checks the computed bounds, all four class masks and the untouched ID buffer. The mapping diagnostic supplies the saved ID buffer, then runs the real count and map kernels with both page tables. It checks 1,024 counts, 1,024 local lengths, 131,072 local slots and 524,288 compressed slots per phase.

Each mapping or full process records CUDA events around consecutive launches. The first interval starts from a fresh process. Host uploads bypass modeled cache fills under the preset. The second interval reuses the same allocations after the first interval's result checks. Zero configured kernel launch latency and the model's stream handling affect elapsed time. The full native adapter control can be run with `"$bin/replay" "$captures/seed-713" "$bin" full` under the physical CUDA runtime.

The fragment runs used an earlier executable with the same index, count and map code. The final executable also sets the attention sink in the cold descriptor, which the upstream kernel reads. Native runs of the final executable matched all 33,554,432 BF16 encodings and all integer arrays on both seeds. Source and executable identities are in the [build record](results/replay-identity.txt). [Seed 713 native check](results/native-standalone-713.log) · [Seed 714 native check](results/native-standalone-714.log)

The first experiment checked the two capture manifests against all 25 files per seed after starting the simulator. The current scripts perform the same checks before launch. [Seed 713 integrity](results/capture-verified-713.json) · [Seed 714 integrity](results/capture-verified-714.json)

Raw simulator logs and process exits for completed runs are in [results](results/).

## First-query attention diagnostic

`bash probe_row.sh "$sim" "$preset" "$bin" "$captures/seed-713" "$output/attention-row-713"` runs both 32-head CTAs for query zero. It links the full adapter's attention object. The launch interceptor checks the original 2,048-CTA geometry and reduces only grid X to two CTAs. The unchanged cold descriptor carries 1,024 tokens, both actual cache pools and the captured nonzero sink vector. Captured lengths and physical slots enter at the attention boundary. The program checks all 32,768 BF16 values against query zero. This launch isolates sink-enabled numerical support and has different occupancy and traffic from the full grid.
