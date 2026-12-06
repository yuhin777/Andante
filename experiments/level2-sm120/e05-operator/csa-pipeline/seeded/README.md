# E1 compact prefill fixtures

Use the [Level 1 shared baseline](../../../../level1-rtx5090/shared-baseline/) and the FlashInfer revision and four source hashes pinned in its `reference.py`. The adapter checks the three E1 Python sources against the Q1024 matrix manifest. It requires a little-endian SM120 CUDA host with PyTorch, Triton, FlashInfer and NVML bindings. The files in this directory can also run beside copies of `batch.py`, `prep.py` and `reference.py` by passing `--e1 .`.

## Reproduction

From this directory, set `RESULTS` to an empty run directory and `E1_ARCHIVE` to the matrix's per-point JSON directory. Use an unmodified RTX 5090 E1 environment for strict pairing.

```sh
E1=../../../../level1-rtx5090/shared-baseline
python paired.py --e1 "$E1" --batch 1 --length-k 128 --prep-inputs \
  --archive "$E1_ARCHIVE/b1-h128k-q1024.json" --require-replay-match \
  --output "$RESULTS/b1-h128k"
python check_bundle.py --require-archive-match "$RESULTS/b1-h128k"
python paired.py --e1 "$E1" --batch 32 --length-k 256 --seed 20261217 \
  --prep-inputs --output "$RESULTS/independent-b32-h256k"
```

The final contexts are 128 or 256 Ki tokens. Every request adds 1,024 rows. The paired seed is 713, with E1's separate model stream and per-request history streams. The independent run uses fresh weights and histories. By default every request is exported. `--emit first` or `--emit none` reduces output storage while retaining the complete batch's E1 numerical validation. Each output directory must be new.

PyTorch uses the GPU's SM count to set the grid and generator advance for normal draws. To reproduce the 170-SM grid on another SM120 device, compile the following library and add `--rng-library "$RESULTS/randn.so" --replay-splits` to the generation command.

```sh
nvcc -arch=sm_120 -shared --compiler-options -fPIC randn.cu -o "$RESULTS/randn.so"
```

The library implements the contiguous E1 Philox draws using 256 threads per block and at most 170 × 1,536 threads. The override is scoped to single-threaded fixture construction. The explicit projection path disables reduced-precision BF16 matmul reductions and reconstructs the B1 split counts from the archived Q1024 Nsight `gridZ` and reduction types. It uses eight BF16 partials for the head-weight projection, two BF16 partials for local KV and two FP32 partials for each compressor. Sums use FP32 before conversion to the projection dtype. B32 uses ordinary unsplit projections. This reconstruction is for numerical comparison. Do not use its eager Python execution time as a native timing measurement.

The original archive fingerprints shared weights, request-zero hidden inputs, previous hidden inputs, historical index records and pre-append KV tables and bytes. It also stores per-request hashes for dynamically selected IDs, batch-global compressed slots and native outputs. Input mismatch stops generation unless `--diagnose-input-mismatch` is set. Replay mismatches stop generation with `--require-replay-match`. A completed run with any discrepancy is marked `diagnostic`. A strict audit checks both hash families. Independent inputs have no archive match claim.

## Hand-off to the operator

In a Python process with this directory on the import path, call `case, fingerprints, environment = paired.build_case(e1_path, batch, length, seed)`. The optional `rng_library` is a Path and `replay_splits` selects the numerical replay described above. The function disables TF32. A fresh case has resident history and shared model parameters. For the complete native boundary, call `case.full()`. The constituent operations are `query, weights = case.prepare()`, `case.select(weights)`, `case.count_and_map()` and `case.attend(query)`. The first command includes projection, compression, quantization and append. The selector reads `case.q_index`, `case.qs`, `case.k`, `case.ks` and the FP32 weights. The two physical pools and their page tables are in `case.pools` and `case.tables` in local-then-compressed order.

Each tensor file is contiguous, little-endian and headerless. The metadata records shapes, types, sizes and SHA-256. `prep/` contains one copy of the shared parameters and all request inputs. Use `hidden[B*1024,4096]` in request-major order. Multiply by the transpose of each projection matrix. The Hadamard transform is applied on the right. The `previous_D[B*4,4*D]` arrays are already projected prior-chunk compressor state for D = 128, 512. The full-chunk and compressed RoPE tables each have 32 columns.

Each `request-NNN/` contains a single request's shared history. The same physical pool is indexed by all of its queries. For request index b, the batch-global slot is the request-local slot plus b times that pool's resident slot count. Concatenating request-local tables for a batch requires either this base adjustment or separate request pointers.

* `q_idx` and `k_idx` have 68 bytes per head or key. Adjacent MXFP4 E2M1 codes occupy the low then high nibble. Four E8M0 scale bytes cover groups of 32 dimensions. The E1 packer uses round-to-nearest-even and the power-of-two ceiling of the group maximum divided by six.
* `n_visible[r] = (first + r + 1) // 4` where `first = length - 1024`. E1 uses its native-order FP32 head reduction, larger logical ID on a score tie, and ascending output IDs. All rows here have 512 winners and a 128-token local window.
* `table_main` and `table_extra` are int32 page tables. A nonresident page has value −1. For logical token t, page p is `table[t // 64]` and lane j is `t % 64`. In each corresponding packed pool, the byte offset of the payload is `p*37376 + j*576`. The first 448 dimensions are E4M3 with seven scales. The final 64 dimensions are BF16. At `p*37376 + 36864 + j*8`, the first seven bytes give multipliers `2^(byte-127)` for the 64-element groups. The last byte is zero. The local pool has 18 pages and the compressed pool has `length/256`.
* The pools and index keys contain the appended chunk. For boundary C, overwrite every new slot from preparation before it is consumed. The `ak` compatibility view decodes the same values to BF16, compressed slots first. Only this view uses an offset of `N_c` in `local_map`. A timing model must charge the layout it uses.
* `ref_ids`, `ref_extra`, `ref_local`, `native_out` and `ref_out_fp32` are validation-only files. The two slot arrays separately address their respective pools. E1 independently checks MXFP4 scoring, exact selection, mapping, appended cache bytes and dense sink-softmax attention. The adapter also checks every physical page against E1's logical cache, replays selection after poisoning observables, and computes a dense FP32 reference from the decoded pages with TF32 disabled. Native FlashInfer uses FP8 XV weights and the original E1 error envelope. Evaluate a BF16 consumer against the dense reference with its own agreed tolerance.
