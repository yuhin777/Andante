# V2 dots3 BF16 diagnostic

This [E12 diagnostic](../../../../doc/openbpu4/folded/experiments.md#bf16-diagnostic) runs two independent 14 Ki requests. Each appends four causal rows. The Indexer uses 64 D128 MXFP4 heads and selects 2,048 logical token IDs per row. Main consumes heads 0–7 of 128. This partial-head run cannot establish completed-row throughput or power.

## Preparation and control

[prepare.h](../../../../openbpu4/sim/dots3/prepare.h) ports the synthetic non-sliding [E5 dots3 fixture](../../../level2-sm120/e05-operator/prefill/native/operator_input.py) to the CPU. It shares generated model matrices across requests and uses private histories and identity maps. The normalized 1,024-component Q latent receives the factor sqrt(5). The 64-channel K tail receives RMS normalization before rotation. Each incoming key and all 64 index heads use the rotary and Hadamard transforms before E2M1 packing. The host uses its own random streams, matrix reduction order and BF16 rounding. It makes no bitwise comparison to CUDA-generated inputs or claim about a trained checkpoint.

[layout.h](../../../../openbpu4/kernels/dots3/layout.h) reserves 32 MiB per request, including all 128 query heads, per-token maps, poisoned outputs, pitched scores and ID lists. A logical visit loads the corresponding identity-map word and issues one 1,152-byte transfer. The list includes eligible current tokens and has no expansion, local-window pass, or sink. The low 512 components of each BF16 record supply V.

Native uses two score helpers and the tiled selector. It fences the list at SMEM offset `0xe000`, then moves the overlapping list down to `0xd800` in ascending addresses. The row survives the selector in an FPR. Folded reloads each joined row directly at `0xd800`. Its third warp submits the independent scan in the mixed launch. Both paths share the exact linked Main bytes.

| SMEM offsets | Owner |
| --- | --- |
| `0000–23ff` | One M8 query with 36 BF16 K16 panels |
| `4800–d7ff` | 32 KV records with a nine-line pitch |
| `d800–f7ff` | All 2,048 live IDs |
| `f800–f8ff` | Running maximum, denominator, alpha and 32 byte offsets |
| `ff00–ff7f` | Native row before selection |
| `ff80–ffff` | Mixed submission descriptor |

Warp 0 gathers 32 tokens against slot 14, signals 8, waits on 9 for QK and publishes 11 after BF16 PACK. Warp 1 issues two strips of 36 ordered K16 updates through direct layout 2. It issues both 16-token PV steps over D512 through layout 4, then commits to 3. Each slot flips once per slab. Warp 0 waits for 3 before correcting the numerator or replacing the slab. A Native CTA consumes 64 slabs. A Folded consumer CTA covers two rows and 128 slabs. Slots 0–2, 4–7 and 12 retain the Native producer protocol.

TMEM group 0 holds logits, a 64-column mass region with the high 32 initialized to zero, and the BF16 packed A. Groups 1 and 2 keep the independent running numerator and tile PV. The maximum starts at negative infinity. The denominator starts at zero and uses the pairwise sum of 32 FP32 masses. The exponential uses the shared scalar polynomial on the logit difference times log2(e). PV starts at +0, uses only BF16 weights, and retains the first K16 result as C. BF16 PACK acquires no sigma. Scalar `FMUL.S` and `FADD.S` round the correction separately. Divide one by the safe denominator, multiply, and narrow to BF16. There is no LSE output.

## Verification

From the repository root, use fresh output paths on the RTL host.

```sh
e12=experiments/level3-rtl/e12-kernel-performance
openbpu4/sim/build-inputs.sh "$OUT" dots3
(cd "$OUT" && sha256sum -c SHA256SUMS)
```

This standalone step builds and compares the shared Main section, interprets warp 1 with successful command responses, checks arithmetic witnesses, and freezes both request arenas and the ordered oracle. The reference verifies every active output against a separate FP32 dense softmax with absolute tolerance 0.0015 and relative tolerance 0.015. All inputs and expected files remain local. The [paired driver](../run.sh) builds its own fixture in a fresh directory.

```sh
"$e12/run.sh" "$RUN" dots3
```

The frozen checks compare the two K64 boundaries, Native scores or Folded ranks, ordered IDs, physical map and TMA addresses, every K16 return, FP32 mass windows, output bits and unchanged guard bytes. A standalone fixture check does not verify RTL. Retain the generated input and oracle hashes, build identity, traces, wall time and final status with the paired run.
