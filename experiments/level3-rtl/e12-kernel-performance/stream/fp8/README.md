# OpenBPU4 FP8-KV sparse MLA profiles

The [stream driver](../case.sh) compares a Native two-helper scan against
the Quad Indexer using the same linked [Main](attention.S). Each profile
uses synthetic prepared operands. A full run here covers one freshly
indexed sparse-attention layer from resident Q, index K, cache and weights
through BF16 output. Model projections, host generation, the rest of the
transformer and checkpoint equivalence are outside that boundary.

| Profile | Index heads | Logical support per row | Main heads | QK multiplier | KV bytes |
| --- | ---: | --- | ---: | ---: | ---: |
| glm | 32 | 512 four-token groups followed by the visible tail | 64 | 1/16 | 528 |
| mistral | 32 | 2,048 selected visible tokens | 64 | 1/√128 | 656 |
| axk2 | 64 | 2,048 selected visible tokens | 64 | 1/√192 | 656 |

Run from the repository root with a new output directory. The arguments
are output directory, profile, context length, number of requests and
active Main heads. Lengths start at 2,304 tokens in steps of 256 and
extend through 163,840 for GLM, 40,960 for Mistral and 32,768 for A.X-K2.
Use 1 through 26 requests and 8 through 64 active heads in steps of eight.
All four suffix rows have more candidates than the selection budget.
Shorter all-qualifying and padded lists belong in the index-only tests.
Only 64 active heads can count a completed original row.

```sh
fp8=experiments/level3-rtl/e12-kernel-performance/stream/fp8
bash "$fp8/build.sh" "$OUT" glm 2304 2 8
(cd "$OUT" && sha256sum -c SHA256SUMS)
# Run these gates on the complete captured streams from each arm.
"$OUT/fixture" check "$OUT" "$NATIVE_RAW" native
"$OUT/fixture" check "$OUT" "$MIXED_RAW" mixed
```

## Inputs and device mapping

[CPU preparation](prepare.h) follows the
[E5 synthetic dimensions and preprocessing](../../../../level2-sm120/e05-operator/prefill/native/operator_input.py)
and the E12 host rounding convention. The CPU random-number implementation
depends on the C++ standard library. Retain the toolchain and input hashes
with each pair. The model seed is 1000713. Request j uses seed 713 + 97j
in a disjoint arena. Each request uses 32 MiB through 32,768 tokens.
GLM uses 72 MiB from 33,024 through 131,072 tokens and 88 MiB beyond.
Mistral continues to use 32 MiB. Both profiles above 32,768 index keys
use a 256 KiB score row pitch and an expanded map region.
The Mistral profile normalizes the input for
its direct index Q projection, applies learned per-head affine log-position
scales and uses interleaved rotation. A.X-K2 projects the concatenated
normalized and original latent vectors with extra gate columns. GLM pools
each component of the four incoming index keys with learned gate and
position terms, before the index mixing transform.

Native uses two scoring helpers, local scores and the unrolled histogram
up to 8,192 keys. Larger profiles use the tiled exact DDR selector in
8,192-key chunks. GLM counts one index key per complete four-token group.
The host compares K64 feedback, both arms' ordered winners and either
Native scores or the Folded rank stream. Native moves the fenced list
from 0xe000 to 0xd800. Folded transfers it directly to 0xd800 after
the writer join. Each M8 uses one Q transfer. Every M8 resolves its own
selected IDs through the identity token map in DDR. GLM appends 1, 2, 3
and 0 original tokens respectively and masks the remaining slots of the
2,176-entry physical schedule before any memory lookup.

There are no pretransposed histories. The latent payload is 512 E4M3
bytes with four little-endian FP32 scales, one per 128 components. GLM
uses arbitrary positive scales. The two rotary profiles round the scales
up to powers of two and append 64 BF16 values. Native software gathers
each compact record by 64-bit LSU reads, paying for any line splits. It
repackages payload and scales into separate SMEM regions inside each
launch. The same slab feeds QK and PV.

## Paired numerical convention

This OpenBPU4 extension preserves the compact FP8 cache, support and
attention scales. Its arithmetic differs from FlashInfer's block-scaled
QK feedback and GLM residual passes. Comparisons apply within the paired
OpenBPU4 profile. Avoid cross-platform bit-equivalence claims.

* For each 64-token slab, QK uses four independent runs of eight ordered
  BF16 K16 MMAs. Layout 1 widens E4M3 exactly with a unity footer. Scale
  each 128-channel subtotal by its FP32 token scale before adding it to
  the running dot, rounding multiply and add separately. The rotary
  contribution uses four separate BF16 K16 steps from zero.
* Apply the profile multiplier and the E12 online FP32 exponential and
  maximum. Padding has negative-infinity logits. Sum unrounded masses by
  adjacent pairs within each group of 16 and add the four sums in order.
* For each latent group use a bound of
  `max(1e-10, max(mass) * max(scale))`. Multiply that bound by the
  rounded reciprocal of 448 to get sigma. PACK converts the product of
  mass and scale times `448/bound` to E4M3. Each half-group uses
  two K32 MMAs on the original unscaled values, then UPDATE performs
  `fma(tile_pv, sigma, old_numerator * alpha)`. Divide by the safe
  denominator through its reciprocal and narrow to BF16.
* The [issuer interpreter](check_issuer_fp8.py) checks linked commands and
  parity with ideal successful admissions. The [CPU reference](reference.h)
  generates every K16 and K32 feedback word, mass, mapped access, copy
  and active output. It also compares each output to a dense FP32 softmax
  and value product on decoded cache bytes, using
  `abs(error) <= 0.012 + 0.05 * abs(reference)`. The exact replay gate
  requires byte equality for all traces and the complete final DDR image,
  including poisoned inactive heads and guards. The CPU checks alone
  establish no RTL measurement.
