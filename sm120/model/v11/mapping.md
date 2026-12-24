# Physical KV templates for V11

[main_trace.py](main_trace.py) supplies the
per-request KV addresses used by [trace.hpp](trace.hpp).
The historical grid covers seven profiles, four power-of-two lengths from
131072 to 1048576 and offsets 200000, 300000 and 400000. Every template
in that sweep is **request zero**. The finite-batch projection can place
copies into disjoint address ranges. The [engine](README.md#engine-api)
also accepts independent maps for cached prefill. These maps preserve
request order and the same disjoint arena placement.

## Reproduction

Use little-endian Linux or macOS with Python 3.11+ and NumPy. From the
research worktree root, point `ANDANTE_EXPERIMENTS` to the main checkout's
archived experiments. The first command sequence writes checksums and the
maps. Repeating it checks existing files for equality. A conflict raises
an error. Keep these local per-run files outside the source tree.

```sh
export ANDANTE_EXPERIMENTS="$PWD/experiments"
out="$(mktemp -d)/maps"
python -B -m sm120.model.v11.main_trace --archive "$ANDANTE_EXPERIMENTS" --out "$out"
(cd "$out" && shasum -a 256 -c SHA256SUMS)
python -B -m unittest -v sm120.model.tests.test_main_trace
```

The generator authenticates the historical counter index and footprint
tables, verifies each original `run.json` and `first.i32`, and matches
request-zero metadata to the historical 5080 replay. The 5080 proxy
reused the 5090 IDs and mappings. Its dense input tensors differed.
No service time, traffic counter or final ratio enters the template.
Before export the builder checks valid visits, distinct physical records
and the 32-byte and 128-byte union of serialized addresses. The union
measures a cold footprint. Repeated reads, reuse, eviction, read merging
and auxiliary traffic can change the actual measured transfer counts.

The optional archive tests resolve all B=8 entries via the E5 Native Serial
raw-check index and its source files. They check complete request-zero
metadata equality, including seeds, inputs, weights, ID order and maps.
[The new 5080 acquisition](https://github.com/yuhin777/Andante/blob/2773c1191fd21ef7e71d3d7df07e2d946e7da142/experiments/level2-sm120/e4-operator/v11-main/protocol.md)
exports a separate grid from an unseen seed and verifies GPU-produced
maps against the same mapping rules.

## Encoding

File names are `{profile}-{length}-{offset}.bin`. The header contains eight
little-endian uint32 values in this order.

| Field | Unit or meaning |
| --- | --- |
| Magic | `0x31314d41` or the bytes `AM11` |
| Rows | 1024 |
| Slots | Fixed words per query row, including padding |
| Record bytes | Stored width including scales |
| Passes | KV visits per valid slot from head partitioning |
| Heads | Main head count |
| Length | Final context in tokens |
| Offset | Prepared fixture seed offset |

The body contains `rows * slots` little-endian uint32 values. Each valid word
is the start byte offset within the request's modeled KV arena. The row
and slot are identified by integer division and remainder of the word
index by the slot count. A pass revisits those offsets. `0xffffffff`
marks padding. Preserve row order even when page mapping breaks physical
monotonicity. Each modeled address includes a separate allocation base.
Real GPU allocation bases, virtual-to-physical translation, partition
hashing, CTA admission and instruction issue times remain unknown.

| Profile | Slots | Stored bytes | Heads | Passes | CTA traversal prior |
| --- | ---: | ---: | ---: | ---: | --- |
| ax, mistral | 2048 | 656 | 64 | 1 | FlashInfer swapAB, 64 IDs per tile |
| glm | 2176 | 528 | 64 | 1 | FlashInfer swapAB, 64 IDs per tile |
| csa | 640 | 584 | 64 | 2 | FlashInfer dual-cache, 64 IDs per tile, two 32-head CTAs per row |
| ernie | 2176 | 1152 | 64 | 4 | One Triton grid with query on x, head tile on y, 32 IDs per tile |
| kimi | 2048 | 1152 | 96 | 3 | Three sequential SGLang calls of 32 heads, 32 IDs per tile |
| dots_bf | 2048 | 1152 | 128 | 4 | Four sequential SGLang calls of 32 heads, 32 IDs per tile |
| Lite-DSA | 2048 | 1152 | 16 | 1 | One Triton grid, 16 IDs per tile |

Lite-DSA uses a separate collector and identity slots. Its eight logical
Indexer heads occupy the same 32-head scan as the continuous Mistral
profile. Its Main kernel uses the 16-head geometry above. The 32K and 64K
lengths are available for this scan without extending the historical sweep.

For row `r` beginning at zero, the visible length is
`v = length - 1024 + r + 1`. The source IDs are signed 32-bit,
nonnegative and strictly increasing within each row.

* AX, Mistral, Kimi and Dots use identity slots. ERNIE appends the 128
  local tokens ending at `v - 1` after 2048 older selected tokens.
* GLM expands each of 512 groups to four token slots in increasing order.
  It appends the remaining `v % 4` visible tokens. The rest of the
  2176-word row contains padding. The kernel bounds its tile count by
  actual length. Invalid lanes of a partial final tile can read a shared
  zero buffer. Those addresses are omitted from the KV template.
* CSA gathers the local 128 positions before 512 compressed slots. The
  compact local window starts at logical token `length - 1152`.
  Separate permutation tables map each 64-token logical page to its
  physical page within a pool. The archived fixture stored the hashes
  of both resulting maps. Rebuild them with the small-grid CUDA
  [randperm algorithm](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Randperm.cu),
  [random-key generation](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/DistributionTemplates.h)
  and [duplicate-key handling](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Randperm.cuh).
  The page seeds are the request seed plus 11 and 13. Verify both
  original map digests before relocating the compressed pool after the
  18 compact local pages. The restricted implementation rejects
  unsupported geometries and multiway ties.

For CSA payload offset `a`, split the 584-byte record as follows, using
integer arithmetic on the relative offset before adding the request base.

```python
page = a // 37376 * 37376
lane = (a - page) // 576
payload = (a, 576)
scales = (page + 36864 + lane * 8, 8)
```

The payload contains 448 FP8 bytes and a 128-byte BF16 RoPE suffix.
Multiple scale footers can share a sector. The XV path can reread RoPE
addresses already visited by QK. The template emits the union once per
head pass. L1 visibility, repeated physical reads and writeback timing
require separate counter evidence.

## Traffic outside the KV template

Per head, the query contains 512 BF16 elements for CSA and GLM or 576 for
the other kernels. Each output contains 512 BF16 elements. FlashInfer
passes an FP32 LSE output. Account for ID consumption, lengths, mapping
buffers, layout copies and writes separately. SGLang head partitioning
materializes contiguous Q slices and copies each output slice from scratch.
A single source ID sweep can therefore underestimate range traffic.
The empirical auxiliary coefficients in the [scoring plan](https://github.com/yuhin777/Andante/blob/2773c1191fd21ef7e71d3d7df07e2d946e7da142/experiments/level2-sm120/e5-projection/v11/main-protocol.md)
include the net residual after modeled KV and ID traffic. Adding those
components again would double count them.

FlashInfer swapAB issues a next-tile prefetch and requests evict-last
for the bulk KV path. CSA requests evict-first for bulk data and
fetches scales separately. Cache hints are not guarantees. The simulator
uses explicit replacement assumptions. Effective L2 requests from
prefetches and duplicated loads and the order of CTA progress are not
identified by these templates. Treat calibrated residuals and tests of
access ordering, set sampling and replacement policy as separate evidence.

## Archived implementation references

All paths below are relative to `$ANDANTE_EXPERIMENTS/level2-sm120`.

* `e05-operator/results/20261221-prepared-batch/ready/bundle/` contains
  `operator_input.py` and `package4/{batch,reference,dsa,dsa_native,dsa_sglang,dsa_sglang_upstream}.py`.
  `gpu/artifacts/confirmed` under the same run supplies the original tensors.
* `e04-validation/results/20261208-analytical-v1/flashinfer-4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/include/flashinfer/attention/sparse_mla_sm120/`
  contains `kernels/fp8_prefill/{tile_config,smem_layout,prefill_swapab,prefill_mg,xv_rope_mma}.cuh`,
  `model/kv_cache_traits.cuh` and `common/kv_cache_io.cuh`.
* `e07-design-space/results/` contains `20261221-model-audit/calibration/`,
  `20261222-contention/input/counters.csv` and `20261221-serial-sweep/raw-check.csv`.
* `e05-operator/results/20261222-cache/history/tables/footprint.csv`
  supplies the archived distinct-record and aligned union counts.
