# Index-only replay

The [stream driver](../case.sh) launches one four-row request at a time with
the same absolute service in both arms. Each request has a disjoint arena
of at least 16 MiB, as required for a single launch by the XRT wrapper.
Native uses two scoring helpers per hart and unrolled full-line stores
to publish the entire list to DDR after local selection. Both arms pay
the instruction preload, publication, drain and status readback. This
isolates the cost of providing DDR IDs. Native can keep IDs in SMEM when
running Main, so these timings do not substitute for index phases within
the layer.

| Profile | D128 index heads | Exclusive bound at visible length n | Budget |
| --- | ---: | --- | ---: |
| glm | 32 | floor(n/4) | 512 |
| csa | 64 | floor(n/4) | 512 |
| ernie | 64 | n − 128 | 2048 |
| kimi, mistral | 32 | n | 2048 |
| dots3, axk2 | 64 | n | 2048 |

The labels describe synthetic index shapes. Kimi and Mistral share identical
index fixtures. So do dots3 and A.X-K2. Do not count either pair twice in an
aggregate or infer consumer behavior. There is no mapping, local window,
group expansion or attention in this experiment.

From the repository root, choose a new directory for each case.

```sh
stream=experiments/level3-rtl/e12-kernel-performance/stream
bash "$stream/case.sh" "$BUILD" "$OUT" index glm 2304 2 0
python3 -B "$stream/index/check.py" "$OUT/input"
```

The arguments after the case directory are family, profile, original tokens,
request count (1–26) and active Main heads (zero). Use at least 131 tokens.
The maximum history is 1,048,576 tokens. The largest eligible bound is
262,144 compressed keys or 1,048,576 token IDs before any local exclusion.
Large shapes require independent qualification and ample memory for all
raw K64 words. The descriptor limits do not imply replay coverage.

For a CPU-only check, use the optional score mode and tie witness.

```sh
FIXTURE_ONLY=1 bash "$stream/index/build.sh" "$TEST" ernie 131 1 auto --ties
python3 -B "$stream/index/check.py" "$TEST"
```

The default Native selector uses resident SMEM scores and a four-vector
histogram through 8,192 padded keys. Larger rows use DDR scores and the
existing selector, with tiles above 12,288 keys for Top-512 and above 8,192
for Top-2048. The optional modes are `unroll4`, `scalar` and `ddr`.
The separate two-row R-B producer is specific to the 18 and 24 Ki CSA comparisons.
Do not infer which schedule wins on a new shape without a matched replay.

Each Native producer processes whole 64-key blocks. Tail work is charged
and checked. The Folded descriptors and both selectors use the true causal
bounds. For resident Top-2048, each compacted eight-lane vector is fully
loaded before overwriting any score with a retained ID. The write position
cannot pass the read position. The next histogram starts above both
candidate planes once compaction has consumed the raw scores.

The oracle reuses the E6 CSA packed MXFP4 generator with index seed
`0x56b362ed ^ (0x97531caf * j)` for request j. Bounded integer magnitudes and
block scales give exactly representable K64 feedback values. Signed FP32
weights exercise the ordered weighted-ReLU reduction. The checker verifies
every Native K64 word, padded score and TMA copy, every live Folded K64 word
and normalized rank, Native local IDs, both DDR lists including −1 tails,
all guards and the frozen inputs. It requires empty Main traces. The separate
CPU check rereads the descriptors and recomputes ordered lists from the
reference scores. A CPU check or ISA audit alone supplies no RTL timing.
