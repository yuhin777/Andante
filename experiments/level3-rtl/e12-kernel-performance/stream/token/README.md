# BF16 sparse MLA streams

Build a private fixture for the [stream driver](../) from the repository root.
Use a new output directory per profile and request count.

```sh
token=experiments/level3-rtl/e12-kernel-performance/stream/token
bash "$token/build.sh" "$OUT" ernie 2304 2 8
(cd "$OUT" && sha256sum -c SHA256SUMS)
# After each complete stream replay
"$OUT/fixture" check "$OUT" "$NATIVE_RAW" native
"$OUT/fixture" check "$OUT" "$MIXED_RAW" mixed
```

The arguments are output directory, profile, final context length, request
count and active Main heads. Use 1–26 requests, multiples of eight heads up
to the total below, and lengths divisible by 64 up to 512 Ki, subject to
the combined 4 GiB limit for all requests. The shortest
admitted length is 2,112 for dots3 and Kimi or 2,240 for ERNIE. Each of
the four suffix rows has more than 2,048 eligible candidates. This bound
keeps every selected ID valid. The index-only driver covers shorter lists.

| Profile | Index heads | Main heads | QK scale | Visits in one softmax per head |
| --- | ---: | ---: | --- | --- |
| dots3 | 64 | 128 | 1 / √192 | 2,048 selected visible positions |
| kimi | 32 | 96 | 1 / √192 | 2,048 selected visible positions |
| ernie | 64 | 64 | 1 / 16 | 2,048 selected remote positions followed by the most recent 128 positions |

The [E5 synthetic shapes](../../../../level2-sm120/e05-operator/prefill/native/operator_input.md)
and [E12 dots3 ordered arithmetic](../../dots3/README.md) define the CPU
preparation and the timed operator. Synthetic hidden states and histories
are private per request. All requests share generated weights. Kimi skips
index rotation and the index Hadamard transform. Only dots3 rescales the
normalized Q latent and normalizes the rotary part of K. ERNIE uses an
RMS epsilon of 1e−6. Its per-head sink initializes the maximum and a unit
denominator with zero numerator. The local positions are derived from the
causal frontier on device, each through the same identity-map lookup and
nine-line BF16 transfer as a selected token.

Timing starts with prepared operands resident. It excludes CPU projection,
normalization, rotation, model generation and history construction. Full
heads cover a synthetic, freshly indexed sparse-attention layer at that
boundary. They do not validate checkpoint equivalence or GPU library
schedules. Partial heads never qualify for completed-row throughput.

The build patches only isolated copies of the [device sources](../../../../../openbpu4/kernels/dots3/)
and the [CPU oracle](../../../../../openbpu4/sim/dots3/). Up to 8,192
remote keys use two Native helpers, SMEM scores and an unrolled resident
histogram. Longer histories use the tiled DDR selector. Set
`TOKEN_SCORES=ddr` for a short-history control. Both arms reuse a single
selected list per row across sequential M8 groups. Each group loads its
own query, gathers the support again, resets the running attention state
and writes a separate BF16 output. The 128-slot row pitch is shared across
profiles. Extra slots remain poisoned.

Histories through 16 Ki retain a 32 MiB arena per request and a 64 KiB
DDR score pitch. Histories above 16 Ki through 32 Ki retain a 64 MiB
arena with a 128 KiB pitch. Longer histories use separate, densely
allocated arenas. Each contains its own index keys, four power-of-two
score rows, ID lists, identity map, optional sink, all 1,152-byte KV
records, queries and outputs. The build rejects any stream that cannot
fit into one 4 GiB DDR window. The Native selector still stages at most
8,192 scores per copy. The simulation reference checks each tile address,
its rounded final transfer and every repeated pass.

The build verifies the ISA, linked Main identity and the issuer command
sequence. The oracle validates every active result against dense FP32.
Simulation mode writes intermediate traces separately from the launch
image. The post-replay checker compares both ordered K64 returns, scores or
ranks, ordered IDs, all map and TMA visits, K16 QK and PV returns, FP32
masses, all output bytes and guards. Preserve the input hashes and both
checker logs. A CPU fixture pass alone establishes no RTL measurement.

## U250 board fixtures

Set `OB4_BOARD=1` to omit simulator probes. This changes only host
trace capture and readback checks. Inputs, kernel generation, ordered
MXFP4 and BF16 arithmetic, dense checks and guarded DDR images are
identical to simulation. Use one shared fixture for both arms. Set
`OB4_BOARD_JOBS` to 1–6 (default 1) to run independent CPU requests
concurrently. The shared projection weights retain their serial order.

```sh
OB4_BOARD=1 bash "$token/build.sh" "$OUT" kimi 8192 1 96
OB4_BOARD=1 OB4_BOARD_JOBS=6 bash "$token/build.sh" "$LONG" dots3 524288 6 128
```

For request `j` and suffix row `r`, start at byte `j * REQUEST_BYTES`
using wide offset arithmetic. The reference `expected/attention.bin`
is a complete DDR image with Main outputs updated. Overlay one of the
following little-endian rows in request-major, then row-major order.

- Folded writes 2,048 uint32 IDs from `expected/ids.bin` at
  `INDEX_IDS + r * 8192`.
- Native with DDR scores writes `INDEX_KEYS(HISTORY)` FP32 scores from
  `expected/scores.bin` at `SCORES + (r << SCORE_LOG2)`. The reference
  has no row padding. Keep untouched DDR padding in the comparison.
- Native with `LOCAL_SCORE_OFFSET` keeps scores and IDs in SMEM. Compare
  the unmodified attention image. These internal values are invisible
  to board readback.

The board-mode `fixture check` commands above accept a readback directory
containing only `output.bin`. They verify every DDR byte including guards.
They do not establish agreement on internal score or K16 traces.
