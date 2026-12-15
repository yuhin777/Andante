# Reproduce Folded D32 operands and event counts

Run from the worktree root on a little-endian CPU with IEEE binary32, Python 3.10+ and a C++17 compiler. Keep IEEE default rounding, gradual underflow and explicit FMA. Set `CXX` to the compiler executable. The audit needs an unused result directory, the two E12 mixed C12 archives named in `corpus.py`, the Folded sources and the independent score oracle in this checkout. It creates temporary native executables and full score streams only inside the new result directory.

```sh
tool=experiments/level3-rtl/e13-ppa/v2/cim_d32/workload
results=/absolute/path/to/Andante/experiments/level3-rtl
out="$results/e13-ppa/results/$NEW_RUN_ID/workload"
python3 -B "$tool/audit.py" "$results/e12-kernel-performance/results" "$out"
python3 -B "$tool/check_prior.py" "$out" \
    "$results/e13-ppa/results/20261215-v2-p2-circuits/activity.json"
```

The second command optionally checks the earlier sign-only study. Both commands fail on a mismatch. The audit reads frozen data locally and does not run RTL or compute energy.

## Evidence and arithmetic

- `inputs.json` holds all consumed file hashes, the digest of an internal packed operand stream and causal bounds. A transfer manifest authenticates each file relative to its archive. The CSA generator recreates the selected Q/K ranges. The dots3 loader restores only the output and list poison ranges in the archived arena and requires the full original input hash.
- `domain.cpp` checks the E2M1 code space, product widths, signed zeros and stale storage, scale and FP32 guards, the directed K64 witness set and randomized comparisons with the independent arithmetic header. It checks both row occupancies at every boundary of a 16-key group, head order, Q reloads, release and drain.
- `profile.cpp` evaluates low and high K64 in order, FP32 ReLU, odd MUL, even fused MADD, four lane sums and the fixed tree. The frozen Native score oracle includes all prepared entries. Only live slots produce Folded events, dots and ranks. Scores for masked entries are evaluated only for the finite archived oracle. Never require arbitrary poisoned masked data to be valid.
- `audit.py` verifies the ordered mixed dot, rank, score and selected-ID evidence as well as bank counts and event populations. The two directories with suffix `-h32` use the lower 32 Indexer heads of each prepared H64 row. Only their ordered dots have an archived H64 subset to check. They are domain tests.
- `layout.py` counts group opportunities independently using sets of active keys. `interleave.py` checks proposed alternative schedules against the arithmetic port and ownership constraints and counts Q and K movement. These are fault-free schedule models. The alternative orders do not describe current RTL.

## Local records

The common interface file `tokens.hex` uses one line of unprefixed hexadecimal fields per D32 operation.

```text
q[127:0] k[127:0] qscale[7:0] kscale[7:0] live active partial0[12:0] partial1[12:0]
```

Lane 0 occupies bits 3..0. The nibbles encode sign and magnitude. Magnitudes 0..7 map to 0, 1, 2, 3, 4, 6, 8 and 12 half units. Preserve the sign bit of both zero codes for electrical accounting. A partial is a signed two's-complement sum of 16 products in quarter units. Active is the OR of nonzero products before reduction. The scale fields are raw UE8M0 bytes. A masked line carries prepared operands for test coverage and zero placeholders for the result. A masked read is disabled in hardware. Do not compare its held data to those placeholders.

The file traverses CSA then dots3, request A then B, core 0 then 1, first then last physical key, all 128 issue slots in RTL order, slices 0..3. Every four lines belong to a single issue edge. Window boundaries are discontinuities, not adjacent hardware transitions. An exhaustive tail uses every Q then K code pair broadcast across 32 lanes at unit scale. Exclude these patterns and the windows from any empirical weighting. Use the full tables instead.

Each profile directory contains the following records.

| File | Coverage |
|---|---|
| `profile.json` | Full live events, opportunity counts, source stream digests, striped grouping, alternative schedules and address toggles. The H64 reference records archive cycles and clock periods. |
| `pairs.csv` | Per slice and raw Q,K code pair, signed half-unit values and lane frequency, including absent pairs. |
| `magnitudes.csv` | Per slice and operand, total and sign-one counts by 3-bit magnitude code, count of opposite zero and nonzero-product count. Each product appears once per operand. |
| `transitions.csv.gz` | Nonzero transition counts by slice, scope and raw previous/current Q,K codes. Fixed physical lane, aggregated across lanes. `within` stays inside a live key and `next` crosses to the next live key. Skip masks and idle edges. Omit the first sample after each new descriptor. |
| `groups.csv` | Per slice, contiguous nonoverlapping width and all-zero counts for Q, K and product. Striped groups use stride 32/width within the same 32 dimensions. |
| `events.csv` | Per-slice totals. Slice −1 denotes one shared event per D128 issue, key, rank or address. |

A D128 token uses four D32 words. Hamming counts span active samples, with no invented reset value at the descriptor boundary. `q_flips` and `k_flips` use all raw nibble bits. `held_k_changes` includes completely masked key preloads. `gated_q_flips` uses a per-lane Q latch that holds on K zero, excluding each first enabled sample. `carry_hold` counts bypasses with a valid previous sample. The product must be forced to zero independently of any stale latch. `sign_flips` counts raw sign XOR changes even for zero products. `term_flips` and `partial_flips` use signed integer encodings. Counts exclude metadata and tags unless explicitly named.

Logical bit-pair counts are candidate column activation opportunities. Physical precharge, sense, residual dynamic state, glitches, control and leakage depend on the circuit. State these assumptions separately for every compared layout.
