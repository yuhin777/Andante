# Native and IDX MiniMax MSA (`mode=0`) on the OpenBPU4 cluster

Run identical MiniMax MSA inputs (`mode=0`) on the [production RTL](../../../../rtl/openbpu4/baseline/) with and without the Indexer. Each job evaluates `R` query rows (`R in 1..32`, `1` warpgroup of `H_attn = 8` BF16 heads per job in full attention) across `b` historical 128-Key MXFP4 blocks (`J = 128 * b`), selects the ascending Top-15 block IDs (smaller block ID winning ties after canonicalizing `-0.0` to `+0.0`) plus the forced causal block `b`, and consumes `K_sel = 4` BF16 KV blocks (`D = 128`) in the common attention consumer ([supported_instructions.md](../../../../doc/andante-openbpu4/supported_instructions.md)). Index-only controls stop after exporting the ordered `16 * R` IDs.

## Reproduce the RTL measurements

Use Python 3.10 or later, Verilator, GNU Make, a C++17 compiler, and the RV64 bare-metal GCC and binutils tools. Point `VORTEX_SOURCE` at a Git repository containing the pinned v3.0 commit used by [prepare-fpu.sh](../../../../integration/openbpu4/baseline/prepare-fpu.sh). No host call implements a device operation.

Run from the repository root with a fresh temporary directory:

```sh
set -eu
src=experiments/level3-rtl/e12-kernel-performance/msa
tmp=$(mktemp -d)
build=$tmp/build
runs=$tmp/runs
mkdir -p "$build"
g++ -std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror \
    "$src/fixture.cpp" -o "$build/fixture"
for n in 1 2 4; do
    for i in 0 1; do
        "$src/sim.sh" "$build/c${n}i${i}" "$n" "$i"
    done
done
python3 "$src/matrix.py" "$build" "$runs" --suite trimmed --jobs 4
python3 "$src/timing.py" "$runs" --json > "$tmp/timing.json"
```

- `matrix.py --suite trimmed --plan` lists all 31 two-core and one-core commands: four 1-core edge and smallest-ID tie controls (`b=17 Q=3`, `b=20 --ties`), six 2-core row-count index-only runs (`b=64, Q=4, R in {1, 8, 16}`), four 2-core history-sweep index-only runs (`b in {32, 128}, R=8, Q=4`, completing `b in {32, 64, 128}`), the `p2r8b64j4_native_idle_idx_io` Idle-IDX zero-delta control, four 2-core `R=1` decode full-attention runs (`b=128`, `Q=1` shared-KV and `Q=2` distinct-KV, `native` and `idx`), six 2-core 32× co-scaled full-attention runs (`b=128, R=8, Q=4`, shared-KV and distinct-KV, `native`, `serial`, and `idx`), and six 1-core `b=128, R=8, Q in {2, 3}` holdout runs.
- `matrix.py --suite trimmed-4c` adds the 8 four-core runs: shared-KV and distinct-KV 32× co-scaled `b=128, R=8, Q=8` (`native`, `serial`, `idx`) and the `p4r8b64j8_native_io` / `p4r8b64j8_native_idle_idx_io` Idle-IDX control.
- `--suite edge`, `--suite index`, `--suite full`, and `--suite all` select individual groups or all 39 cases. Transfer verified run artifacts and reports to local `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/` outside Git.

## Workload and variants

- **Job distribution**: Active harts iterate over `j = mhartid, mhartid + CORES, ... < JOBS`. When `JOBS < CORES` (e.g., `Q = 1`), inactive harts execute an empty CTA without issuing memory traffic.
- **Native producer** ([producer.S](producer.S)): Launches one CTA per job on active harts (`warp 0` producer + `warp 1` reducer for `b > 0`). `warp 0` overlaps Q-scale staging with initial DXAs and 64-line Key DXAs with `(R + 7) / 8` × 8 `M8N32K64` MMAs across double-buffered Key/TMEM panels (`bar 0..7`); `warp 1` reads `D` windows via `LD16`, releases `bar 6+p` immediately after the final `LD16`, reduces 8-way `fmax.s` accumulators, converts canonicalized `-0.0 -> +0.0` maxima to monotonic unsigned ranks in SMEM `[0x7000, 0xb000)`, fences SMEM, arrives on `bar 8`, and exits via `END_WARP`. `warp 0` then runs 15-pass branchless exact Top-15 selection with smallest-ID tie breaking (`> 0` rank vs. cleared `0`), Batcher-sorts the 15 IDs, and exports ascending winners plus forced block `b` to `0x0800_e000`.
- **Hardware IDX** ([main.S](main.S)): Runs one persistent CTA per active hart alternating barrier slots `14/15` (`dest=0/1` at `0x0800_e000`/`0x0800_e800`). With default lookahead (`--serial` unset), job `i+1` is submitted before job `i` calls the common consumer.
- **Common BF16 attention consumer** ([attention.S](attention.S)): Uses compile flags `-DROWS` and `-DK_SEL` only (`consumer_sha256` is byte-identical across native, serial IDX, overlapped IDX, shared-KV, and distinct-KV). Streams 4 K panels and 4 V panels per selected block (`8,192 B` DXAs, `M8N32K16` MMAs), scales QK by `1/sqrt(128)`, applies causal masking (`t <= (q0 & 127) + r_q`) on the forced block, accumulates in FP32 with BF16-rounded `PV/s` intermediate projection (`BF16(PV/s)`), and stores `BF16(Y/Z)` to `0x110000`.
- **Shared vs. distinct KV** (`--distinct-kv`): All cores share pool `0` by default (`--distinct-kv` assigns core `h` to independent pool `h` across both FP4 index keys and BF16 K/V panels).

## Data, DDR map, and oracle

[msa.h](msa.h) defines the 48 MiB (`0x03000000` B) non-overlapping 64 B-aligned DDR map (`DdrBase = 0x1_0000_0000`):

| Offset from logical DDR | Contents |
| --- | --- |
| `0x000000..0x0007ff` | `16 × 128 B` hardware `mode=0` job descriptors |
| `0x010000..0x0187ff` | Per-job `qval` (`2 KiB` stride) and `qscale` (`128 B` stride, padded with `0x7f`) |
| `0x020000..0x0fffff` | Per-job pre-packed BF16 Q planes (`2,048 B` per `(job, row)`) |
| `0x100000..0x10ffff` | Exported validation IDs (`16 × 2 KiB` stride, `0xa5` sentinel initialized) |
| `0x110000..0x15ffff` | Output BF16 attention tensors (`2,048 B` per `(job, row)`, `0xa5` sentinel initialized) |
| `0x200000..0x29fffff` | Up to 4 independent `10 MiB` (`0x00a00000`) KV pools (`kval`, `kscale`, packed `K_bf16`, `V_bf16`) |

[fixture.cpp](fixture.cpp) and [attention_ref.h](attention_ref.h) generate deterministic `xorshift32` inputs (repeating block-0 keys under `--ties` to force equal-score block ties across all blocks), verify IDX pre-selector canonical block maxima (`scores*.bin`), every exported ID word and `0xa5` sentinel byte, every DXA attention KV gather `(addr, row, len)` (`copies*.bin`), and every BF16 attention output word bit-for-bit against the hardware dot16/online-combine reference while reporting error against dense double-precision attention.
