# Native and IDX MiniMax MSA (`mode=0`) on the OpenBPU4 cluster

Run the same prepared MiniMax MSA inputs (`mode=0`) on the [production cluster](../../../../rtl/openbpu4/baseline/) with native instructions, serial IDX or overlapped IDX. Each job scores `R = 1..32` query rows against `b = 0..128` historical blocks of 128 MXFP4 keys. The selector takes up to 15 historical winners by block maximum, breaks ties by smaller block ID, publishes those IDs in ascending order and appends forced block `b`. Index-only runs end after ID export. The full consumer uses eight BF16 attention heads and `D = 128`. With the default `K_sel = 4`, it reads the three lowest published historical IDs and the forced block. With `K_sel = 16` it reads all 15 winners and the forced block. Full runs require at least `K_sel - 1` historical blocks.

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
python3 "$src/build.py" fixture "$build"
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

- Active harts process jobs `j = mhartid, mhartid + CORES, ... < JOBS` in one persistent CTA and fence GMEM once at exit. Each inactive hart completes one empty CTA. In full `R = 1` decode, every participating stream queries the final token `H - 1 = 128 * b + 127`, so all 128 tokens in its forced block are visible. Prefill advances by `R` rows within each KV stream.
- The [native producer](producer.S) uses warp 0 for double-buffered Key DXA and TMEM staging, `M8N32K64` MMAs, and exact Top-15 selection. For nonempty histories, warp 1 reads the `D` windows via `LD16`, reduces the 128 keys of each block and stores per-row ranks in SMEM `[0x7000, 0xb000)`. Warp 1 fences these stores and signals barrier 8 before selection. The same two warps handle the next job. Histories of at most 15 blocks publish every historical ID.
- The [IDX dispatcher](main.S) alternates barrier slots 14 and 15 and destinations `0x0800_e000` and `0x0800_e800`. Overlapped IDX submits the next job before starting the current attention consumer. Serial IDX submits it after the current job finishes.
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

[fixture.cpp](fixture.cpp) generates deterministic inputs and checks the descriptor query positions and forced-block prefixes. It compares an independent integer dot-product reference with every live row/block maximum captured before selection. Native traces record the accepted SMEM store address and rank per lane. IDX traces record the selector input. Both paths check every published ID, the all-ones half-row of an odd final 128 B packet and the trailing `0xa5` sentinel. Full runs also check each DXA KV gather (address, destination row and length) and each BF16 attention output word against the [attention reference](attention_ref.h), and report error against dense double-precision attention.

Each compiler invocation records its source and executable hashes. Replays verify their simulator and fixture against these records. The matrix checks matched inputs and consumer images and includes index-only launch comparisons and Idle-IDX controls. Historical runs without compile-time records can be inspected with `timing.py` and are marked as having unverified build provenance.
