# Andante B on the RTX 5090 publication model

Build on Linux with the [publication runtime prerequisites](../rtx5090/).

```bash
bash model/build.sh andante-sm120 /absolute/path/to/new-build
```

The build installs a memory-side scoring, exact selection, and zero-perturbation tracing endpoint alongside the publication RTX 5090 pipeline. The profile selects the board clocks and existing cache, interconnect and DRAM configuration. Ordinary CUDA kernels issue all submission, release and consumer instructions. Native tensor instructions, shared memory, register files, scheduler and LSU service use the publication timing model.

## Interfaces: ABI v1 batch mailbox and ABI v2 live MMIO ring

The [header](mailbox.h) supports both the ABI v1 80-byte batch descriptor (`ANDANTE_B_ABI_VERSION = 1u` at `ANDANTE_B_MAILBOX_BASE = 0x60000000`) and the ABI v2 96-byte live command descriptor (`ANDANTE_B_ABI_V2 = 2u` via cycle-accurate in-kernel MMIO stores in `[0x60008000, 0x60100000)`).

### In-kernel MMIO ring (`ANDANTE_B_ABI_V2`)

Any running kernel can enqueue 96-byte `andante_b_command_v2` descriptors without kernel-retirement boundaries:

1. Write the `andante_b_command_v2` fields in global memory and execute an explicit `membar.gl`, which waits until all prior warp global stores receive L2 `WRITE_ACK`s (`stores_done()`).
2. Store the 64-bit descriptor virtual address to `ANDANTE_B_RING_ADDR(slot)` (`slot` in `0..169`, `domain = slot / 4`, `pair = (slot % 4) / 2`). The `GLOBAL_ACC_W` packet traverses the SM LSU, interconnect and configured L2 ROP delay. An accepted packet commits all its doorbells to bounded per-slot queues and receives one write acknowledgment. A blocked packet retries without consuming staged data. See the [PTX protocol](../../doc/andante-sm120/supported-ptx.md).
3. Each queued command issues a 96-byte `GLOBAL_ACC_R` DMA read of `andante_b_command_v2` before decoding.

`andante_b_command_v2` adds four fields beyond ABI v1:

| Field | Interpretation |
| --- | --- |
| `mode` | `ANDANTE_B_MODE_SCORE_SELECT (0)`: score `candidates` keys with logical IDs `base_id .. base_id + candidates - 1` and write `uint32_t` IDs (`4 * valid_count` B) to `ids`. `ANDANTE_B_MODE_SCORE_SHARD (1)`: score and rank with `base_id`, writing descending `andante_b_tuple {score, id}` records to `ids` (padded to `k` with `{-INFINITY, UINT32_MAX}` on underfill) and `{valid_count, generation}` to `completion`. `ANDANTE_B_MODE_SELECT_MERGE (2)`: read `S = candidates` (`1..16`) shard runs of `k` tuples (stride `group >= k`) from `keys`, ignore `UINT32_MAX` sentinels, merge and optionally sort IDs ascending, and publish `uint32_t` IDs to `ids`. |
| `base_id` | Added to local candidate index `0 .. candidates - 1` during scoring. |
| `expected_readers` | `0` releases the Rank SRAM output slot (`8 * k` B) as soon as `completion` `GLOBAL_ACC_W` acknowledges. `> 0` holds `out_slot[pair][tag]` locked until `expected_readers` 32-bit stores of `generation` commit at `ANDANTE_B_RELEASE_ADDR(domain, pair, tag)`. Commands targeting an alternate `tag` on the same `pair` proceed concurrently (hardware double-buffering). |
| `slot_tag` | Bits `[7:0]` select physical output slot `tag` (`0` or `1`); bits `[15:8]` record `row_in_group`; bits `[31:16]` record `group_id`. |

### Legacy batch boundary (`ANDANTE_B_ABI_VERSION`)

ABI v1 (pointer to an 80-byte `andante_b_command` stored to `ANDANTE_B_MAILBOX_BASE + 8 * slot` inside `andante_b_submit` or `andante_b_enqueue`) remains unchanged: `andante_b_submit` fences stream retirement until completion acknowledgment, while `andante_b_enqueue` retires once the endpoint samples the batch doorbells.

## Clock, storage, and hardware ablation knobs

By default each four-SM domain shares one dual-format scanner (`fp4_lanes` FP4 or `fp4_lanes / 2` FP8 D128 dots/cycle, `q_port = fp4_lanes * 72` B/cycle, 144 B/cycle Key broadcast port), one 64 B/cycle cross-SM link, and two Rank slices (32 B/cycle port and 96 KiB Rank SRAM per pair). A 6-cycle dot epilogue feeds a bounded 32-tuple `score_fifo` per row ahead of the 32-item run sorter (`tile = 32` for M3, `512` for QSA/CSA/DSA). Index Q SRAM (`q_used`) releases as soon as the final dot of a row completes; Rank working SRAM (`2 * tile * 8 + 2 * k * 8`) releases when result publication begins, leaving only the `8 * k` output slot until completion acknowledgment and any expected reader releases complete.

An active CSA row with nonzero score lookahead reserves an extra 16 KiB from its rank slice until publication begins. A merge reserves one additional K-tuple input run and eight bytes per shard. Only one input run is in flight at a time.

Optional environment variables configure single-factor hardware ablations at initialization:

- `ANDANTE_HW_FP4_LANES` (default `16`)
- `ANDANTE_HW_KEY_BANKS` (default `2`; distance-prioritized multi-bank lookahead across `0 .. key_banks - 1`)
- `ANDANTE_HW_INDEX_KIB` (default `64`; `key_banks * 4.5 KiB` Key tiles + remaining Q/weight capacity)
- `ANDANTE_HW_CREDITS` (default `32`; reserves `8` control/publish credits when `>= 64`)
- `ANDANTE_HW_STRIPE_RETURN` (default `0`; `1` stripes Key DMA sectors across `d.base + (sector_idx % d.span)`)
- `ANDANTE_HW_PREFIX_SHARE` (default `0`; `1` loads 32-key ceilings up to the domain's maximum `candidates` and matches `b.bytes >= bytes`)
- `ANDANTE_HW_CMD_FIFO_DEPTH` (default `16`, per slot in addition to its active executor)
- `ANDANTE_HW_OUT_SLOTS` (default `2`, up to `4` per rank pair with standard rank storage)
- `ANDANTE_HW_SCORE_LOOKAHEAD` (default `0`, multiples of 32 through 512 additional score tuples per CSA row, allowing next-tile scoring during the current merge)
- `ANDANTE_HW_Q_FANOUT` (default `1`, set `2` to distribute each Q/weight read to two adjacent Keys with at most 64 even FP4 lanes)
- `ANDANTE_HW_RANK_KIB` (default `96` per pair, set `64` for a compact pair with two output tags)

Paired issue or compact rank storage restricts the endpoint to even-slot v2 CSA score-select commands with K at most 512. Paired issue halves the Q port and records both the fanout and the observed Q and Key bytes. See the [paired data path](../../doc/andante-sm120/b.md#paired-key-issue) for the tail and staging rules.

## Trace interpretation

Setting `ANDANTE_TRACE_DIR=/path/to/dir` passively records `hw_config.json`, `events.csv`, `stalls.json`, and 250-cycle windowed `timeline.csv` (including concurrent SM120 BF16 `mma.m16n8k16` occupancy, consumer `completion` gather hits, and consumer output writebacks registered via `ANDANTE_OUT_BEGIN`/`ANDANTE_OUT_END`/`ANDANTE_OUT_GROUP_BYTES` or `ANDANTE_B_TRACE_*` MMIO) when the simulation exports statistics. Use the last completed kernel total for the full interval. Time bins are activity summaries. Use `concurrent_dot_and_bf16_mma_cycles` for same-cycle coincidence. Domain stall reasons can overlap. Trace register stores, if issued, remain timed even with file output disabled.

## Smoke regressions

Compile and run both [mailbox-smoke.cu](mailbox-smoke.cu) (ABI v1) and [ring-smoke.cu](ring-smoke.cu) (ABI v2 ring, reader-counted slot lock, sharded merge, underfill, Key address reuse, and FIFO retry):

```bash
nvcc -std=c++17 -O2 -lineinfo --cudart shared \
    -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]' \
    model/andante-sm120/mailbox-smoke.cu -o /tmp/andante-sm120-mailbox-smoke
nvcc -std=c++17 -O2 -lineinfo --cudart shared \
    -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]' \
    model/andante-sm120/ring-smoke.cu -o /tmp/andante-sm120-ring-smoke
cd "$BUILD/simulator"
source setup_environment
cd "$BUILD/sparse-5090"
OMP_NUM_THREADS=2 /tmp/andante-sm120-mailbox-smoke
mkdir -p ring-trace
ANDANTE_TRACE_DIR="$PWD/ring-trace" ANDANTE_HW_CMD_FIFO_DEPTH=1 OMP_NUM_THREADS=2 /tmp/andante-sm120-ring-smoke
```
