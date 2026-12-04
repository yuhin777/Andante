# E3. RTX 5090 microarchitecture calibration

The calibration driver supplies E4 with two kinds of inputs. Single-warp dependency chains constrain instruction timing, and independent operations on sixteen warps of one resident CTA constrain the service rate that an SM can sustain. The memory fixtures measure the access patterns and transfer sizes described below. E1 full-operator and E2 contention cases remain available for validation.

## Timing and correctness

- **Instruction probes.** A 32-thread CTA carries one result into the next instruction for latency. A 512-thread CTA carries four separate accumulator chains per warp for throughput. Each loop executes eight operations on each chain. The kernels use all-one packed operands, unit MXFP4 scales, F32 Tensor Core accumulators, FFMA with multiplier 1, and unsigned IMAD with multiplier 3. CPU references check a lane-dependent sum in every active lane on both loop lengths. K64 E2M1 covers the native FP4 scoring instruction. K32 E4M3 and K16 BF16 cover the low-precision and BF16 warp MMA paths. Independent rates apply to this resident CTA and include scheduling and loop instructions.
- **Shared memory.** Sixteen warps read eight independent addresses per loop and sum every returned word. Each warp issues distinct 4-byte lane loads at strides of 1, 2, 8, or 32 words. With a 32-bank, 4-byte-word mapping these give 1, 2, 8 or 32 addresses per active bank. Each warp uses its own instruction and the warps read the same shared tile. The wide case issues eight adjacent 16-byte-per-lane vector loads. Rates count the requested payload across lanes. All lane sums are checked.
- **Caches.** One active lane follows a seeded permutation with one 4-byte next index per 32-byte sector. It traverses the complete ring before the timer in each launch. The 16 KiB ring uses cache-all loads and the 4 MiB ring uses L1-bypassing loads. The expected endpoint depends on the traversal length. Reported load-to-use time includes the dependent address calculation and loop control. Cache-level labels describe footprint and load policy. The experiment did not collect hit-rate counters.
- **Asynchronous copy.** One lane serially issues a 448-byte global-to-shared bulk copy with one expected-transaction arrival and one parity wait per group. Two 448-byte global records alternate. After each wait the lane checks the transfer indirectly by accumulating the first destination word. The shorter control executes only the arrival and parity wait. These two rates characterize a warm, single-outstanding-group loop. The difference includes the bulk-copy path, expected-transaction handling and destination read. Full attention can have many producer lanes and outstanding groups.
- **DRAM.** A 32-CTA-per-SM grid of 256 threads (5,440 CTAs on the 170-SM RTX 5090) copies a 4x L2 buffer (384 MiB on a 96 MiB L2) of deterministic pseudorandom input into a disjoint 4x L2 destination using coalesced 16-byte lane loads and stores. The two buffers together span eight times the device's L2 capacity (768 MiB on RTX 5090). One CUDA event pair surrounds each kernel. Bandwidth counts source and destination bytes and uses decimal GB/s. The complete destination buffer is compared with the input after the final launch. This is sustained application payload through the device memory hierarchy.

Every cycle probe uses the SM's 32-bit cycle counter and one CTA. The host computes the span from the earliest active start to the latest end on that SM, accounting for counter wrap. A volatile store consumes the last result before the ending clock. Per repetition, the analysis subtracts the shorter span from the longer span and divides by the difference in work, or takes the reciprocal for throughput. Compute and shared probes use 32 and 160 outer iterations. Pointer chasing uses 257 and 1,031, and bulk-copy groups use 32 and 160. The order alternates across repetitions. Each probe discards three warm-up repetitions, then retains 13. The GPU also runs a two-second FP4 warm-up before the first case. The CSV reports the median and extrema of the 13 derived samples. DRAM uses 13 event intervals directly.

## Reproduction and raw data

On an RTX 5090 with CUDA 13.2, put `nvcc`, `cuobjdump` and `nvdisasm` on PATH (or set `CUDA_HOME`). From this directory, run:

```sh
bash run.sh results
python summarize.py results
python audit_sass.py results
```

## Long-context coverage

For a validated E1 point, run `python gather_replay.py POINT.json --output gather.json` in the E1 CUDA environment. The probe replays the selected compressed physical slots in query order and verifies their digest against E1. Each warp reads the first 128 payload bytes of each slot. The four variants present 1, 2, 4 or 8 independent slot addresses per loop iteration with the same total work. Check each slot checksum against a separately indexed tensor reference. Report useful bytes over elapsed time, including address loads, reductions and checksum writes. Repeated launches warm the same working set. The issue width describes the program, while hardware determines the number of transactions in flight.

For selection, inspect the executed length class before mapping counters to simulator parameters. The pinned long-context finalizer uses warp ballot, population count and shuffle-based prefix sums. The FFMA and IMAD probes calibrate scalar arithmetic. Attribution to selection also requires evidence from the active selection kernels.

Run `bash run_selection.sh POINT.json OUT INDEXER.so` with a validated long-context E1 point, a local output directory and the pinned indexer binary. The script audits the indexer opcodes via `cuobjdump`, times the five-step dependent warp prefix in [selection_prefix.cu](selection_prefix.cu) with `%clock`, replays the selected KV addresses, and optionally captures a warmed indexer dispatch with Nsight Compute. In containerized environments where `ERR_NVGPUCTRPERM` restricts hardware performance counters, run `SKIP_NCU=1 bash run_selection.sh POINT.json OUT INDEXER.so`; all `%clock` and CUDA-event calibration probes (`run.sh`), `cuobjdump` SASS opcode/register audits (`audit_sass.py` and `indexer-opcodes.csv.gz`), warp-prefix cycle measurements, and KV gather replays complete natively before recording `OUT/ncu-status.txt`.

## Completed runs

- [20-probe SM120 calibration, SASS audit & long-context probes (`andante-e3-5090-20261204T080432Z`)](results/andante-e3-5090-20261204T080432Z.md)
