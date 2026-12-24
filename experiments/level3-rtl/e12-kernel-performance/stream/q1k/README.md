# One causal request with 1024 query rows

This extension of the [single-command stream](../one/README.md) runs the folded
engine and Main on two harts. A context of length `L` **includes** the query
suffix. For zero-based row `r`, visibility is `s = L - Q + r + 1`. All rows
share one index key plane, one history, and the same physical maps. The program
uses four-row tiles only to schedule that request. `REQUEST_COUNT` in its private
header counts tiles. The external batch size is one.

| Profile | Index heads | Main heads | Live candidates | Main support |
| --- | ---: | ---: | --- | --- |
| csa | 64 | 64 | floor(s / 4) | 128 trailing tokens and 512 compact entries |
| glm | 32 | 64 | floor(s / 4) | 512 groups of four and s modulo 4 residual tokens |
| mistral | 32 | 64 | s | 2048 selected tokens |
| axk2 | 64 | 64 | s | 2048 selected tokens |
| ernie | 64 | 64 | s − 128 | 2048 selected tokens and 128 trailing tokens |
| kimi | 32 | 96 | s | 2048 selected tokens |
| dots3 | 64 | 128 | s | 2048 selected tokens |

The CPU fixture adapts the repository's synthetic E8/E12 operand generators and
arithmetic. It retains ordered reductions, FP32 score ordering with signed zero
canonicalized, and larger-ID tie breaks. Winners are published in increasing
ID order. Each tile has private queries, descriptors, ID lists, results and
join flags in a 2 MiB slice. The maps, KV and sink are shared. CSA uses a
32-page local pool for the union of all trailing windows.

At 1 Mi (1,048,576 tokens), the maximum index plane consists of 65,536 groups
of 16 keys. Each group takes 17 lines of 64 bytes. The 68 MiB span ends
exactly at offset `0x24400000`. The full 4 MiB token map at `0x24500000`
ends at the sink reservation. The largest image is `0x6d000000` bytes.
Cases through 512 Ki retain their earlier offsets. Use a widened 20-bit
image for 1 Mi. The low word of a fault reports the tile and row at `0x68`.
At `0x6c`, bits 25 through 6 report the key ID and bits 5 through 0 the head.

## Stage and test

Run from the repository root with Python 3.10+, patch, Bash and a C++17
compiler. The program build uses GNU RV64 bare-metal tools. Override
`CROSS_COMPILE` and `CXX` as needed. Choose a fresh case directory with space
for the input, expected image and each readback.

```bash
q=experiments/level3-rtl/e12-kernel-performance/stream/q1k
d="$OUT/dots3-1mi"
python3 -B "$q/stage.py" dots3 1048576 "$d"
bash "$q/build.sh" "$d"
(cd "$d" && ./selftest)
bash "$q/host.sh" "$d" mock
```

Use `build.sh CASE cpu` or `build.sh CASE program` to run one part. The
self-test checks every descriptor, ties across the 19-bit boundary, scalar
dot equivalence and projection order where applicable. The register mock
tests both launch plans, the 64-bit watchdog and traffic checks without XRT.
The program build runs a linked shell interpreter on both harts and all
descriptor lanes, plus the E12 issuer checks. These assume successful
admission and waits. They do not model cycle timing.

For the streaming-engine [context test](../../../../../openbpu4/test/streaming/context.cpp),
capture the final two rows of the real Q1024 setup without computing the
other 1022 outputs. `./oracle pair [WORKERS]` defaults to one worker.

```bash
(cd "$d" && ./oracle pair)
```

`case.tile` contains the first 64 bytes of the last descriptor with original
DDR addresses, two queries, all index K lines, then the two unpadded arrays
of unsigned rank codes in input ID order and both sorted ID lists. The ranks
and IDs are little-endian 32-bit words. This export checks one pair only.

## Full DDR oracle and execution

The worker count controls CPU preparation. Large cases can take considerable
time. For a small integration check, stage a separate case with length 8192
and `--tiles 3`, then pass the same tile count, profile and length to preflight.
That check uses the last 12 rows of an 8192-token history.

```bash
(cd "$d" && ./oracle 12)
python3 -B "$q/preflight.py" "$d" --profile dots3 --history 1048576
bash "$q/host.sh" "$d" check
"$d/check" serial "$d" --check
"$d/check" mixed "$d" --check
```

The independent preflight checks the complete descriptors, maps, causal
bounds, distinct queries, ID ordering, cutoff records and linked programs.
It checks that only active ID, output and CSA LSE spans can change. The host
compares the entire returned DDR image, including inactive heads and guard
regions. It also verifies the expected number of index reads across all
cache hits, misses and joins.

The optional Verilator host links the folded `obj1` produced by
[build-rtl.sh](../build-rtl.sh). Prefer the small case for cycle simulation.
The host checks same-cycle Main and live score issue on each hart, group
timing, CTA counts, all expected index reads and the full image.

```bash
bash "$q/host.sh" "$d" sim "$BUILD/obj1"
"$d/sim" "$d" "$d/sim-serial" serial full
"$d/sim" "$d" "$d/sim-mixed" mixed full
```

For a physical run, use the [U250 workflow](../../../../../openbpu4/fpga/README.md)
with XRT configured and the board reserved. Reuse the same input and programs
for every compatible image. The driver checks device identity and idle status
and waits for drain even on failure.

```bash
bash "$q/host.sh" "$d" board
for mode in serial mixed; do
    "$d/board" "$mode" "$d" "$d/run-$mode" "$BDF" "$XCLBIN"
    (cd "$d" && ./oracle check "run-$mode/output.bin")
done
```

## Interpreting the two schedules

Hart `h` owns descriptor ordinal `2*j+h` for tile `j`. Serial scans and consumes
each tile, then joins both harts before the next tile. Mixed primes one scan,
runs Main for tile `j` alongside the next scan on the same hart and drains
the last Main. Each CTA closes only after its outstanding writes retire.
The two modes execute 767 and 257 CTAs per hart for Q1024. Their difference
includes synchronization and the number of CTAs as well as overlap.

A hardware overlap witness requires three separate index-miss advances
bracketing two intervals of Main D writes on both harts with an unchanged
release count. At most one descriptor per hart can be live in that interval.
One descriptor therefore spans a Main write on its own hart. This sample
establishes concurrent progress. AXI-Lite polling can miss a short window
and cannot measure the fraction of clocks with simultaneous issue.
