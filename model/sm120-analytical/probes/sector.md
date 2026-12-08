# Warp sector and dependency contrasts

[sector.cu](sector.cu) measures synthetic global reads on an RTX 5090.
It has no operator code, target timings or fitted parameters. A warp issues
eight scalar 16-bit, scalar 32-bit or vector 128-bit loads per burst. The
default PTX `.cg` requests caching at L2 and bypasses ordinary L1 caching.
Compiling with `-DSECTOR_CA` selects `.ca` at all three widths to permit
caching in L1 as well.
The experiment separates three questions.

- Does changing the number of sector references per instruction change
  elapsed cycles when the entire burst reads exactly the same bytes?
- When two instructions cover complementary halves of a sector, does it
  matter whether the second instruction belongs to another warp?
- How much of the effect remains when each load address depends on the
  previous result, or when seven other warps can make progress?

## Collection

Use the standalone CUDA environment in the [probe guide](README.md).
From `model/sm120-analytical`, select the dedicated GPU as CUDA device zero
and set `RUN` to a new absolute scratch directory. Export `ANDANTE_REVISION`
when collecting from a source copy without Git metadata.

```bash
set -euo pipefail
revision=${ANDANTE_REVISION:-$(git rev-parse HEAD)}
mkdir "${RUN:?set a new directory}"
for mode in cg ca; do
    (
        mkdir "$RUN/sector-$mode"
        cp probes/sector.cu "$RUN/sector-$mode/"
        cd "$RUN/sector-$mode"
        flags=()
        if [[ $mode == ca ]]; then flags=(-DSECTOR_CA); fi
        {
            printf 'revision=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$revision" "${CUDA_VISIBLE_DEVICES-unset}"
            printf 'cache=.%s\nflags=%s\n' "$mode" "${flags[*]}"
            date -u
            nvidia-smi -q
            nvcc --version
            cuobjdump --version
        } > environment.txt
        nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v "${flags[@]}" sector.cu -o sector 2>build.log
        cuobjdump -sass sector | gzip -n > sector.sass.gz
        ./sector > probe.csv 2>check.log
        grep "^PASS .*cache=[.]$mode$" check.log
        test "$(wc -l < probe.csv)" -eq 1729
        sha256sum sector.cu sector.sass.gz environment.txt build.log probe.csv check.log > SHA256SUMS
        sha256sum -c SHA256SUMS
    )
done
```

Repeat with `-DSECTOR_MIDDLE` added to both builds, the directory prefix
`mid-` in place of `sector-`, and 919 expected lines including the header.
This arm touches 2,048 rows or 256 KiB of useful data per CTA, revisited four
times. The full grid touches 42.5 MiB of useful data. The two cache modes
request different policies. No hit rate is inferred from either modifier.
On the CPU host use `python3 sector_check.py DATA HARDWARE REPORT` with
the four directories `sector-cg`, `sector-ca`, `mid-cg` and `mid-ca` under
`DATA`. Keep each source copy with its disassembly and validation records.

For the independent middle-footprint series, compare an issued-sector
hypothesis with a unique-sector hypothesis. For each count S per CTA, the
predicted interval in cycles is the maximum of the warm L2 delay, that
delay times S divided by local credits, and 32 S times the grid size
divided by device scattered bandwidth. Retain the other widths, chains,
footprints and one-CTA contrasts as diagnostics. The benchmark bypasses
the operator. None of its interval values enters the hardware database.

Preserve each source snapshot, exact commands, environment, build log,
compressed disassembly, samples and validation under the local E4 run's
`sector-cg/` and `sector-ca/` directories. Both executables have the
same CLI and CSV schema. Keep the directory name, environment record and
stderr cache label attached when aggregating results.

## Comparing cache policies

Inspect matching kernel specializations in both disassemblies. From
`$RUN`, use the following filter to locate the global loads and retain
the unfiltered SASS for tracing register dependencies.

```bash
for mode in cg ca; do
    gzip -dc "$mode/sector.sass.gz" | grep -E 'Function :|LDG[.]' > "$mode/loads.txt"
done
diff -u cg/loads.txt ca/loads.txt || test "$?" -eq 1
```

The diff is expected to report differences. Check the load modifiers and
instruction encodings for the selected toolchain. The SASS mnemonic may
omit the literal PTX suffix. Verify that the loop retains eight loads of
the intended width, trace the address inputs back to the preceding load
or burst, and check the build logs for spills. If both binaries emit the
same load instructions and encodings, record that the requested policy
contrast was unconfirmed.

Match configurations on all CSV columns through `unique_sectors`. Compare
the median over repetitions of `median_cycles` under each policy. Compare
the half/full ratio within each policy at the same geometry and use
`stream` as a contrast for `warm`. A policy-dependent change may reflect
L1 reuse, scheduling or contention. Measuring the actual L1 hit rate
requires counters.

## Geometry

Each row contains 128 useful bytes. The pitch is 128, 576 or 768 bytes.
The last pitch represents 192 32-bit words. Rows are sector aligned even
when the pitch changes the alignment relative to a 128-byte line. Within
each CTA burst the entire payload is disjoint across lanes and instructions.
The layouts permute ownership of these same addresses.

| Layout | Lane group per row | Sector references within the CTA burst |
| --- | --- | --- |
| `full` | 32 bytes | One instruction covers the whole sector. |
| `half` | 16 bytes | Successive instructions of one warp cover complementary halves. |
| `paired` | 16 bytes | Neighboring warps cover complementary halves in corresponding instructions. Only the eight-warp CTA uses this layout. |

For lane width `w` bytes and `W` warps, one CTA burst reads
`8 × 32 × w × W` bytes, or `2 × w × W` rows. The CSV reports
`unique_sectors` as `8 × w × W` and `issued_sectors` as the sum of distinct
32-byte sectors within each warp instruction. The latter equals the unique
count for `full` and twice that count otherwise. Both are geometric counts.
The number of transactions after hardware merging, cache hits and DRAM
traffic require separate observations. In particular, paired warps need
not arrive at the same time.

Each lane maintains a running unsigned sum. The low bit of this sum selects
a possible 16-byte address displacement. All input halfwords are even, so
the displacement is always zero at run time. In `independent` the eight
loads share the previous burst's dependency. In `chain` each address uses
the sum through the immediately preceding load. Both paths access the same
addresses, include address generation and reduction, and end with a CTA
parity check that consumes all final sums. The host independently sums the
rows and columns owned by every lane, including warm-up launches, modulo
2³².

## Reading a sample

A 52 KiB dynamic shared reservation limits each SM to one CTA. The main
grid uses 170 CTAs with one or eight warps each. A separate low-concurrency
control runs just one CTA with one warp for warm 16-byte loads. Each CTA
reads 8192 useful rows in total. The `warm` path repeats 256 rows 32 times.
The `stream` path visits 8192 rows once per launch. At 170 CTAs these
cover 5.3125 MiB and 170 MiB of useful bytes respectively. Streaming skips
padding at larger pitches. Neither regime asserts a measured hit rate.

After three warm-up launches, nine launches per configuration report the
upper median and maximum CTA `clock64` intervals divided by `rounds`.
The unit is cycles per eight-load burst per CTA. A change in warp count
also changes the amount of work in a burst. Divide by `unique_sectors`
for cycles per useful sector when comparing service across warp counts.
Compare layouts at fixed grid, warps, lane width, pitch, regime and dependency.
Compare dependencies holding layout fixed. The one-CTA control distinguishes
an isolated warp from many single-warp CTAs competing for the memory system.
These intervals include loop overhead and a final synchronization. They
exclude launch time and do not by themselves identify an L2 latency or an
operator cost.
