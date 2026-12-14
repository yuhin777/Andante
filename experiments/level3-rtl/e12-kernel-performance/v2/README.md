# Paired V2 kernel replay

This driver compares OpenBPU4 V2 Native with Andante-OpenBPU4 V2 using the
[same Main kernel](../../../../doc/openbpu4/v2/csa.md). It follows the
[finite E12 timing rules](../../../../doc/andante-openbpu4/experiments.md).
The two Verilator images both use two cores, eight lanes, eight warps,
`DOT_P=2`, 128 KiB shared L2 and the production XRT wrapper. Both enable
K32, Direct Fetch and eight-lane vector operations. Both disable the optional
legacy Indexer. Only Andante enables one Folded engine per core.

## Reproduction

Run the [targeted checks](../../../../test/openbpu4_v2/README.md) first.
Use Linux, a little-endian C++17 host, Verilator with assertions, Make,
Python 3, GNU coreutils and a bare-metal RISC-V toolchain on PATH. The
[preparation script](../../../../integration/openbpu4/baseline/prepare-fpu.sh)
checks the Vortex revision. Set `VORTEX_SOURCE` to that checkout. Use
`CROSS_COMPILE` to override the default `riscv64-unknown-elf-` prefix.
Each invocation requires a new output directory. Build threads split across
the two images. Include memory for both simulations and the reference.

```sh
v2=experiments/level3-rtl/e12-kernel-performance/v2
JOBS=8 bash "$v2/run.sh" replay csa24
python3 -B "$v2/report.py" replay/evidence > replay/counters.json
python3 -B "$v2/phases.py" replay/evidence > replay/phases.json
python3 -B "$v2/traffic.py" replay/evidence > replay/traffic.json
python3 -B "$v2/balance.py" replay/evidence > replay/balance.json
# CSA profiles only
python3 -B "$v2/cadence.py" replay/evidence > replay/cadence.json
```

| Profile | Original history per request | Selection | Main heads and purpose |
| --- | ---: | ---: | --- |
| `csa24` | 24 Ki | Top-512 | First 16, two M8 batches sharing a gather |
| `csa24x32` | 24 Ki | Top-512 | First 32, verify reuse across two cohorts |
| `dots3` | 14 Ki | Top-2,048 | First 8, [BF16 and tiled selection](dots3/README.md) |
| `csa88` | 88 Ki | Top-512 | All 64, finite end-to-end comparison after qualification |

Each profile uses two independent requests, four causal suffix rows per
request and 64 D128 Indexer heads. Diagnostic profiles execute complete
selected heads. Only full CSA supports completed original rows per finite
interval. Prepare and time each requested profile independently.

## Ownership and arithmetic

The host freezes both arenas before simulation. No output, rank or Top-k
oracle enters the timed image. Each launch preloads 32 KiB. The assembler
compares the linked `.attention` bytes on every consumer image. Native A
and B each use two score helpers, the exact selector and local IDs. Andante
scans A, consumes A while scanning B, then consumes B. The first reload
follows the A writer join. The second waits for both jobs in the mixed
launch. Native uses the resident selector at 24 Ki and the tiled selector
for full CSA and dots3. Native score passes, compaction and Folded ID
reloads all run inside the timed workload.

For CSA, warp 0 controls DMA, softmax, vector correction and output. Warp 1
issues matrix commands. The producer helper or Folded submission uses
warp 2 when required. Two M8 batches reuse each of ten 64-token gathers
per cohort. QK retains ordered BF16 feedback and token-specific scales.
Ordinary PV uses two ordered E4M3 K32 steps and a separate FP32 correction
for each group. Rotary PV rounds masses to BF16 and preserves four K16
steps. The vector unit holds each sigma until the matching owner consumes
it. See [main.S](main.S), [attention.S](attention.S) and [scalar.inc](scalar.inc).

The fixture regenerates both requests independently from the fixed seeds.
[layout.h](layout.h) defines a 16 MiB arena per 24 Ki request and a 32 MiB
arena per 88 Ki request. Full CSA uses 512 physical compressed page slots
and 128 KiB score rows. [consumer_ref.h](consumer_ref.h) walks physical maps
to check payloads, residuals, footers and each accepted TMA copy. The exact
ordered oracle checks all feedback blocks, mass stores, every BF16 output,
FP32 LSE, poison and guards. The dense comparison is a separate numerical
check. For a CPU-only witness build `fixture.cpp` with `-std=c++17 -O3
-ffp-contract=off -DHISTORY=24576 -DHEAD_BATCHES=2 -DTIES=1 -DSINK_ONLY=1`
and run `fixture selftest . 24576`.

## Timing and evidence

The clock starts at configuration after four reset edges. A launch ends
after drain, all write responses, completion and status checks. The AXI
service phase continues across launches. Every transfer is one 64 B beat.
AR, AW and W stall at t mod 5 = 0, t mod 7 = 1 and t mod 3 = 2 respectively.
R becomes eligible after 3 + (7 × RID mod 11) ticks. B becomes eligible
5 + (11 × BID mod 23) ticks after AW and W pair. Both drivers use the same
ordered response queues, first eligible response, RTL outstanding limits
and cold start. Timed clocks exclude host preparation and trace processing.

- `report.py` checks launch joins, service counts, logical padding, conservation
  of accepted dots and D acknowledgements, exact consumer identity, per-core
  state partitions and activity coverage. Ratios use Native ticks divided
  by Andante ticks. The middle interval enters elapsed time once.
- `phases.py` reconstructs per-warp boundaries from linked symbols and the
  actual issued instruction stream. Stage windows may overlap. PV utilization
  includes preparation and the final correction. The report identifies
  upper bounds supplied by software markers.
- `balance.py` partitions Native and Andante time and counts Main beats
  issued alongside live Folded work on the same core. It also estimates
  isolated scan B and consumer A costs using the observed scan A and
  consumer B residuals. The serial and ideal intervals are model outputs.
  The signed residual includes both model error and interference.
- `cadence.py` compares steady ordinary-group release intervals with the
  active-issue floor, the modeled owner recurrence and the separate isolated
  service allowance. Release and issuer PCs bound software progress. Hardware
  completion can occur at a different edge.
- `traffic.py` decodes accepted addresses and reports distinct logical pages,
  physical slots, gather visits, TMA bytes, lane accesses and reloads.
  Requested bytes and external transfers have separate meanings.
- `activity.svh` records bank operations and event counts. `taps.py` and
  `toggles.h` retain per-bit dwell and transition counts on selected buses.
  All non-clock cluster inputs are observed separately from shell AXI.
  Sample immediately before each rising edge of [0, TOTAL), including
  invalid data, holds, idle time, preloads, retries and status. Sample zero
  establishes the first level. A two-state simulation cannot resolve unknowns
  or physical glitches. Coverage is limited to listed probes. These data
  alone cannot establish energy, power or an achieved clock.

Archive the entire `evidence` directory, the applicable derived reports and the
run record. It contains build logs, input and source hashes, program images,
stream checksums, checker logs and service counters. For CSA the checker
consumes every raw word before [retention](retain.py). The archive keeps
the first and last 4 KiB and a digest per MiB of each large dot stream,
the complete output and LSE regions, scratch scores and IDs, visits, masses
and masks. To inspect all raw streams, preserve `raw-native` and `raw-mixed`
in the run's build directory. A clean replay regenerates the frozen inputs
and full oracles. Store local measurements in the E12 results archive.
