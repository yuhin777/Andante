# K-prefix sector scan validation

This independent RTX 5080 check isolates the address order of the
[continuous K DMA](../../../../doc/sm120/datapath.md#continuous-issue-model).
No parameters are fitted on these observations. Score all combinations of
524288 or 1048576 keys, P equal to 16 or 32, and delay in quarters of
a scan equal to 0, 1, 2, 3 or 5. All 84 CTAs read the same K region.
The first 42 start together. The second 42 receive the specified delay.
The two key counts occupy 34 and 68 MiB around the board's 64 MiB L2.

## Prior and proxy

Use a zero-based byte address and an ideal clock for the prior. For
`h = 0 .. keys/8−1`, let `b = h mod 2` and `g = floor(h/2)`. The half
group starts at `lag + 8*P*h` where lag is zero on the first cohort
and `keys*P*lag_quarters/4` on the second. Issue sectors `34*g+16*b+j`
for `j=0..15` at offsets 0 through 15. Issue sector `34*g+32+b` at
offset 16. Multiply sector numbers by 32 for byte addresses. This gives
the two value blocks and their scale sectors in order. Use the frozen
predictor on all twenty rows before looking at counters. Keep every
registered row and all repeated observations. Exclude a run only on a
failed executable, workload check or incomplete data and preserve such
runs separately.

[scan.cu](scan.cu) uses one cooperative grid, 84 CTAs and eight warps
per CTA. A 64 KiB dynamic shared reservation and an occupancy check keep
one CTA per SM. The host checks all active SM identifiers and validates
each warp digest against an independent traversal in physical address
order. Each payload word contributes to a 32-bit sum. This check cannot
detect every collision or a change in order. A separate 384 MiB sweep
precedes each measurement, approximating an empty K residency.

The device first agrees on a common global timer target. Each CTA then
publishes a local clock origin with a 4096-cycle guard. Warp `h mod 8`
spins on the local SM clock until its half's target. A whole warp reads
16 sectors through 32 adjacent 16-byte `ld.global.cg` lane requests.
Two lanes then load the scale sector. The recorded gates are timestamps
before those instructions. They are not memory-system acceptance events.
A late warp proceeds without skipping work. Other warps can overtake it.
This preserves the programmed per-warp order and approximates the
continuous half cadence. One GPU load can request several sectors at
once. The probe cannot replicate single-sector issue per cycle, the
dedicated ingress queues, 136 credits, SRAM writes, stop cycles, key
retirement or the actual main kernel. It measures traffic for a read-only
proxy. Timing only quantifies the approximation.

## Evidence and units

In a fresh directory place `scan.cu`, `design.py` and `run.sh`. Run
`bash run.sh` with an available RTX 5080 as device 0, GPU performance
counter permission, CUDA 13.2, Python 3 and Nsight Compute 2026.2.1 at
the path in the script. The two processes shuffle the twenty conditions
independently each round. Record five rounds without profiling and two
with one full-kernel NCU application range per point per round. Keep
cache and clock control disabled. The profiler range includes grid
startup, metadata, the delayed interval, checksums and trace stores.
DRAM writes may contain earlier dirty victims. Traffic totals are
unadjusted device observations. No concurrent gather runs here.

Run `python3 -B reduce.py output summary` with the raw directory and a
fresh summary path. The output `summary/scan.csv` is indexed by
`case,keys,p,lag_quarters,lag_cycles`. Use the arithmetic mean of both
NCU ranges for each byte count. L2 reads and writes (`lr,lw`) are sector
counts times 32. DRAM reads and writes (`dr,dw`) are native byte counts.
Compare positive reads by signed percent error and absolute percent
error using measured bytes as denominator. The relative spread of
each read pair is the absolute difference divided by its mean.
Report the DRAM read fraction `dr/lr` separately. No timing parameter
from these observations enters the prediction.

`summary/samples.csv` preserves all per-range observations. Raw files
`time.csv.gz` and `order.csv.gz` contain the per-CTA, per-warp release
gates, completion and checksum. Range ID directly indexes the NCU rows
in `counters.csv.gz` for `order`. The `a_` and `b_` prefixes denote the
first and second 42 CTAs. First and last mean the earliest and latest
sampled half gates in the cohort. End includes load completion and warp
reduction. Cycle values are relative to each CTA's guarded SM clock,
while ns values share the global target. Use the latter for cross-CTA
overlap. Gate slip is the excess of the clock poll over the target for
one half. A missed gate means slip at least `8*P` cycles. The summary
uses per-field medians, retaining independent profiler values with the
`ncu_` prefix. `ncu_shift_pct` compares profiled and unprofiled medians
of the full observed interval. It has no timing-validity threshold.
