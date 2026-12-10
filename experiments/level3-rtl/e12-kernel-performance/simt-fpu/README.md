# OpenBPU4 SIMT floating-point microbenchmarks

Run the same fixture against both source trees. Use a case-sensitive Linux
filesystem, Verilator, glibc, Python 3 and the [baseline FPU build
prerequisites](../../../../integration/openbpu4/baseline/README.md).
Use separate output directories outside the source trees. Point `VORTEX_SOURCE`
at a Git repository containing the revision pinned by `prepare-fpu.sh`.

```sh
bench=experiments/level3-rtl/e12-kernel-performance/simt-fpu
out=$(mktemp -d)
"$bench/run.sh" /path/to/original "$out/base"
"$bench/run.sh" /path/to/candidate "$out/new"
python3 "$bench/compare.py" --check-production "$out/base" "$out/new" > "$out/paired.csv"
FP_SHARED=1 "$bench/run.sh" /path/to/candidate "$out/fpga"
python3 "$bench/compare.py" --check-shared "$out/base" "$out/fpga" > "$out/paired-fpga.csv"
for n in 2 4 16; do
    FP_SLOTS=$n "$bench/run.sh" /path/to/candidate "$out/$n"
    python3 "$bench/compare.py" "$out/base" "$out/$n" > "$out/paired-$n.csv"
done
```

Each run builds `openbpu4_simt_core` with `ENABLE_IDX=0` and `1` and requires
identical timing and inputs across settings. Leave `FP_SLOTS` unset for
the original checkout and the production candidate (eight slots).
`FP_SLOTS` overrides the tag width and table size. `FP_SHARED=1` selects
the two-core U250 PE counts. Leave it unset for the full-width profile.
The fixture detects whether the checkout provides a fault cancellation
input and holds it inactive during measurement.
The testbench loads FP32 operands through the register window while paused,
then serves synchronous instruction reads. All eight lanes participate.
The CTA closes as soon as the last warp ends. There is no memory traffic,
external contention or IDX work. These measurements isolate core issue and
writeback and exclude operand preparation and full-operator timing.

- `add`, `mul` and `fma` each rotate through 16 independent destinations
  in a single warp. `chain` updates one accumulator on every FMADD.S.
  `multi` interleaves eight independent warps of FMADD.S.
- `div`, `cvt` and `max` exercise FDIV.S, FCVT.W.S and FMAX.S separately
  to distinguish their service times. They also rotate 16 destinations.
  `divchain` keeps a single dependent divider chain to distinguish
  eight-cycle batch spacing from the 44-cycle consumer gap on U250.
- `mixed` repeats FADD.S, FMUL.S, FMADD.S, FDIV.S and FCVT.W.S.
- `csa64` computes eight Keys in parallel from rotating synthetic dots and
  signed weights. It follows the [64-head reduction order](../../../../doc/andante-openbpu4/proposal.md#csa)
  with ReLU, odd products, fused even terms, four partial sums and a final tree.
- `softmax` normalizes eight rows of eight logits, one row per lane. The
  spread is below ln(2)/2, so the range exponent is zero. The code subtracts
  the maximum, interleaves the [degree-seven polynomial](../../../../integration/vortex/msa/stable_exp.h),
  sums the exponentials, divides once and scales each output.

The checker replays each warp in order, uses libm `fmaf` for fused results,
and checks every writeback by warp, register file, register and lane, including
NaN boxing. It checks the CSA sums independently with exact binary fractions
and the normalized softmax against double-precision exp with absolute error
below 1e-6. The comparison requires identical instruction and operand hashes.
Use `--check-production` for full width and `--check-shared` for the FPGA
profile. Each checks class latency,
independent issue intervals, peak overlap and the dependent chain against
the [SIMT timing contract](../../../../doc/openbpu4/rtl_specs/simt/openbpu4_simt_fpu.md#latency-and-sizing).

## Reading the results

Each `idx*/metrics.csv` uses core clock edges and counts a warp instruction
once. `total_cycles` spans scheduler release to observed idle, including CTA
launch, drain and return. The FP window runs from the first `fp_start` to the
last accepted writeback (`fp_done && fp_accept`). `ops_per_cycle` divides
the operation count by this elapsed interval. Issue gaps measure successive
starts. Latency measures each start to its matching writeback.

Outstanding operations count from the start edge up to, but excluding, the
writeback edge. Peak occupancy samples after both events on a shared edge.
Mean occupancy equals the sum of latencies divided by the FP window length.
Within that same half-open interval, `no_fetch` counts cycles without an
execute slot or available warp, and `issue_blocked` counts failed execute
attempts due to a hazard or write-port conflict. Normal synchronous fetch
cycles belong to neither counter. Each case retains its code, seeds and
event trace for auditing. Speedups divide original cycles by candidate cycles.
