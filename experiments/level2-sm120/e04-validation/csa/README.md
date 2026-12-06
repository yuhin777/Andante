# CSA calibration and overlap accounting

Use Python 3.11 or later. Keep inputs and generated artifacts outside the PR. Set MAIN to the main checkout, MATRIX to the extracted E1/E2 matrix archive with per-shape samples and compressed SQLite profiles, and OUT to a new local E4 run directory. Run from this directory.

```sh
python3 -B audit.py "$MATRIX" "$MAIN/experiments" --repo "$MAIN" > "$OUT/audit.json"
python3 -B overlap_limit.py "$OUT/audit.json" > "$OUT/ideal-groups.json"
python3 -B -m unittest discover
```

The audit uses separate CUDA graph replays for unmarked totals and marked stages. It checks the original source hashes, trace intersections, replay fingerprints and published medians. It also checks historical simulator prefix and negative controls. The independent A/B branch experiment uses previously mapped slots only to assess resource contention. Its branch overlap cannot establish a valid producer-consumer schedule.

The ideal-group projection holds service per query constant. It keeps the residual serial and models a partial final group explicitly. It gives a hardware reference, separate from the [full-simulation gate](compare.py). Supply the latter with the full run identities, stage and contention counters, numerical checks and maximum calibration errors declared before evaluation. The gate reports errors without a speedup for failed calibration. Use the same clocks and input fingerprints for a hardware comparison. Cross-device [calibration controls](../../e05-operator/csa-pipeline/calibration/) have their own measurement provenance.

## Isolating resident selection

The diagnostic executables use the pinned FlashInfer header directly. Build them on the CUDA host with FI set to the checkout, CUDA to the toolkit root, and INPUT to the single-row 1,024-Key control with separate q, k, q_scales, k_scales, weights, ids and counts binary arrays. Run each backend in its own output directory.

```bash
for name in probe select tau; do
    "$CUDA/bin/nvcc" -std=c++17 --expt-relaxed-constexpr --expt-extended-lambda -O3 \
        --cudart shared -gencode 'arch=compute_120a,code=[sm_120a,compute_120a]' \
        -I"$FI/flashinfer/experimental/sm120_dsa_indexer/csrc" -I"$FI/include" \
        -I"$FI/3rdparty/cutlass/include" -I"$FI/3rdparty/cccl/cub" \
        -I"$FI/3rdparty/cccl/libcudacxx/include" -I"$FI/3rdparty/cccl/thrust" \
        -o "$OUT/$name" "resident/$name.cu" -L"$CUDA/lib64/stubs" -lcuda
done
cd "$OUT"
./probe "$INPUT" 4095 1024
./select observed-scores.bin
./tau
```

The probe recovers the unmodified resident kernel's score scratch after the single block retires, then checks the IDs. The second executable runs the pinned warp selector on an identical score row and writes a padded ID array, bitmap, cut-bin state and histogram for debugging. It can expose corruption even if scores agree. It cannot stand in for dynamic indexing. Record compatibility patches and failed parser gates independently. Do not score a replay with any ID mismatch.

The threshold probe separately exercises a device call with a forwarded
grid-constant pointer. Two ascending 8,192-entry sample rows give thresholds
of −128 and 8,064. Check both row counters, the tile prefix of 512 and
initialization of the fallback and zero-word buffers. This isolates call
frame and address handling. The full scan must still produce dynamic IDs.

## Growing context sensitivity

Run `python3 -B prompt_sensitivity.py "$MATRIX/summary.csv"` to examine a B1
prompt from an empty cache in 1,024-query chunks. This projection interpolates
E1 service times, sums the per-chunk savings and leaves all other work serial.
The flat short prefix and proportional long scan alternatives test assumptions
where early underfill or a kernel path change can invalidate interpolation.
The output is a CSA-only sensitivity study. Do not use it as a measured
whole-prompt or model speedup or as the acceptance denominator.

## Finite group planning

Use `python3 -B overlap_limit.py "$OUT/audit.json" --plan 84` for the B1
minimum group count at a given cap. For each group with exclusive end e
and start s, the path through its readiness costs I × e + A × (N − s).
Minimize the largest path over integer partitions. Replay the winning plan
with two ID banks released at consumer start and report whether it still
attains that floor. The slack is the extra time the whole chunk can spend
before it misses 90% of the steady opportunity. These plans assume linear
service, instantaneous ID handoff and unchanged serial work. Pass the comma-separated
sizes to the [packed driver](../../e05-operator/csa-pipeline/README.md#variable-group-widths)
through `CSA_GROUP_PLAN`. Check the actual wave count and service times
before using the plan. In a timing record, set `group_rows` to the cap
and `group_plan` to the same ordered integer list in both schedules.

## Warp vote probe

Build `resident/vote.cu` with the same shared CUDA runtime and embedded PTX
as the threshold probe. Run on hardware and repeat with one and multiple
host workers in each optional runtime. The probe checks all lane results
for full, half-warp and complemented ballots across 170 blocks. It isolates
the collective from threshold selection and Key scoring.

## Wave sensitivity

Run `python3 -B wave_limit.py "$OUT/audit.json"` to relax the assumption
that short groups have proportionally cheaper attention. Keep the measured
B1 attention budget and divide it among the minimum number of waves of
85 queries each. Every nonempty group through 84 rows takes one wave.
Compare linear producer service with a second sensitivity in which up to
42 scanner domains each serve one row per step. Normalize the latter by
the minimum 25 steps for 1,024 rows. This explores scheduling at an assumed
throughput. It does not measure offload, change the Native denominator or
establish a calibrated model. More than 25 steps can increase producer work.

The screen moves the 16-row group among twelve full groups and also tests
the integer plan obtained under linear service. It assumes no extra launch,
mapping, memory or arbitration penalty. Two result banks release at the
start of consumption. Check the trace for stalls and contention between
concurrent groups before recommending a launch order.

For a pipeline with `fused=1`, also supply a full `unfused` control with
the same PTX digest, packing, preparation order, delivery, slots, plan,
hardware and work. Both runs pass the same input and numerical checks.
`S_overlap` retains the Serial to Pipeline ratio. Factor it into
`S_schedule_only` and `S_refill` to isolate the mapper change. Report
`eta_unfused` against the unfused Serial service graph and leave fused
efficiency unset until a per-owner service graph is available.
