# Revision 1 CSA cycle estimates

This historical model applies only to the [one-row revision 1 kernel](revision-1.md) and its BF16 consumer. Use the [current workload](experiments.md#current-performance-workload), [V2 calibration method](experiments.md#choosing-the-point) and [Folded service equations](analysis.md) for new RTL work. The revision 1 commands below reproduce that earlier study.

## Replay-calibrated CSA model

Use this path for the [executable native and IDX schedules](revision-1.md#44-executable-csa-schedule). The cost model from PR #45 remains available below to explain the change in assumptions. Its retained-batch Top-512 estimate does not price the new global radix search.

Run the [E12 replay matrix](../../experiments/level3-rtl/e12-kernel-performance/csa/) with `--suite calibration` to regenerate the production pairs, two edge controls and the single-core holdouts. Run `--suite all` for the additional scheduling and input controls. Point the model at a fresh directory containing only the completed cases from one build.

Both arms on a two-core cluster use four native FMA PEs, one shared DIV/SQRT PE, four conversion PEs and four miscellaneous PEs per core. The one- and four-core builds use full width. Refit the gap and drain after changes to the request, writeback or memory paths. Even common attention can contend differently with the two producers. Keep earlier traces separate and compare matched instruction, input and output hashes before attributing a cycle change to hardware.

```sh
python3 experiments/level3-rtl/e12-kernel-performance/openbpu4_cycles.py --csa-rtl "$RUNS"
python3 experiments/level3-rtl/e12-kernel-performance/csa/timing.py "$RUNS" --json
```

The [trace reader](../../experiments/level3-rtl/e12-kernel-performance/csa/timing.py) checks file hashes, validation results, causal Key counts, native packet counts, IDX read, rank, merge, publication and dot counts, common K16 work and stage ordering. It compares runs only at equal input hashes, software sources, host oracle, linked attention bytes, active positions and cluster size. Serialized and overlapped IDX use the same simulator binary. The matrix archives the RTL file-list hashes, packaged Vortex hash and executable identities in `build.json`. The one-core P=4 replay isolates software choices. Use the production two- and four-core runs for cluster comparisons. The measurement includes the fixed AXI stalls specified by the replay. It gives cycles at one common clock, without a frequency or power assumption.

### Observed boundaries

- `launch` covers core enable through the cluster completion and memory drain. It includes software setup, score spill, selected-ID diagnostics, result writes, CTA transitions and idle-hart participation. Host fixture generation, IRAM preload, upstream projections, cache compression and host readback lie outside this interval.
- `sparse` spans the first accepted native or IDX K64 beat through the final accepted attention output or LSE store at the core's global interface, inclusive. Take the earliest start and latest end over active harts. Keep the later memory drain in `launch`. A score-only case has no sparse output endpoint.
- Native `score` spans the owner's row setup through the score-ready marker after all worker fences. `mma_span`, optional `reader_span` and `worker_span` overlap. The producer span ends at return after the MMA drain. The reader span ends at its final join code. The worker span runs from the first ready packet to the last worker’s global-fence issue. The owner’s score-ready marker also includes fence completion and the final join. `topk` covers the selector call. The probe also counts actual cycles in which a worker launches FP work while a K64 beat transfers, a window is busy, or both. No interval union is inferred by summing the spans.
- IDX `score_select` runs from the first dot to the actual final list acknowledgement. The wait-return marker can lag a completed publication. Report the admit, Key, dot, rank, selector close and merge, SMEM grant, acknowledgement and arrival spans for each job. The K16 and IDX K64 simultaneous-fire count measures a stricter event than attention and scan lifetimes overlapping. The intersection is time with both stages live. Only a paired comparison measures clocks saved.
- In both arms, `attention` starts at the common routine and ends at its return marker. It partitions exactly into setup/translation and one to four 16-head batches of QK, softmax including LSE and normalization, PV, and output including loop control. PC markers use issue edges and half-open intervals. The final sparse store can precede the return marker.

For a causal sequence, measure `B` on native hardware, `S` with serialized IDX and `X` with one-job lookahead. Report `B/S`, `S/X` and `B/X` at identical boundaries. A single-row decode has no next job. Only the normal IDX entry is measured for decode. It skips lookahead after a last-row branch. Recompute both arms whenever the shared consumer changes.

### Interior interval at 48 Ki

The [48 Ki replay](../../experiments/level3-rtl/e12-kernel-performance/csa/README.md#measure-latency-and-interior-intervals) fixes the two-core P=2 build and one 16-head attention batch. Keep the native, serialized and lookahead arms separate. With four suffix rows each core serves two rows. The sole gap ends at a final join, where lookahead skips a submission. Use the measured launch and sparse times for this short run.

With eight rows each core serves four rows. Let `a[0..3]` be that hart's attention start ticks. Charge the following terms once per hart.

```text
offset    = first_dot_h − earliest_first_dot
fill      = a[0] − first_dot_h
first_gap = a[1] − a[0]
II        = a[2] − a[1]
last_gap  = a[3] − a[2]
drain     = last_store_h + 1 − a[3]
end_h(w)  = offset + fill + first_gap + (w − 3) × II + last_gap + drain
```

At w=4, `max_h end_h(w)` must reproduce the eight-row sparse interval exactly. At w=16 the same coefficients predict the **32-row** sparse interval. Add the eight-row launch minus sparse difference once to predict total launch clocks. Preserve each hart's offset and edge costs until after projecting. An interior gap already includes the next submission and any exposed stalls. Do not add the submission correction from the two-wave model below.

Use the measured 32-row run only for checking. For either length discard the first and last start-to-start gaps. The eight-row case has one retained gap per hart and the 32-row case has 13. Take the arithmetic mean on each hart and then the larger of the two means. This estimates the interval for two rows under equal static assignment. Divide the native interval by the lookahead interval for a **rate estimate**. Divide the complete native launch by the complete lookahead launch for **finite-run speedup**. Report `predicted / observed − 1` separately for each timing and ratio. The sign exposes overprediction or underprediction.

Within a length require identical input, host fixture and consumer across arms. Across lengths require the same sources, fixture, consumer and simulator for each arm. The input image changes with the suffix. J ranges from 12,280 to 12,288, so all rows use 192 native panels and 768 IDX groups. Rank distributions, selection work, memory locality and skew may vary. Recheck after any service or schedule change.

### Compare like timing windows

Report native index time (score plus Top-k), native attention, serialized scan I (first dot through publication) and serialized attention A as arithmetic means across all rows at that length. The peak dot time D is 64 clocks per Key at P=2 with 64 D128 heads. All rows in this experiment fill the same number of groups. Use the longest row for D.

For constant scan cost C, use C=D to study raw issue and C=I to study overlap given measured scan service. The idealized interval is `G = max(C,A)`. A finite launch with w waves costs `C + (w−1) × G + A` under the same assumptions. Compare launch times with this finite cost. Compare interior intervals with G only when an interior sample exists. For each boundary the idealized speedup is B divided by that cost. Attainment is that cost divided by X, equivalently observed speedup divided by idealized speedup.

These estimates assume free staging, uniform service and no contention or skew. The model based on I describes the schedule with measured costs. It cannot establish peak dot utilization. Keep the per-length stage model separate from the eight-row forecast. Its 32-row inputs never enter the forecast.

### Forecast from two measured waves

For each context and each cluster configuration, run two consecutive rows per hart. Let `d` be the hart's first K64 offset from the earliest cluster K64, `F` the time from that hart's first K64 to its first attention start, `G` the interval between its two attention starts, and `D` the interval from its second attention start through its last output acceptance. For `t` rows per hart the prediction in sparse clocks is

```text
T(t) = max_h [ d_h + F_h + (t − 1) G_h + D_h + adjustment_h ]
```

Each arm gets its own measured fill, gap and drain. In particular `G_X` already contains concurrent memory contention and any exposed tail of the next scan. The first join includes submission of the second job. The final join skips submission, so repeating only that terminal gap would omit the cost of later submissions. Estimate a submission from the difference of the first and second join-return to ID-export intervals. Add `(t−2)` times that estimate to X. Never apply a second overlap credit. With two rows per hart, the model must reproduce the measured sparse interval exactly. This identity checks the timing boundaries only. Use a separate three-row P=4 single-core run at 128 Ki to test each two-row fit against a measured interior interval. It tests short-run extrapolation on that geometry. Cluster skew and longer cache histories remain outside that check.

For the last 128 queries at 32 or 128 Ki, recompute `J=floor((q+1)/4)` at every position. All rows still issue the same number of 64-Key native panels. Scale the observed Top-512 interval by the ratio of live eight-Key vector counts. On IDX scale the observed first-to-last dot span by the change in 16-Key group count. Limit any saving to the part of the scan exposed after the previous attention. Use the first measured row for fill and the second for steady state. Leave the common consumer at its observed service. The calibration predicts a repeated two-wave schedule. It does not capture a change in score distribution, digit cutoff, cache state, inter-hart skew or later-wave contention. Keep a continuous 128-query run separate from this forecast. A change of geometry, AXI service, precision or workload requires new anchors.

Calibrated numbers, per-case event traces and validation artifacts belong in the main checkout's local E12 results. No fitted cycle or speedup constant is an input to the checked-in model.

## Analytical reference from PR #45

Run the [Python 3 model](../../experiments/level3-rtl/e12-kernel-performance/openbpu4_cycles.py) from the repository root. It uses only the standard library and writes analytical predictions to standard output. No timing measurements are inputs.

```sh
python3 experiments/level3-rtl/e12-kernel-performance/openbpu4_cycles.py
```

The model checks the [FP schedule](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md#scalar-service) against a separate issue-by-issue recurrence. It tracks each chain's next readable edge and each of eight tags' first free edge. It also checks direct append and the first cutoff batch in Top-512, equal consumer savings in both serialized arms and the absence of overlap for one job. These are formula checks. The [verification plan](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/verification.md) describes the RTL and kernel evidence needed to replace the assumptions.

### Reading the analytical output

- `C` denotes CSA. The next fields are core count (also native dot width), prefill `P` or decode `D`, and final context in Ki tokens. Times are integer core clocks.
- `B`, `S` and `X` give matched native, serialized IDX and overlapped IDX time. `F` replaces native indexing with its padded issue or independent cold-read floor, whichever is larger. It omits all native reduction and selection overhead. `fixed` keeps both clients at mixed service throughout a pair.
- `fill`, `mixed`, `a`, `t` and `ax` give isolated first scan, sum of mixed pairs, isolated last attention, jobs per core and mixed-rate attention. The model evaluates each core's causal sequence, charges the nominal contender count through the last job and returns a maximum for each column. Maxima may come from different cores.
- `B/X`, `F/X` and `S/X` isolate the three [comparisons](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md#6-fill-steady-state-and-drain). `0cdb125 B, X` uses the old one-outstanding RTL's single-warp issue gaps. `historical B, X` uses the former 18/38/12/8 per-instruction estimates. Both sensitivities keep the **same revised software**, including vectorized native selection.
- `width`, `variant` and `long` correspond to the [sensitivity study](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md#sensitivity). A narrower logical Indexer repacks lane indices and reduction routing and issues more chunks. Native dots and attention retain the physical width. Merely masking physical lanes would drop work. A single slot serializes Key refill and use. `slow=2` doubles request spacing.

### Scope of the reference

`wave` prices one full-width homogeneous batch from first issue to the next usable execute slot. `predict` selects `fpga_wave` at `P=2`. The FPGA divider uses eight clocks per independent vector and writes at 42. A serial dependent issues at 44 on the two-clock grid. Every other class retains the full-width schedule. The model checks both against issue-by-issue recurrences. Historical and single-entry sensitivities retain their original physical widths. `software` groups independent chains and charges explicit drains between batches. `native` and `attention` use the same prices in every arm. `scan` retains the dedicated IDX rates. `predict` combines the stages using the [mixed-service rule](https://github.com/yuhin777/Andante/blob/905e720f98ff46be1ee2c2df4f1990d2a56fd424/doc/andante-openbpu4/analysis.md#6-fill-steady-state-and-drain). Change issue cadence, completion gaps, buffering or workload grouping only with corresponding changes to the schedule and its checks. A smaller tag table may require splitting batches.

The study covers prepared E12-sized inputs and the 512 Ki sensitivity with full winner lists. Native CSA pads its last 128-Key panel for compute and selects only live ranks. The empty-scan branch describes publication only. Tiny jobs, partial attention panels, extra CTA transitions and cache hits require separate event accounting.
