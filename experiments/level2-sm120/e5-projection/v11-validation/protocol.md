# SM120 V11 adversarial validation registration

Version under test is 5d5b48441607675d5ab6dcd6148fe9dd1c9ca835. Keep
its complete source, two original archive manifests and nominal prediction
ledger before any new measurement. No fit to new traffic, slowdown or total
time. The historic port probes and per-family native residuals are the
only prior calibration. The original scan and slower repetition are
diagnostic. Engineering trials, each with separate labels, do not enter
the registered tables.

## Scanner

Use the new cases and per-source geometry in the scan design. Predict
using commanded starts and half-group periods, then acquire measurements.
The nominal clock for each physical sector follows V11 issue order. On
the 5080 use the existing 64 MiB, 16-way, 128 B line, 32 B sector model,
1/32 whole sets, seed 13, 852-cycle returns, 16384 entries and 32
consumers. One address space covers the whole measured range. Discard
no late starts, failed pacing targets or anomalous counters. Replacing
the command with the per-CTA measured first gate and mean period after
acquisition is diagnostic only. First and last gates cannot reconstruct
intra-warp delays.

M0 charges each physical K sector once per history. M1 charges every
access. M2 uses half of the demand. M3 charges unique sectors when the
unique footprint fits the configured cache, otherwise one pass per
declared launch cohort of each history. It keeps no tags. M4 is the
sampled fully associative sector LRU stack distance from V11. M5 uses
the frozen tag, pending and replacement model. Include FIFO, 8 and 32
ways, 48 and 80 MiB effective capacity, 1/8 and 1/128 sets, no pending
merges, separate state per history and artificial K alignment. Selected
full-set replays check numerical convergence. Report execution overhead
for identical inputs including address generation, excluding subprocess
startup and CSV parsing. Controls keep the logical byte count. Scanner
writes are small unmodeled instrumentation and are predicted as zero.

Report all cases and model-separating cases where commanded M0 and M5
DRAM reads differ by at least 5% of M0. On single-history capacity
ladders use the first sampled footprint with DRAM reads at least 1.10
times compulsory bytes as onset, 1.50 as substantial loss. Also give
the previous sampled footprint as the lower bracket. Do not interpolate,
or extrapolate censored crossings. Use the same rule per release delay
and for normalized launch distance at fixed capacity. Normalize DRAM by
logical K bytes only when no independent background reader is present.
Compare background-in-window against background-after at fixed requests.
The profiler read lookup hit ratio and apparent traffic reuse are separate
quantities.

## Real Mapping and Attention

The registered identity is the new combination of prior ID streams with
the paced scanner. Archived isolated evidence at these same shapes makes
this a holdout for concurrency, not an unseen native kernel family. Use
fixed profile, length, layout, release, state and independent solo timings.
Use no joint timing, counters, overlap, SM placement, hit rate or post hoc
fit as forecast inputs. Pass only geometry and solo fields to predictors.
Scope the scanner to K. Main includes the entire captured native range.
A warm condition preloads A once before the measurement. Resource-only
controls with the same scanner launch footprint are separate arms. They
help identify confounding but cannot be subtracted as an exact correction.

For both panels report mean absolute and signed relative errors, nearest
rank P95 and maximum absolute relative errors, signed and absolute
native-unit errors, per-case predictions and observations. Keep zero
denominators and report their counts outside relative metrics. Score
the signed concurrent minus IA and AI read increments in bytes and
percentage points of the corresponding serial range. Compute per-arm
slowdown relative to its own mode's independent solo time. Include
non-overlap and report launch order failures. Timing and NCU process
differences are measurement diagnostics. Whole-range counts cannot
identify a particular client's misses. Hold all claims to 5080 proxies,
including when comparing with hypothetical 170+170 forecasts.

Traffic goals are 5% L2 and 10% DRAM MAPE. Timing goals are 15% per-arm
slowdown and 10% elapsed MAPE. No score or outlier changes an inclusion
rule. M0 vs M5 evidence includes paired absolute errors and wins on
eligible, non-tied rows. Resample clustered geometries for repeated
releases rather than treating repetitions as independent observations.
