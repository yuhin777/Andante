# Native transfer measurements without a profiler

## Scope

Each input replays request zero of a 1,024-query prepared batch at offset
200000. The seven real consumer kernels use the original Mapping and Sparse
Attention methods, including their integrated KV accesses. The package
contains anonymized address offsets, metadata and executable source. Dense
Q, KV and sink values are regenerated deterministically. No model weights,
historical timing data or joint measurements are needed by the driver.

| Profile | Context | KV record bytes |
| --- | ---: | ---: |
| mistral | 131072 | 656 |
| ax | 524288 | 656 |
| kimi | 262144 | 1152 |
| dots_bf | 131072 | 1152 |
| glm | 524288 | 528 |
| ernie | 262144 | 1152 |
| csa | 1048576 | 584 |

The original request ID digest, GPU mapping digest and every AM11 physical
offset must agree. CSA reconstructs the compressed page permutation and
uses the two original pools. Its data stride is 576 bytes with a separate
page footer. GLM expands selected groups by four. Pool bases are checked
for alignment. These are allocation-relative offsets. Physical page
colors, hardware cache indexing and resulting hits remain unobserved.

A CUDA reader proxies K accesses only. It has 128 warps in either eight
512-thread blocks or 64 64-thread blocks. Warp t scans the prefix for
rows 8t through 8t+7. Groups of 16 keys occupy 1088 bytes. Each scheduled
half loads 512 data bytes and 32 scale bytes with cache-global loads.
The fan changes how many warps share one history, either 2 or 128.
The total requested K bytes stay fixed. The nominal issue interval for
a half is 8p cycles at 2730 MHz, with p of 16 or 32 by profile. Logged
gate times describe the progress of a software loop. The proxy leaves
out Indexer arithmetic, heaps and the private hardware lanes of Andante.

## Build and run

Run these commands from this directory with ARCHIVE pointing to the
historical experiments/level2-sm120 directory. Provide new output paths.
The packing step checks the archive ledgers, first.i32 files and prepared
bundle. An existing complete kit is sufficient on the target.

```sh
python3 -B pack.py "$ARCHIVE" "$KIT"
python3 -B -m unittest -v test_transfer.py
```

The measured environment uses Linux x86-64, Python 3.12, torch
2.11.0+cu130, Triton 3.6.0, CUDA Toolkit 13.2 with nvcc, and FlashInfer
0.7.6 from commit 4f3c43cf9029a5028fb0b8e039e91f75b44d6fee.
The separate offline directory in the acquisition archive contains the
source and four pinned submodule archives, Python package locks, a wheel
manifest and an extraction script. Install the matching base dependencies
including pip in an isolated Python 3.12 virtual environment before using
the optional offline source install. The base wheels are a separate
download. Preexisting system packages need no changes.

```sh
python -B "$OFFLINE/restore.py" "$OFFLINE" "$NEW_SOURCE_TREE" --install
```

Select one idle GPU. Set SMS to 84 on a 5080 or 170 on a 5090. Run
without Nsight Compute and without attaching a CUPTI activity listener.
There are 21 independent repeats per mode per case. A five-repeat option
is permitted on the 5080 for the rehearsal.

```sh
bash "$KIT/launch.sh" solo --out "$SOLO" --expect-sms "$SMS" --reps 21
```

Stop here until the forecast has been generated. Read the solo directory,
the kit and independently registered inputs. Supply one CSV row per
(case, mode, variant) for the complete eligible design including solos.
The required variants are M5, admit, sm, dual, l2only, dramonly and strong.
The cut hashes the full prediction file and independently measured inputs.
The joint worker verifies these hashes both before and after measurement.
Preserve the cut in a timestamped archive before launch. The integrity
check alone cannot certify the predictor's provenance.

```sh
python -B "$KIT/freeze.py" "$SOLO" "$PREDICTIONS" "$CUT"
bash "$KIT/launch.sh" joint --out "$JOINT" --solo "$SOLO" \
    --expect-sms "$SMS" --predictions "$PREDICTIONS" --cut "$CUT"
python -B "$KIT/reduce.py" "$SOLO" "$JOINT" "$RESULT"
```

Each process builds its own reader and SM probes. The driver checks the
package manifest and verifies GPU identity, runtime versions, source
digests and available partitions. Exit files, logs and checksums are
retained. Use a new destination for retries. The optional managed scripts
in the source tree support the 5080 archive layout.

## Identification and limits

* Shared streams are eligible for the entire device. CUDA Green Contexts
  request exactly 8 or 64 SMs for I and the whole remainder for A.
  Three oversized grids on each stream separately verify actual eligibility.
  A missing split is recorded in availability.json and excluded from both
  stages. The shared cases remain eligible. An explicit shared-only launch
  should be applied to both stages and disclosed. The reader logs SM IDs
  per CTA on each repetition. Attention placement is inferred from the
  stream probe and eager dispatch. Kernel-level occupancy and active
  overlap for A cannot be reconstructed from this experiment.
* The solo process measures five I pilots and five A pilots per condition,
  followed by randomized I, A and control_I trials. The joint process
  measures both serial orders, nominal simultaneity and two staggered
  releases. A positive lag holds A for 25% of the I pilot. A negative lag
  holds I for 25% of the A pilot. The three matching control modes use the
  same reader kernel with a timed FMA loop in place of K loads. Its budget
  comes from the independent I pilot. Issue activity, duration and power
  can differ, so a control difference cannot identify a precise number of
  cycles due to a single cache or DRAM resource.
* A 384 MiB sweep precedes every trial. This conditions cache state without
  guaranteeing perfect eviction. A 600 microsecond staging gate allows
  eager commands to queue. CUDA event spans bracket the individual
  consumers after programmed release waits. Joint wall time starts at the
  first consumer event and ends at the last completion, including any
  intermediate gap. The A span includes mapping, dispatch gaps and real
  attention. Sweep, setup, JIT and staging time are excluded.
* The reduction retains samples and per-field medians in samples.csv and
  bench.csv. The medians can come from different repetitions. overlap_ns
  is an event-span intersection and actual_lag_ns is the observed A start
  minus the I start. Reader global timestamps use the preceding epoch
  store. i_wait_proxy_ns and gate_overlap_ns combine this timebase with
  CUDA events, so they include clock-origin skew. rep0 fields are from
  the first measured repetition only. Empty active fields mark unavailable
  profiler data. No hit rate, DRAM bytes or active-kernel concurrency is
  inferred from the timing samples.

An optional archive audit recomputes the forecast binding from the supplied
predictions, checks the recorded clock order and requires byte-identical
regeneration of all three result CSVs. Host UTC is used for this order
check only. The acquisition durations come from device events.

```sh
python3 -B audit.py "$KIT" "$SOLO" "$JOINT" "$PREDICTIONS" "$RESULT"
```

Compare two independently acquired solo archives with the command below.
It records structural equality fields, reader checksum equality, dispersion
and any repetition above 1.3 times its condition median. The threshold is
a post-acquisition diagnostic and excludes no samples. GPU draws from the
same seed may produce different values on devices of different sizes.

```sh
python3 -B diagnostics.py "$SOLO_5080" "$SOLO_5090" "$NEW_DIAGNOSTICS"
```
