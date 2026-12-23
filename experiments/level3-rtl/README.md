# Paired RTL evaluation

**Prepared-input Sparse Attention Batch Speedup** compares the elapsed
times of the same finite batch from resident inputs through the final
drained status. E6 uses simulated cycles and E8 uses host command time.
E7 prices the full Native and Async activity windows on the two clusters.
Compare schedules only within the same workload and platform.

| Time ratio | What changes |
| --- | --- |
| Native / Andante Serial | Dedicated Indexer and Top-K path, including kernel and handoff costs |
| Andante Serial / Andante Async | Scheduling on the same Andante image, including launch count and overlap |
| Native / Andante Async | Overall batch speedup, the product of both contributions |

Include ID writeback, transfer and visibility waits, Mapping, KV Gather,
Sparse Attention, runtime conversions and movement, launch, synchronization,
contention, fill and drain. The [batch contract](../../doc/openbpu4/batch.md)
excludes Preparation and Output Projection. Preserve interior rates and
complete-operator timings under their own boundaries.

E1–E3 cover workload measurements, E4–E5 cover operator timing and model
projection, and E9 covers serving sensitivity. Older IDs remain part of
the original archive paths and scripts.

| Experiment | Workload | Archive directory |
| --- | --- | --- |
| [E6 Verilator](e6-verilator/README.md) | CSA 18 Ki, six requests, 16 of 64 Main heads | [e12-kernel-performance](e12-kernel-performance/) |
| [E7 ASIC PPA](e7-asic/README.md) | CSA 24 Ki, two requests, 16 of 64 Main heads | [e13-ppa](e13-ppa/) |
| [E8 FPGA](e8-fpga/README.md) | U250, all heads, matched profile and length | [e14-fpga](e14-fpga/) |

## Hardware configuration

Both clusters have two cores, a synchronous shared L2 and the same
asynchronous issue and completion mechanisms. Each core can issue
128 MXFP4 products per cycle. Both use the same Main binary within a pair.

* **Baseline** uses the original Native Tensor Core and software Top-K.
  The optimized R-B kernel keeps the scores and IDs on chip for the 18
  and 24 Ki cases. Long contexts use the profile's tiled selection.
* **Andante** uses C2 with continuous issue within each group. Each local query read serves two resident keys.
  The optimized selector drives the same physical FP4 lanes used for
  Native MMA. The global join makes the ordered IDs visible before the
  request's Main launch. The next request's scan can overlap Main.

Both ASIC implementations use a continuously running clock. Retain
the B2, B8, C4, C8 and clock-gating studies in their original archives
for internal analysis. Use the full E7 pair for power and energy and
keep the E6 and E7 head limits separate from full-head board measurements.
