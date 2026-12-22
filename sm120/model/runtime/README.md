# SM120 request scheduler

The C++17 runtime simulates the [SRAM-CIM request schedule](../../../experiments/level2-sm120/e07-design-space/README.md#request-throughput). The [Python driver](../prefill.py) supplies one record for a batch of requests with the same tile costs.

```sh
make -C sm120/model/runtime -j2 test
sm120/model/runtime/build/sm120-engine prefill < request.txt
```

## Prepared grid v8

Use the v7 fields with version 8 and append local launch cycles, Q preload
cycles, Q read bytes per tile and a source-weighting flag (0 or 1). The
tile body and bytes already include the launch and Q work. The external
scan fraction now applies to K only. See [the phase and service definitions](../../../doc/sm120/contention.md).

## Prepared grid v7

Use the v6 header with version 7, no preparation, a finite batch and
the entire measured Mapping + Attention interval in cycles as consumer
service. Append the ID bytes per tile, final acknowledgement cycles and
arbitration selector (0 for dominant share, 1 for scan first, 2 for Main
first). The tile fields are body, publication, scan **read** bytes and
the tile's accounting share of grid L2 bytes. External fractions apply
to scan reads and the whole grid. Writers are scheduled explicitly.

See the [port and time accounting](../../../doc/sm120/grid-service.md),
[driver](../../../experiments/level2-sm120/e07-design-space/sram-cim/grid_batch.py)
and [tests](../../test/test_grid.py). All returned times are core-relative.
The driver adds the measured batch control proxy. Use the earlier
versions only to reproduce their respective service assumptions.

## Finite batch v6

Use version 6 in the header below and set `warm = 0`, `epochs = 1`.
The [prepared sparse replay](../../../experiments/level2-sm120/e07-design-space/sram-cim/prepared_batch.py)
sets `batch_barrier=True` and both preparation fields to zero. Every scan
can start immediately after conversion. The timeline starts at that boundary.
Its last completion plus the measured layout conversion and dispatch allowance
gives the batch time. Keep host transfer and polling separate.

The historical [full operator study](../../../experiments/level2-sm120/e07-design-space/sram-cim/finite_batch.py)
sets `batch_barrier=True` in the [driver](../prefill.py). All requests
are resident at entry. Preparation and any recurring conversion run once
per request before the first index scan. Each writer's visibility return
releases its SM. Only a request-wide successful join enables native mapping
and attention. One grid owns the device through its final partial wave.

* Serial finishes the previous grid before starting another request.
* Async fills idle sites from subsequent prepared requests. Mapping and
  attention can overlap their scans. Requests never recycle within a batch.

The timeline gives preparation, scan, last ID write, join, grid launch and
final reader in model cycles. With prepacked inputs preparation takes zero
cycles. The maximum completion is the complete core time. The driver adds
a submission and synchronization allowance once per request outside this
window. Pressure counters integrate lost cycles while each client runs.
Scan and native losses can overlap. See [tests](../../test/test_dispatch.py)
for idle sites, writer visibility, the batch barrier and final drain.

## Historical prefill v4 input

The default v4 interface preserves earlier studies. Only v4 supports
replenishment or preparation overlapping a scan.

Use a whitespace-separated header followed by one row per tile in request order.

```text
4 sms batch ntiles rows parts overlap warm epochs consumer_cycles l2_bytes_per_cycle dram_bytes_per_cycle scan_spill consumer_spill pack prepare_cycles prepare_bytes producers join_cycles
body_cycles publication_cycles scan_bytes consumer_bytes
```

- Each request has `ntiles` tiles of `rows` rows and `parts` consumer CTAs per row. Set `pack = ntiles`, `producers = sms` and a positive integer `join_cycles`.
- Scans, preparation and attention share virtual service time. Aggregate traffic above either link rate slows this clock. The two spill fractions specify the shares of scan and consumer bytes reaching DRAM. All preparation bytes reach both links. Set both preparation fields to zero for an already prepared request.
- Publication takes wall-clock cycles. Each SM can start a new scan once its writer retires. The last writer starts one wall-clock join for the whole request. Only then can its consumer grid begin. The request can recycle after its final CTA retires.
- With `overlap = 1`, scans may run alongside another request's native work. With `overlap = 0`, the runtime serializes requests. Preparation and attention always serialize with each other.
- For a finite batch set `warm = 0` and `epochs = 1`. Otherwise the runtime replenishes completed requests, skips `warm` batch populations and times `epochs` more.

The command emits one JSON object. Divide `completed_rows` by `cycles` and multiply by the SM frequency in Hz to obtain rows/s for the measurement window. The driver applies the resource floors and dispatch allowance. Invalid records or scheduling invariants produce a diagnostic on stderr and exit code 2.
