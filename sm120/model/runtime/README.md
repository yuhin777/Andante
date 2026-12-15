# SM120 request scheduler

The C++17 runtime simulates the [SRAM-CIM request schedule](../../../experiments/level2-sm120/e07-design-space/README.md#request-throughput). The [Python driver](../prefill.py) supplies one record for a batch of requests with the same tile costs.

```sh
make -C sm120/model/runtime -j2 test
sm120/model/runtime/build/sm120-engine prefill < request.txt
```

## Prefill v4 input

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
