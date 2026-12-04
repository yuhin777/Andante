# E12. RTL kernel performance

Keep Verilator workload configurations and paired timing reports here. Select verified workloads from [E10](../e10-verification/README.md) and use the same event definitions as [E5](../../level2-sm120/e05-operator/README.md).

For baseline and Andante, record the three timestamps, both elapsed cycle counts, and each design’s clock when converting to time. Identify the sparse-path ratio and its tested scale for any E15 comparison.

## Andante v1 winner-to-panel timing

Replay the same recorded DeepSeek CSA Top-512 lists, page tables, KV layout and local windows through the kernel and the existing DXA. Program descriptor slots for the source layouts before the timed gather. Check every accepted copy against the reference physical slot, source element coordinate, destination panel and byte count. The compressed global pool and the contiguous logical local window use their respective page tables. Split a window at physical discontinuities. For MiniMax, check 128-token block expansion, the forced local block and the causal tail.

One reproducible input is the archived RTX 5080 capture `csa-sm120-20261129T082233Z`, using the last 128 query rows of `h128k.jsonl` with its `h128k.inputs` manifest and page maps. In the recorded winner order the 65,536 global IDs form 64,507 physically consecutive runs when counted separately per row. A run continues if the next physical slot is exactly the previous slot plus one. These are slot-locality counts. Descriptor extent, data and scale layout, and the destination panel determine which copies the kernel can combine.

Time the interval from the local winner barrier returning through the final required panel becoming readable in SMEM. Collect the following counts per core, using the same input order, SMEM space, descriptor shapes and memory service in each comparison.

| Counter | Sampling condition |
| --- | --- |
| Issue starvation | A further copy is needed, its destination and barrier resources are available, DXA can accept it, and the warp presents no request. Break down warp time spent on page lookup, coordinate calculation and issue scheduling. |
| Outstanding memory wait | An accepted read is outstanding and the next panel the consumer needs is waiting for its data. Record outstanding depth, response latency and physical transactions. |
| Backpressure and local write delay | Record request-valid cycles stalled at DXA admission, cycles waiting for destination reuse, and returned data waiting for an SMEM grant. |
| Consumer stall | The BF16 consumer is ready to advance and its next panel is unavailable. Attribute this critical path to one of the stages above. |

Issue starvation and outstanding work may occur on the same cycle for different copies. Report their intersection and the critical-path attribution. Also report group output intervals and full-operator cycles to capture overlap across groups.

To quantify the opportunity for an optional indexed-gather DXA entry point, compare the software issuer against a timing-model replay that presents its next pretranslated copy as soon as all original dependencies permit. Keep the accepted address sequence, buffer lifetime rules, DXA outstanding limit and downstream arbitration identical. Report the change in consumer stalls and final output time. Compute coalescing opportunities only after page translation, checking physical contiguity, descriptor extent and destination layout. A reduction in issue stalls that shortens the critical path supports evaluating batch issue. Persistent memory waits call for examining outstanding depth and locality.
