# E5. RTX 5090 operator baseline

Use the [native protocol](prefill/native/protocol.md) to measure the [cached-prefill workloads](../../../doc/workloads.md).
Each request uses a private prefix and 1,024 new BF16 rows. Preserve the complete operator
and the interval from index entry to final output in the same marked run.

Use the [fixed-B protocol](prefill/native/extension.md) for A.X-K2 and
dots3-note-prev. Retain each new run's own measured stages and selector events.

The [input guide](prefill/) describes the audited files consumed by the
[SRAM-CIM comparison](../e07-design-space/README.md#selected-512-ki-comparison).
Keep the raw observations and the [run record](../../run-record.md) in the main checkout.
