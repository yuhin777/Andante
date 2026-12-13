# E6. SRAM-CIM timing controls

Use the [E7 schedule](../e07-design-space/README.md#request-throughput) at matching
profile, length, offset, clock and concurrency. Compare nominal completion time
with serialized execution and with preparation outside the overlap window.
Use the [Top-k controls](../../../doc/andante-sm120/sram-cim-ppa.md#top-k-controls)
to vary merge timing while holding group admissions fixed. Report each paired ratio
separately from speedup over the [measured RTX 5090](../e05-operator/).
