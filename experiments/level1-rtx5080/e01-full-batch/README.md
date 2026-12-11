# E1. Full-batch software baseline profiling

Place the full-batch CUDA profiling driver, workload configuration, and timeline analysis here. Use the [workload definitions](../../../doc/andante-sm120/workloads.md) to identify the kernel and its actual sparse path.

Record the input and cached context lengths, batch size, precision, selected kernel, and elapsed time from query/KV preparation to final output. Export stage intervals with overlap preserved. Reserve labeled shapes for [E4 validation](../../level2-sm120/e04-validation/README.md).
