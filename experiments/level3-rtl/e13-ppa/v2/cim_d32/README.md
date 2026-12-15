# Folded D32 SRAM experiments

Use these independent experiments to compare digital logic near an ordinary Q array against computation embedded in the read port. The comparison starts from a single 128 × 128-bit bank driving a 32-lane MXFP4 dot product. Four such banks feed the existing ordered D128 score path. No production module is replaced.

1. [Workload contract and frozen operand reconstruction](workload/README.md) checks arithmetic, ownership, masks, activity and possible reuse schedules from the archived C12 fixtures.
2. [Arithmetic and timing](digital/README.md) tests bit-exact factored, selected and partial-product paths with and without a redundant copy of the key. Retain both unsigned-zero and negative-zero cases.
3. [Gate activity](digital/power/README.md) checks mapped gates at fixed throughput. Use the same observed states for both interface choices.
4. [Read ports and latches](spice/README.md) tests full-swing conventional and isolated reads, lane gating, read-stack logic, charge sharing, restoration and receiver loading. Match histories before combining with the digital evidence.
5. [Fused arithmetic cuts](fused/README.md) vary the first register boundary, product generation and sign correction at equal latency.
6. [Single and multiple K contexts](reuse/README.md) compare the required selection, storage and FP contexts. The [matched scorer](reuse/integrated.md) repeats the reduction comparison through key loading and drain.
7. [Matched reads and layout](mat/README.md) vary depth, held responses, pin placement, transition time and wire loads. Keep shared digital improvements available to every implementation.

A seven-wire partial-product interface does not imply a custom bitcell. Ordinary read lines followed by static logic can return the same bits. Compare the custom port with that implementation first, then against the smaller four-wire control using its own mapped backend. Check the footprint and power of all displaced and added hardware once. Neither placement nor K reuse is exclusive to in-memory computing.

Keep every run's original inputs, commands, checksums and reports under the main checkout's ignored E13 results. Use the same base, memory service opportunities, data, key order, scale checks and accumulation rules across controls. Do not infer full-system efficiency from the arithmetic kernel or a switched column.

## Single-key compute macro

The [macro](macro/README.md) assembles a 1RW array, a retained K word and paired exact D16 sums. Use the quad register cut by default. Compare the same arithmetic optimizations on both sides of the physical boundary. The [column](column/README.md) and [row selection](decoder/README.md) tests characterize full-depth read, write, restoration and local controls. The [activity](glitch/README.md) and [physical](physical/README.md) tests check that the power result survives nonzero propagation time, clock distribution and extracted signal routing. These are standalone experiments. Production C12 and its numerical and service contracts are unchanged.
