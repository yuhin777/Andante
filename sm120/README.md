# Andante on SM120

The [DSA sources](kernels/dsa/) provide index operands and sparse MLA consumers. The [CSA kernels](kernels/csa/) cover operand preparation, packed scoring, slot mapping and sparse attention. The [SRAM-CIM prefill model](model/) combines prepared-input layout and attention service times, ordered score replay and a batch-wide readiness barrier. The dedicated indexer publishes ordered IDs to native mapping and attention. Its [C++17 scheduler](model/runtime/) models an indexer on every SM. See the [architecture](../doc/sm120/) and [workload contracts](../doc/workloads.md).

The [V10 heap scheduler](model/heap.md#request-scheduling) remains the default.
Use [V11 Ports](model/v11/README.md) for shared L2 replay and joint link pressure.
The [model guide](model/README.md#choose-a-model) maps previous service
protocols to their experiment drivers.

## Standalone checks

From the checkout root, use Python 3.10+, Make and a C++17 compiler. The model and its [tests](test/) run on a CPU with only the `sm120/` tree.

```sh
make -C sm120/model/runtime -j2 test
make -C sm120/model/v11 -j2 test
python3 -B -m unittest discover -s sm120/test -t .
python3 -B -m unittest discover -s sm120/model/tests
```

## Replaying experiments

[E4](../experiments/level2-sm120/e4-operator/README.md) measures the
ready-input Native batch and separate service probes on the RTX 5090.
[E5](../experiments/level2-sm120/e5-projection/README.md) compares
projected Andante Serial and Andante Async against the same prepared
sparse interval through the last output. Preparation-inclusive records
and steady throughput remain separate controls.

The following commands check the earlier model tools.

```sh
sel=experiments/level2-sm120/e07-design-space/sram-cim
PYTHONPATH=. python3 -B "$sel/compare.py" --help
PYTHONPATH=.:experiments/level2-sm120/e05-operator/prefill/native python3 -B -m unittest discover -s "$sel"
```

Keep measurements, replay inputs and results in local [run archives](../experiments/run-record.md).
