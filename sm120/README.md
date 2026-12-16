# Andante on SM120

The [DSA sources](kernels/dsa/) provide index operands and sparse MLA consumers. The [CSA kernels](kernels/csa/) cover operand preparation, packed scoring, slot mapping and sparse attention. The [SRAM-CIM prefill model](model/) combines measured native preparation and attention times, ordered score replay and one completion event per request. Its [C++17 scheduler](model/runtime/) models an indexer on every SM. See the [architecture](../doc/sm120/) and [workload contracts](../doc/workloads.md).

## Standalone checks

From the checkout root, use Python 3.10+, Make and a C++17 compiler. The model and its [tests](test/) run on a CPU with only the `sm120/` tree.

```sh
make -C sm120/model/runtime -j2 test
python3 -B -m unittest discover -s sm120/test -t .
```

## Replaying experiments

The [E5 operator experiment](../experiments/level2-sm120/e05-operator/) supplies native measurements. Start with the [512 Ki comparison](../experiments/level2-sm120/e07-design-space/README.md#selected-512-ki-comparison) for DeepSeek CSA, ERNIE and Kimi at B=8. The same scheduler supports the [five-profile study](../experiments/level2-sm120/e07-design-space/README.md#request-throughput) and the [seven-profile extension](../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md).

```sh
sel=experiments/level2-sm120/e07-design-space/sram-cim
PYTHONPATH=. python3 -B "$sel/compare.py" --help
PYTHONPATH=.:experiments/level2-sm120/e05-operator/prefill/native python3 -B -m unittest discover -s "$sel"
```

Keep measurements, replay inputs and results in local [run archives](../experiments/run-record.md).
