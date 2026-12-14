# Andante-SM120 throughput model

The [SRAM-CIM prefill model](sm120/) compares a measured RTX 5090 pipeline with an indexer on every SM. It combines native preparation and attention times, ordered score replay and one completion event per request.

Start with the [512 Ki comparison](../experiments/level2-sm120/e07-design-space/README.md#selected-512-ki-comparison) for DeepSeek CSA, ERNIE and Kimi at B=8. The same [scheduler](sm120/runtime/) supports the [five-profile study](../experiments/level2-sm120/e07-design-space/README.md#request-throughput) and the [seven-profile extension](../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md).

From the checkout root, use Python 3.10+, Make and a C++17 compiler.

```sh
sel=experiments/level2-sm120/e07-design-space/sram-cim
PYTHONPATH=. python3 -B "$sel/compare.py" --help
make -C model/sm120/runtime -j2 test
python3 -B -m unittest discover -s model/sm120/tests -t .
PYTHONPATH=. python3 -B -m unittest discover -s "$sel"
```

The [E5 operator experiment](../experiments/level2-sm120/e05-operator/) supplies the native measurements. Keep measurements, replay inputs and results in local [run archives](../experiments/run-record.md).
