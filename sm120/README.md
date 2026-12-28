# Andante on SM120

[V11 Ports](model/README.md#run-the-model) projects the time from prepared
sparse inputs to the last native reader of a finite batch. The
[shared heap](model/heap.md#request-scheduling) handles selection and
publication. The [C++17 engine](model/v11/README.md) schedules indexing
and native mapping plus attention against shared L2 and DRAM service.
See the [architecture](../doc/sm120/) and [workload contracts](../doc/workloads.md).

## Standalone checks

The model and tests run on CPU with Python 3.11+, NumPy, Make and C++17.
From the checkout root, run the following commands. The additional
[archive checks](model/v11/README.md#regression-and-provenance) need the
original local measurements.

```sh
make -C sm120/model/v11 -j2 test
python3 -B -m unittest discover -s sm120/test -t .
python3 -B -m unittest discover -s sm120/model/tests
```

## GPU measurements and projection

The [DSA kernels](kernels/dsa/) supply index operands and sparse MLA
consumers. The [CSA kernels](kernels/csa/) cover preparation, packed
scoring, slot mapping and attention.

- [E4](../experiments/level2-sm120/e4-operator/README.md) measures Native
  batches and service inputs on the RTX 5090.
- [E5](../experiments/level2-sm120/e5-projection/README.md) compares
  simulated Serial and Async against matching prepared Native batches.
- [E9](../experiments/level4-serving/e9-serving/README.md) uses the same
  engine with measured GPU components and request-specific KV layouts.

Keep measurements and replay inputs in [local run archives](../experiments/run-record.md).
Use the [original revision](model/README.md#historical-reproduction)
for each earlier projection.
