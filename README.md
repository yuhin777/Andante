# Andante

Andante studies sparse-attention indexing on a programmable processor and a GPU. Start with the [workloads and numerical contract](doc/workloads.md). Each platform contains the source and tests needed for its own build.

| Platform | Engineering entry points | Architecture |
| --- | --- | --- |
| [OpenBPU4](openbpu4/README.md) | [RTL](openbpu4/rtl/README.md) · [RV64 kernels](openbpu4/kernels/README.md) · [Simulation](openbpu4/sim/README.md) · [ASIC](openbpu4/asic/README.md) · [FPGA](openbpu4/fpga/README.md) · [Tests](openbpu4/test/README.md) | [Processor](doc/openbpu4/README.md) · [Streaming Indexer](doc/openbpu4/streaming.md) |
| [SM120](sm120/README.md) | [V11 Ports](sm120/model/README.md#run-the-model) · [Shared heap](sm120/model/heap.md#request-scheduling) · [CUDA kernels](sm120/kernels/csa/README.md) · [Tests](sm120/test/) | [Model and programming interface](doc/sm120/README.md) |

[Baseline and Andante](experiments/README.md#hardware-configuration) share a two-core OpenBPU4 processor, synchronous L2, peak FP4 capacity and Main Attention code. Baseline computes the index in software. Andante adds a two-row [Digital SRAM-CIM Indexer](doc/openbpu4/streaming.md) per core. It shares the two K64 lanes, reuses a query read for two adjacent keys and streams scores into exact Top-K selection. Each kernel schedules the work for its own architecture.

## Reproduce a comparison

Use [Prepared-input Sparse Attention Batch Speedup](experiments/README.md#prepared-input-sparse-attention-batch-speedup)
for both platforms. Time from all requests ready through the last safe
attention output. Native and Andante Serial each finish a request
before indexing the next. Andante Async overlaps independent requests.
Also compare Async with the fastest eligible Native schedule. Keep
preparation-inclusive deployment and steady-state experiments separate.

| Question | Start here | Evidence boundary |
| --- | --- | --- |
| Where does indexing time go? | [E1–E3 · RTX 5090](experiments/level1-rtx5090/README.md) | Measure scoring, exact selection and asynchronous query groups. |
| How does SM120 compare? | [E4 · RTX 5090](experiments/level2-sm120/e4-operator/README.md) and [E5 · SM120](experiments/level2-sm120/e5-projection/README.md) | Distinguish measured GPU service from projections. |
| How fast is the sparse attention kernel? | [E6 · Verilator](experiments/level3-rtl/e6-verilator/README.md) | Compare finite batch cycles at matched memory service. Diagnose interior throughput separately. |
| What does the hardware cost? | [E7 · ASIC PPA](experiments/level3-rtl/e7-asic/README.md) | Check cluster area and timing. Estimate power with matching gate activity. |
| How does it run on U250? | [E8 · FPGA](experiments/level3-rtl/e8-fpga/README.md) | Check routed resources and timing, then measure the same images on a reserved card. |
| How sensitive is serving latency? | [E9 · Serving](experiments/level4-serving/e9-serving/README.md) | Replay matched sparse schedules under fixed placement. Keep the earlier multiplier sensitivity separate. |

## First CPU checks

Run from the checkout root with Python 3.11, Make and a C++17 compiler. The last command also requires Icarus Verilog and a fresh output directory.

```sh
python3.11 -B tools/check-layout.py
python3.11 -B -m unittest discover -s openbpu4/asic
python3.11 -B -m unittest discover -s sm120/test -t .
make -C sm120/model/runtime -j2 test
python3.11 -B -m unittest discover -s sm120/model/tests
python3.11 -B -m unittest discover -s openbpu4/test/folded
python3.11 -B openbpu4/test/folded/score/quad.py build/quad
```

Use the [streaming tests](openbpu4/test/streaming/README.md) for the shared heap, fetch and complete engine.

Next, [assemble the RV64 programs](openbpu4/kernels/README.md) and [build the Verilator pair](openbpu4/sim/README.md), or [prepare the SM120 kernels](sm120/kernels/csa/README.md). Each platform guide lists its toolchain and external inputs. Neither platform needs a paper experiment checkout for these builds.

## Experiments and source history

The [experiment index](experiments/README.md) covers workload measurements, throughput projections, hardware comparisons and serving sensitivity. Use the [run record](experiments/run-record.md) to record inputs and service conditions. Preserve local results under `experiments/<level>/<experiment-id>/results/<run-id>/`. See [tools](tools/README.md) for independent checks and calibration utilities.

Use `main` for the current implementation. The [release index](doc/openbpu4/releases.md) identifies annotated tags, exact commits and reproduction procedures for older source trees. Follow paths in the matching checkout when replaying an archived run. The [archive ID map](experiments/archive-ids.md) connects current experiments to earlier runs. A run record establishes which workload, binary and measurement window support a claim.
