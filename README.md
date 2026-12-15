# Andante

Andante studies sparse-attention indexing on a programmable processor and a GPU. Start with the [workloads and numerical contract](doc/workloads.md). Each platform contains the source and tests needed for its own build.

| Platform | Engineering entry points | Architecture |
| --- | --- | --- |
| [OpenBPU4](openbpu4/README.md) | [RTL](openbpu4/rtl/README.md) · [RV64 kernels](openbpu4/kernels/README.md) · [Simulation](openbpu4/sim/README.md) · [ASIC](openbpu4/asic/README.md) · [FPGA](openbpu4/fpga/README.md) · [Tests](openbpu4/test/README.md) | [Processor](doc/openbpu4/README.md) · [Folded Indexer](doc/openbpu4/folded/README.md) |
| [SM120](sm120/README.md) | [Performance model](sm120/model/README.md) · [CUDA kernels](sm120/kernels/csa/README.md) · [Tests](sm120/test/) | [Model and programming interface](doc/sm120/README.md) |

OpenBPU4 uses the same base processor and Main Attention program for both configurations. Native selects in software. Andante enables one two-row Folded Indexer per core with `ENABLE_FOLD=1`. Each D32 bank retains one K word and registers four-product sums before exact D16 reductions. Simulation, ASIC and FPGA use a common functional RTL manifest.

## First CPU checks

Run from the checkout root with Python 3.11, Make and a C++17 compiler. The last command also requires Icarus Verilog and a fresh output directory.

```sh
python3.11 -B tools/check-layout.py
python3.11 -B -m unittest discover -s sm120/test -t .
make -C sm120/model/runtime -j2 test
python3.11 -B -m unittest discover -s openbpu4/test/folded
python3.11 -B openbpu4/test/folded/score/quad.py build/quad
```

Next, [assemble the RV64 programs](openbpu4/kernels/README.md) and [build the Verilator pair](openbpu4/sim/README.md), or [prepare the SM120 kernels](sm120/kernels/csa/README.md). Each platform guide lists its toolchain and external inputs. Neither platform needs a paper experiment checkout for these builds.

## Experiments and source history

The [experiment index](experiments/README.md) groups calibration, ablations, workload replay and serving studies. Use the [run record](experiments/run-record.md) to record inputs and service conditions. Preserve local results under `experiments/<level>/<experiment-id>/results/<run-id>/`. See [tools](tools/README.md) for independent checks and calibration utilities.

Use `main` for the current implementation. The [release index](doc/openbpu4/releases.md) identifies annotated tags, exact commits and reproduction procedures for older source trees. Follow paths in the matching checkout when replaying an archived run.
