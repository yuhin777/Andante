# Andante

Andante studies sparse-attention indexing on a programmable processor and a GPU. Start with the [workloads and numerical contract](doc/workloads.md). Each platform contains the source and tests needed for its own build.

| Platform | Engineering entry points | Architecture |
| --- | --- | --- |
| [OpenBPU4](openbpu4/README.md) | [RTL](openbpu4/rtl/README.md) · [RV64 kernels](openbpu4/kernels/README.md) · [Simulation](openbpu4/sim/README.md) · [ASIC](openbpu4/asic/README.md) · [FPGA](openbpu4/fpga/README.md) · [Tests](openbpu4/test/README.md) | [Processor](doc/openbpu4/README.md) · [Folded Indexer](doc/openbpu4/folded/README.md) |
| [SM120](sm120/README.md) | [Performance model](sm120/model/README.md) · [CUDA kernels](sm120/kernels/csa/README.md) · [Tests](sm120/test/) | [Model and programming interface](doc/sm120/README.md) |

OpenBPU4 uses the same base processor and Main Attention program for both configurations. Native selects in software. Andante enables one two-row Folded Indexer per core with `ENABLE_FOLD=1`. Both builds [arbitrate before one synchronous L2 Tag read](doc/openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#admission-and-synchronous-lookup). In Andante at `DOT_P=2`, the [Digital SRAM-CIM FP4 Scorer](doc/openbpu4/folded/proposal.md#digital-sram-cim-fp4-scorer) shares the two native K64 lanes. Each of its four D32 banks selects native operands or a resident Q and retained K. The [Digital SRAM-CIM Top-K Selector](doc/openbpu4/folded/proposal.md#digital-sram-cim-top-k-selector) keeps each rank and ID in one 51-bit word and filters candidates at the bank outputs. Simulation, ASIC and FPGA use a common functional RTL manifest.

## First CPU checks

Run from the checkout root with Python 3.11, Make and a C++17 compiler. The last command also requires Icarus Verilog and a fresh output directory.

```sh
python3.11 -B tools/check-layout.py
python3.11 -B -m unittest discover -s openbpu4/asic
python3.11 -B -m unittest discover -s sm120/test -t .
make -C sm120/model/runtime -j2 test
python3.11 -B -m unittest discover -s openbpu4/test/folded
python3.11 -B openbpu4/test/folded/score/quad.py build/quad
```

Next, [assemble the RV64 programs](openbpu4/kernels/README.md) and [build the Verilator pair](openbpu4/sim/README.md), or [prepare the SM120 kernels](sm120/kernels/csa/README.md). Each platform guide lists its toolchain and external inputs. Neither platform needs a paper experiment checkout for these builds.

## Reproduce a comparison

| Question | Start here | Evidence boundary |
| --- | --- | --- |
| Do the same programs and numerical results match? | [RTL checks](openbpu4/rtl/README.md) and [paired replay](openbpu4/sim/README.md) | Use the dual-core attention profile, a shared Main and identical prepared inputs. |
| How fast are independent requests? | [E12 streams](experiments/level3-rtl/e12-kernel-performance/stream/) | Record simulated memory service, fill, drain and completion intervals. |
| What does the hardware cost? | [ASIC flow](openbpu4/asic/README.md) and [E13](experiments/level3-rtl/e13-ppa/README.md) | Separate synthesis, timing screens, activity models and physical evidence. |
| How does it run on U250? | [Device and XRT](openbpu4/fpga/README.md) and [E14](experiments/level3-rtl/e14-fpga/) | `openbpu4/fpga/u250/build.sh` builds Native G and Andante B at 40 MHz. Board execution is separate. |
| How does SM120 compare? | [Operator calibration](experiments/level2-sm120/e05-operator/) and [request model](experiments/level2-sm120/e07-design-space/) | Distinguish measured GPU service from projections. |

## Experiments and source history

The [experiment index](experiments/README.md) groups calibration, ablations, workload replay and serving studies. Use the [run record](experiments/run-record.md) to record inputs and service conditions. Preserve local results under `experiments/<level>/<experiment-id>/results/<run-id>/`. See [tools](tools/README.md) for independent checks and calibration utilities.

Use `main` for the current implementation. The [release index](doc/openbpu4/releases.md) identifies annotated tags, exact commits and reproduction procedures for older source trees. Follow paths in the matching checkout when replaying an archived run.
