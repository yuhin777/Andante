# Andante

Andante studies sparse-attention indexing on two platforms. [OpenBPU4](doc/openbpu4/v2/README.md) is a programmable RTL processor. [SM120](doc/andante-sm120/README.md) models a GPU implementation. Both use the [workload definitions](doc/workloads.md).

## OpenBPU4

[Build the two images](integration/openbpu4/baseline/README.md) · [Shared ISA](doc/openbpu4/supported_instructions.md) · [Folded Indexer](doc/andante-openbpu4/README.md) · [Verification](test/openbpu4_v2/README.md)

Native uses the shared tensor lanes and software selection. Andante enables one two-row Folded Indexer per core with `ENABLE_FOLD=1`. Each D32 bank retains one K word and registers four-product sums before exact D16 reductions. Both arms execute the same Main program for a given profile.

From the repository root with Python 3.11, libm and Icarus Verilog, use a fresh directory for the slice check.

```sh
python3.11 -B -m unittest discover -s test/openbpu4_andante -p 'test_*.py'
python3.11 -B test/openbpu4_andante/score/quad.py build/quad
```

## Research and releases

Start with [E12 replay](experiments/level3-rtl/e12-kernel-performance/README.md), the [experiment index](experiments/README.md) and the [run record](experiments/run-record.md). Preserve generated artifacts and measurements in the originating local results tree. Use [annotated tags](doc/openbpu4/releases.md) for prior implementations and their original reproduction procedures.
