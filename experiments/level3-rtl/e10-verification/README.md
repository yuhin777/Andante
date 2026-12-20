# Internal check · Functional verification

Archive ID **E10** belongs to the earlier numbering. See the [ID map](../../archive-ids.md).

Part of the [implementation and verification workflow](../../../doc/openbpu4/folded/verification.md#internal-implementation-checks).

**Functional suites.** Use the [folded RTL benches](../../../doc/openbpu4/folded/verification.md#executable-rtl-coverage) for native K64, grouped score service, exact selection, DMA, admission, L2 and XRT. The [paired CSA replay](../e6-verilator/README.md) records complete launch and stage intervals separately.

Keep representative workloads, suite selections, and correctness reports here. Add reusable module benches and kernel replay checks to the existing [verification tree](../../../openbpu4/test/components.md).

Record input and reference revisions, selection rules, output tolerances, and the first failing event or the checks passed. Identify which design/shape pairs are ready for E6 timing.

## CSA selection and mapping oracle

Run the following host check with Python 3 and NumPy on the archived `csa-sm120-20261129T082233Z` fixture. Keep `h128k.inputs/` beside its `h128k.jsonl`. The checker reads the raw Q, Keys, scales and weights, recomputes causal Top-512 with the larger logical ID winning ties, and checks the ascending IDs, compressed physical slots and separate local-window slots for all 128 rows. This checks fixture values and mappings. E6 separately validates final BF16 attention outputs on the timed implementation. [Reference checker](check_csa_capture.py)

```sh
python3 experiments/level3-rtl/e10-verification/check_csa_capture.py /path/to/h128k.jsonl
```

The capture's factors are one or two and its weights are signed multiples of one half with magnitude at most one. Twice each decoded coordinate is an integer of magnitude at most 24. In eighths of a score unit even the largest possible absolute sum, 64 × 2 × 128 × 24² = 9,437,184, fits exactly in binary32. This makes the fixture suitable for an exact cross-check.

A two-candidate example shows why the reduction order matters outside this fixture. Give ID 0 zero dots and ID 1 positive dots 3 and 1 on heads 0 and 1, with all other dots zero. Use weights 1 + 2⁻²³ and −(3 + 2⁻²¹). Rounding both products separately in binary32 gives a zero tie, so the larger ID ranks first. The [OpenBPU4 revision 1 schedule](https://github.com/yuhin777/Andante/blob/e5f871d/doc/andante-openbpu4/revision-1.md#directly-reducing-result-windows) fuses the first multiply with the second product. ID 1 then scores −2⁻²³ and ID 0 ranks first.
