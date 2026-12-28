# OpenBPU4 verification

Run the [test suites](../../../openbpu4/test/README.md) that accompany
the checkout being evaluated. The [hardware manifest](../../../openbpu4/rtl/files.f)
and its tests identify the implementation. Use the original revision when
checking a historical trace.

## Arithmetic

Compare the [grouped arithmetic reference](../../../openbpu4/test/folded/mxfp4_contract.py)
with the two ordered K64 operations per D128 score. Check cancellation,
low and high overflow, weighted ReLU, rank ties and padding. Preserve the
exponent of a nonzero group even when its partial sum cancels. Check
ordered IDs before using an attention result to diagnose selection.

## Retained-key D32 regression

From the checkout root with Icarus Verilog and Python 3.11, run

```sh
python3.11 -B -m unittest discover -s openbpu4/test/folded
python3.11 -B openbpu4/test/folded/score/quad.py "$(mktemp -d)/quad"
```

Check address selection, query reuse, signed products and activity on
each D32 slice. The slice test does not establish full-engine timing.

## Executable RTL coverage

Use the [processor checks](../../../openbpu4/test/README.md) for controller,
score, selection, read and write stalls, reset, cancellation and launch
completion. Test both Native and Andante hierarchies. Compare each grant
with the associated response and check the first legal reuse edge. Wait
for the final write response before considering a list visible.

## Internal implementation checks

Use the [simulator](../../../openbpu4/sim/README.md) for command and memory
checks and [ASIC staging](../../../openbpu4/asic/README.md) for SRAM
overlays. Record checks separately from E6 timing, E7 cost estimates and
E8 board runs. Earlier integration and subsystem tests are indexed in
[the archive map](../../../experiments/archive-ids.md).
