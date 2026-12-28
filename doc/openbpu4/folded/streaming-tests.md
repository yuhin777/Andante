# Streaming Indexer verification

Use the [component guide](../../../openbpu4/test/README.md) for tool
requirements and the full processor checks. Run from the checkout root.

## Arithmetic

```sh
python3.11 -B -m unittest discover -s openbpu4/test/folded
python3.11 -B openbpu4/test/folded/score/quad.py "$(mktemp -d)/quad"
```

The [CPU reference](../../../openbpu4/test/folded/mxfp4_contract.py)
models grouped MXFP4, signed partial alignment, weighted ReLU, rank
order, ties, padding and logical visits for all seven workloads. Check
cancellation within an active group, both low and high saturation,
signed zero, the last eligible key and a tie at the cutoff. The second
command runs the production D32 slice with Icarus Verilog. It checks
query reads, partial sums, activity and cancellation.

## Executable RTL coverage

```sh
export OB4_BUILD="$(mktemp -d)" JOBS=4
openbpu4/tools/prepare-fpu.sh
openbpu4/test/folded/control/run.sh all
openbpu4/test/folded/score/run.sh
openbpu4/test/streaming/run.sh all
openbpu4/test/folded/system/run.sh
```

- [Control](../../../openbpu4/test/folded/control/) checks admission,
  descriptor fields, row counts and fault handling.
- [Score](../../../openbpu4/test/folded/score/) compares each active
  D128 issue, low and high K64 result, ordered FP32 epilogue and rank.
  Include H32 and H64, skipped phases, masked tails and a live weight
  fault coincident with finite dot overflow.
- [Streaming](../../../openbpu4/test/streaming/README.md) checks Fetch,
  selection and the integrated engine. It compares ranks and IDs with
  the SM120 model and checks timing against the OpenBPU4 schedule.
  The optional long-context driver exercises up to 65,536 groups.
- [System](../../../openbpu4/test/folded/system/) checks both XRT
  hierarchies and launch behavior. Use the [simulation guide](../../../openbpu4/sim/README.md)
  for end-to-end kernel inputs, counters and completion checks.

## Internal implementation checks

Track every grant through its matching response. A stall must preserve the
offered tag. A key bank can be reused on the edge after the last high K
return. Preserve all outstanding arithmetic owners through a group change.
An older fault can coincide with a younger issue. Compare raw coordinates
before cancellation and restart only after the external drain.

Check the two-entry rank FIFO at the minimum phase spacing. Verify both
half-word enables on each synchronous heap bank, output hold on writes,
the last replacement before publication, direct rows and blocked
output. Check the final write response even when it arrives out of order.
The [schedule](../streaming.md) specifies the first legal edge at each
boundary. A local fence cannot publish a list to another core.

Run `python3.11 -B -m unittest discover -s openbpu4/asic` for binding and
catalog checks. [ASIC staging](../../../openbpu4/asic/README.md) and
logic simulation establish separate properties. Timing, power and
board performance require their own evidence for the same build.
