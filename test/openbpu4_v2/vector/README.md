# V2 TMEM vector checks

From the checkout root, run the integer oracle witnesses or the standalone
eight-lane RTL driver. The optional sweep adds synthetic TMEM contention.

```sh
python3 -B test/openbpu4_v2/vector/oracle.py
JOBS=4 test/openbpu4_v2/vector/run.sh
JOBS=4 test/openbpu4_v2/vector/run.sh --sweep
```

The driver requires Python 3, Verilator, Make and a C++17 compiler on a
little-endian host. Set `OB4_BUILD` to select the build directory. The
[baseline preparation script](../../../integration/openbpu4/baseline/prepare-fpu.sh)
accepts `VORTEX_SOURCE` for the pinned arithmetic dependency. The generated
fixture and the executable stay under the build directory.

## Arithmetic and ownership

The [integer oracle](oracle.py) forms exact products in units of 2⁻²⁹⁸ and
adds the binary32 prior in those units before fused rounding. It checks
every launch's eight results and exception flags, every running maximum,
both rounded steps in UPDATE, the packed word order and the final accrued
flags. Narrowing tests tininess after rounding at the target precision with
unbounded exponent. Directed cases include all E4M3 midpoints and adjacent
binary32 values, BF16 half-ULP ties across all exponent fields, every
UE8M0 code, signed zeros, NaNs, infinities, saturation and cancellation.

The [bank driver](vector.cpp) checks each accepted address, cell mask,
ordinal, bank and value. It retains a guarded TMEM image, returns SMEM
lines at grant + 1, TMEM reads at grant + 2 and write acknowledgements at
grant + 3. It injects denied requests, split grants, a continuous 64-clock
write denial and stale tags outside reserved responses. It checks both
retained coefficient slots across unrelated commands, interrupts operations
by reset and clears CTA state. Each coefficient release and command
completion must coincide with its final acknowledgement. Reuse is legal
on the next rising edge.

## Contention sweep

For each scratch and numerator pairing, exercise all seven ordinary
groups at all 512 phase offsets. Also exercise UPDATE of group 6 at all
128 offsets against rotary traffic. Each trial first runs a matching PACK
to completion. The input memory for each command is independently
initialized. Retained coefficients and ownership carry across commands.

Let clock zero be the first UPDATE read offer and `k` be clock plus phase.
At `k mod 128 = 0` reserve both read bank sets for A. Reserve bank set
`(floor(k / 16) XOR G) mod 2` for C at `k mod 16 = 3` and D at
`k mod 16 = 7`. Ordinary traffic uses the scratch group for G and reserves
C only in the second half of the 512-clock period. Rotary traffic uses
the numerator group and always reserves C at its designated offsets.
Require actual denied grants for each resource. Print the earliest and
latest legal reuse clock and the count within the 160-clock scheduling
target. Only the vector command and synthetic service are timed.

The router owns descriptor rejection, interval arbitration and validity
publication. Core tests must separately check command parking, wake and
writeback, scalar exception flag merging, faults and CTA drain. This
standalone driver makes no claim about cluster service or replay timing.

To check the integrated completion rule, run
`FIXED_TMEM_ACK=1 bash test/openbpu4_v2/vector/run.sh`. Grant stalls,
split writes and stale responses remain enabled. Simulation also checks
the tagged implementation on every active edge. Use the default command
to test the tagged implementation directly.

Run `bash test/openbpu4_v2/cancel/vector.sh` for the production Tensor
and fixed TMEM. The test checks reset at a read, a write and several
points around the last acknowledgement. It then restarts with different
data and checks payload, ownership and map publication.
