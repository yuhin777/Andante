# OpenBPU4 V2 command tests

Run `JOBS=4 test/openbpu4_v2/isa/run.sh all` from the checkout with Verilator
and Make. Set `OB4_BUILD` to separate build directories. For the SIMT cases
use a prepared `VortexFPU.sv` or set `VORTEX_SOURCE` to the Vortex checkout
used by `integration/openbpu4/baseline/prepare-fpu.sh`.

| Target | DUT | Configuration |
| --- | --- | --- |
| `barrier` | Barrier unit | All 16 slots and simultaneous returns |
| `router` | Command router | K32, direct layouts, vector commands and Folded |
| `disabled` | Command router | Folded only |
| `simt` | SIMT core with scalar FPU | Vector commands and Folded |
| `simt-disabled` | SIMT core with scalar FPU | Base instruction set |

The SIMT harness presents all 1,024 CUSTOM-2 function pairs to the instruction
decoder before it reduces funct7 to two bits. It checks shuffle execution,
router requests and illegal encodings. A command peer controls acceptance,
reply and wake independently. Cases exercise a retained slot at END_WARP
and a pre-CTA jump to DonePc, parked flag publication, CSR visibility and
simultaneous scalar division and vector flag writes. A separate case
exercises an unrelated X write, a held command across pause, cancellation
and restart.

The router harness supplies registered command descriptors. It checks all
format, width and layout combinations, reserved fields, end boundaries,
source validity, mask and uniformity violations and register packing.
A vector peer publishes slot ownership and completion. The bench drives
mask rejection under contention, conflicts with active MMA and window
operations, a blocked read whose
validity changes during PACK, disjoint writes and held replies. Intermediate
fences and waits must leave live slots available for UPDATE. Competing
barriers, blocked probes and wraparound arbitration check that an early
payload cannot authorize a side effect.

The barrier harness checks pre-debit overflow, phase visibility and
simultaneous COMMIT, TMA and explicit operations. It drives an ungranted
request to verify that ordinary returns still advance without credit.

The peers model the opposite side of each interface. Use the tensor,
direct and vector tests for real data movement, bank acknowledgements
and arithmetic. Paired E12 replay exercises the connected kernel path.
