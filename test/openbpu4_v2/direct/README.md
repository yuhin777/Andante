# Direct B fetch

Run `JOBS=4 test/openbpu4_v2/direct/run.sh` from the checkout with Verilator,
a C++17 compiler and Make. Set `OB4_BUILD` for a separate build directory.
The standalone test needs the OpenBPU4 package, the direct fetch module and
this directory.

The driver supplies admitted descriptors and a read-only 64 KiB SMEM image.
It reconstructs each logical B column from byte addresses before comparing
every offered slice, including every denied copy. It checks all 65,536
E4M3 and UE8M0 byte pairs against an exact binary64 product with a single
round to BF16. It also checks the unscaled comparison layout, raw K32 and
both BF16 orientations, including legal rows ending at byte 65,535.

A read grant at g always returns at g+1. Unsolicited stale responses on idle
edges must be ignored. The fixed-latency contract forbids replacing a
reserved response with a stale one. Each grant carries
`{record,1'b1,generation,1'b1}`. The collector retains its command until
the final word lands. It can hold the next descriptor while both stripes
await copies. A record and its generation must remain live through the
last copy.

The test checks two-stripe capacity and release, simultaneous final copy
and fill of different stripes, repeated record reuse, reset and clear
with outstanding work, denied reads and prolonged copy stalls. Grant
ordering and the first legal copy edge are checked separately from the
data. Descriptor legality, the two B slots, the dot array and final D
acknowledgements require the router and tensor regressions.
