# Cross-K acceptance on the RTX 5080

The integrated replay must run the legacy program and the cross-K program through
the same NutCore binary and instruction port. The cross-K program enters one CTA,
writes two distinct K=16 BF16 panel pairs into the scratchpad and uses D at column
zero for all launches. Its 48 warp stores cover the four nonoverlapping ranges.

For row `r`, column `c` and depth index `k`, the first A value is
`(128+r+2*k)/128`. The first B value is `(128+k+(c if k<2 else 0))/64`
with the sign reversed for `k=1`. The second A adds 8/128 and the second B
doubles the first B. The oracle sums the 16 products for each panel. These
dyadic products and their sums fit exactly in FP32. Each panel contributes
at every coordinate, and the negative term helps distinguish swapped columns.

1. Launch the first pair with a zero accumulator, then WAIT. Launch the second
   pair with bit 31 of the B operand set, then WAIT. Each of the 64 column reads
   and each dependent register copy must return the exact FP32 sum of both
   matrix products across all 32 lanes.
2. With that sum still in D, launch the second pair again with bit 31 clear.
   WAIT and check all 2,048 results and their dependent copies against the
   second product alone.
3. Require one request and retirement per custom instruction, successful status
   in all lanes, one backend completion per launch and a drained CTA at END.

The integrated command in the [host integration guide](../../integration/openbpu4/README.md)
runs both programs. The cross-K image, PC/event map and trace are under
`cross-k/` in that command's build directory.
