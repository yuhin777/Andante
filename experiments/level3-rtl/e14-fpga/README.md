# E14. U250 board comparison

Build and qualify both images with the [production U250 flow](../../../openbpu4/fpga/README.md).
Use Native G (spread) and Andante K (balance) on the same reserved card
with a 40 MHz CU, two cores, one memory port and the same DDR bank. Retain
the locked-shell comparison, actual propagated clocks, setup and hold,
routing, CDC review, resource reports, XCLBIN identity and XRT versions.
Use the [paired diagnostic](../../../openbpu4/fpga/README.md#prepare-the-host-and-input)
to check transport and drain before collecting performance data.

## Evidence

1. Follow the [full-head protocol](stream/README.md) for three correctness
   shapes and seven profiles at three long contexts. Freeze one fixture
   and one host executable per shape for both arms. Use the same Main
   bytes and compare the complete readback to each arm's oracle.
2. Use only uninterrupted six-request runs for the interior rate. Keep
   all completion intervals, fill, drain, finite time, device cycles and
   host transfers. Compare observed board times separately from the
   [controlled simulator service](../e12-kernel-performance/stream/).
3. Preserve failures and raw evidence in `results/<run-id>/` with a
   [run record](../../run-record.md). A passing fixture check, OOC timing
   estimate or post-route timing report alone cannot qualify a board run.

The [release archive](../../../doc/openbpu4/releases.md) preserves the
former placement scripts, backup frequency configuration and historical
host patch. They are unnecessary for the production build. Treat earlier
layout diagnostics and unsuccessful routes as historical evidence only.
