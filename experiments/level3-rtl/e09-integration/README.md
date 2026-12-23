# Internal check · Baseline and Andante RTL integration

Archive ID **E9** belongs to the earlier numbering. See the [ID map](../../archive-ids.md).

Part of the [implementation and verification workflow](../../../doc/openbpu4/folded/verification.md#internal-implementation-checks).

Use this directory for integration experiment configurations, kernel drivers, and build instructions. Put synthesizable modules in [rtl/](../../../openbpu4/rtl/) and link any Vortex integration sources from the run record.

Identify the integration revision, enabled resources, software interface, and one transaction traced from issue to visible result for each design.

For Vortex, use the [Tensor Core proposal](../../../doc/openbpu4/vortex_blackwell/proposal.md) to check overlap between fetch, dot issue, and writeback on native 8×4 slices. The [supported instructions](../../../doc/openbpu4/vortex_blackwell/supported_instructions.md) define the software interface.
