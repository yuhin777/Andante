# E9. Baseline and Andante RTL integration

Use this directory for integration experiment configurations, kernel drivers, and build instructions. Put synthesizable modules in [rtl/](../../../rtl/) and link any Vortex integration sources from the run record. The [Virgo reproduction](../../virgo-repro/README.md) provides platform context.

Identify the integration revision, enabled resources, software interface, and one transaction traced from issue to visible result for each design.

For Vortex, use the [Tensor Core proposal](../../../doc/vortex_blackwell/proposal.md) to check overlap between fetch, dot issue, and writeback on native 8×4 slices. The [supported instructions](../../../doc/vortex_blackwell/supported_instructions.md) define the software interface.
