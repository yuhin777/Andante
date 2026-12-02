# E9. Baseline and Andante RTL integration

Use this directory for integration experiment configurations, kernel drivers, and build instructions. Put synthesizable modules in [rtl/](../../../rtl/) and link any Vortex integration sources from the run record. The [Virgo reproduction](../../virgo-repro/README.md) provides platform context.

Identify the integration revision, enabled resources, software interface, and one transaction traced from issue to visible result for each design.

The [single-command Vortex MMA pipeline specification](../../../doc/rtl_specs/tensor_core/vortex_blackwell_mma_pipeline.md) defines the overlap witness and acceptance tests for native 8×4 slices.
