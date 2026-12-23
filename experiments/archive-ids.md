# Archive IDs and current experiments

Use the [current inventory](README.md#experiment-inventory) for new runs.
An archive ID identifies the numbering in the original checkout. Cite it with
the run ID, source revision and original path. Keep existing files, commands,
digests and result directories in place.

| Current experiment | Archive IDs and original locations | Role today |
| --- | --- | --- |
| E1–E3 | [RTX 5090 E1–E3](level1-rtx5090/README.md) | Same IDs. The older [RTX 5080 controls](level1-rtx5080/) have separate evidence. |
| [E4](level2-sm120/e4-operator/README.md) | [E5 operator](level2-sm120/e05-operator/) and [E4 inputs](level2-sm120/e04-validation/) | Operator measurements and their calibration inputs. Hardware probes and instruction validation support reproduction. |
| [E5](level2-sm120/e5-projection/README.md) | [E7 projection](level2-sm120/e07-design-space/), [E4 model validation](level2-sm120/e04-validation/), [E6 controls](level2-sm120/e06-ablations/) and [E8 sensitivity](level2-sm120/e08-sensitivity/) | One projection replay supplies the native error, overlap and traffic controls. The old E6 and E8 directories contain protocols only. |
| [E6](level3-rtl/e6-verilator/README.md) | [E12](level3-rtl/e12-kernel-performance/) | Verilator kernel streams |
| [E7](level3-rtl/e7-asic/README.md) | [E13](level3-rtl/e13-ppa/) | Whole-cluster ASIC PPA |
| [E8](level3-rtl/e8-fpga/README.md) | [E14](level3-rtl/e14-fpga/) | U250 images and board runs |
| [E9](level4-serving/e9-serving/README.md) | [E15](level4-serving/e15-prefill-sensitivity/) | Serving latency sensitivity |

[Integration](level3-rtl/e09-integration/), [functional verification](level3-rtl/e10-verification/)
and [subsystem timing](level3-rtl/e11-subsystem-timing/) retain archive IDs
E9–E11 under [engineering checks](../doc/openbpu4/folded/verification.md#internal-implementation-checks).
Current E9 always denotes serving latency.

Original commands and job names can contain their old file prefixes and
environment variables. Interpret those within the recorded revision.
Never rename a signed input, substitute an old U250 image for a later RTL
build or transfer a PPA result between netlists.
