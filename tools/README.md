# Repository checks

Run `python3.11 -B tools/check-layout.py` from a source checkout. It checks
local documentation links, section anchors, HDL manifests, platform source
boundaries and machine-local paths. It skips build products and local results.

Use the [SM120 guide](../sm120/README.md) for V11 Ports and
[OpenBPU4 tools](../openbpu4/tools/README.md) for the pinned arithmetic
adapter. Historical simulator patches and their source manifests remain
available through the [source checkpoints](../experiments/archive-ids.md#source-checkpoints).
