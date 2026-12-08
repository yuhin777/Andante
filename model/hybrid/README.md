# Hardware-calibrated workload evaluation

The predictor consumes a portable request and reports intervals in core
cycles and milliseconds. It needs Python 3.10 or later with assertions
enabled and only the standard library. Run at the checkout root.

```bash
python3 -B -m model.hybrid list
python3 -B -m model.hybrid predict "$REQUEST" "$OUTPUT"
python3 -B -m unittest discover -s model/hybrid -t .
```

`REQUEST` is a JSON file from a [workload experiment](../../experiments/level2-sm120/hybrid/).
Choose a new file for `OUTPUT`. The command refuses to overwrite an existing
file. Copy the `model/hybrid` tree and the request to reproduce a prediction
without a capture directory, CUDA, FlashGPU-Sim or a build step.

## Data flow

1. The experiment captures inputs, checks correctness and reserves validation cases.
   Fit services on controls. A workload may use hardware events, instruction
   probes or both. Record source hashes and the calibration split with the run.
2. Package the frozen services, work and any required schedules with
   [`request`](core.py). Preserve the request beside the prediction.
3. [`predict`](core.py) verifies the schema and board identity, then loads
   the named workload package. [`evaluate`](core.py) also returns its detailed
   analysis for studies that need attribution or resource counters.
4. The experiment scores the saved prediction against held-out observations.
   Keep measured target times out of preparation and prediction.

| Contract | Contents |
| --- | --- |
| `andante.request.v1` | `workload`, `hardware`, `hardware_sha256`, `calibration` and `inputs`. The last two objects have workload-specific schemas. |
| `andante.prediction.v1` | Workload, hardware, profile hash, core clock in MHz, request and calibration hashes and a nonempty `results` list. |
| One result | Unique `(case, design)`, estimation `method`, and matching `cycles` and `ms` dictionaries. `complete` is mandatory. Other positive intervals fit inside it. |

The hashes use sorted, compact JSON encoded as UTF-8. They identify inputs
for replay. They do not certify the accuracy or origin of calibration data.
The [hardware profile](hardware/rtx5090.json) supplies clocks, memory and SM
capacity. The conversion is `ms = cycles / (core_mhz × 1000)`. Use the same
edges when comparing designs. An internal modeled edge needs its own label.

## Adding a workload

Add a public package `model/hybrid/workloads/<name>/__init__.py`. Discovery
looks only at installed packages in this directory. The package implements
one function. For example, a serial calibrated stage can use the following
adapter after its experiment verifies the units and supported range.

```python
from ... import Prediction
from ...service import linear


def evaluate(hardware, calibration, inputs):
    cycles = linear(inputs["items"], calibration["cycles_per_item"])
    row = Prediction(inputs["case"], "serial", "calibrated_service", {"complete": cycles})
    return [row], {}
```

Define a preparation and scoring procedure under
`experiments/level2-sm120/hybrid/<name>/`. Bind the calibrated hardware with
`Hardware.load` and `request`. Reject incompatible devices, unsupported
shapes and stale evidence there and in the adapter as appropriate. Test
that changing held-out times leaves the request and prediction unchanged.
[The extension test](test_core.py) installs a minimal package in isolation.

Choose the needed services from [service.py](service.py). `linear` rounds
one exposed stage, `waves` models first and subsequent waves, and `transfer`
rounds up the completion cycle for logical bytes at decimal GB/s. `Schedule`
serializes each lane and observes explicit predecessor completion. Independent
lanes may overlap. Model finite shared resources before composing such spans
to avoid charging contention twice.

## Reusing hardware models

A workload can use the [sector cache](hardware/cache.hpp) directly from
C++17. Supply the calibrated DRAM efficiency and a latency multiplier when
constructing `sim::Cache`. Submit aligned 32-byte sectors in core-cycle
order. A retry gives the next opportunity to resubmit the request. For an
accepted hit, merge or forward, `ready` gives its completion cycle. Count
DRAM reads and writebacks at the cache. Keep request ordering and
dependencies in the workload.

The [wave](hardware/andante/wave.h), [scan](hardware/andante/scan.h) and
[score](hardware/andante/score.h) controllers are also usable from a host
program. They implement the fixed SM120 study configuration. A new hardware
profile requires checking the compiled constants and service assumptions.
Run `bash model/hybrid/hardware/check.sh --long` on Linux to check these
components independently of the instruction runtime.

## Implemented workloads

- [Copy](workloads/copy/__init__.py) interpolates service for an aligned
  payload larger than L2. One read and one write define its interval.
  [Native capture and scoring](../../experiments/level2-sm120/hybrid/copy/)
  need no instruction probes.
- [CSA](workloads/csa/) handles the pinned sparse prefill study. A
  software request carries an untimed dispatch trace, a checked service card
  and frozen-ID controls. A joint request adds selection and memory controls,
  native consumer service and verified simulated P2/P3 schedules. Generate
  new schedules with the [standalone C++ engine](workloads/csa/replay/build.sh)
  when workload inputs or hardware assumptions change. The portable pass
  verifies and composes those schedules.

The [FlashGPU-Sim build](../../tools/flashgpu-sim/rtx5090/) is an offline source of instruction
validation and calibration evidence. Its runtime, log parsers, marker
protocols and paper-specific gates live outside the prediction interface.
