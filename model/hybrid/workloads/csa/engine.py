"""CSA's serial calibrated schedule, run through the common engine.

`baseline.predict` places every grid on one serial lane and sums the
durations. This module builds the same schedule and runs it through
`execute_dag`, one stage per grid, so the two can be compared on the same
inputs. It reproduces the serial schedule only. The replay-backed arms in
`architecture.py` overlap two kernels that are co-resident on one SM, which
`execute_dag` cannot express, and they stay where they are.

No engine file is changed for this path. `execute_dag` requires the standard
calibration card even for a stage that sets `compute_cycles_override` and
moves no bytes, because it sizes the shared links before it looks at the
stages. That card does not affect the result here, so a fixed one is passed
and the CSA rate card stays with the baseline.
"""

from ...hardware_model import BoardConfig
from ...sim import OperatorStage, execute_dag
from .baseline import plan, service_cycles

# The smallest card `execute_dag` accepts. No stage reads or writes and every
# stage sets `launch_mode="none"`, so the bandwidths and the launch cycles do
# not change `complete_cycles`. They are not inert everywhere: `execute_dag`
# prices the shared links from `dram_read_gbs` and `l2_bw_gbs` and reports
# their utilization in the summary. The values are round powers of ten so a
# change in the cycle count cannot be hiding inside them.
_NEUTRAL_CARD = {
    "dram_read_gbs": 1000.0,
    "dram_write_gbs": 1000.0,
    "dram_copy_gbs": 1000.0,
    "l2_bw_gbs": 1000.0,
    "l2_gather_gbs": 1000.0,
    "dram_gather_gbs": 1000.0,
    "l2_latency_cycles": 100.0,
    "dram_latency_cycles": 100.0,
    "kernel_launch_cycles": 1000.0,
    "graph_launch_cycles": 1000.0,
    "mma_efficiency": {"bf16_k16": 1.0},
    "sfu_cycles_per_op": 1.0,
    "alu_cycles_per_op": 1.0,
}


def evaluate(hardware, calibration, inputs):
    """Run one CSA context through `execute_dag` and return its summary.

    `inputs` carries `rows_per_request` and `length`, the two values `plan`
    needs. `calibration` is the CSA rate card `baseline.service_cycles` reads.
    The summary's `complete_cycles` equals `baseline.predict`'s `complete` for
    the same schedule, and each stage's duration equals that grid's
    `service_cycles`.
    """
    rows = inputs["rows_per_request"]
    length = inputs["length"]
    _work, schedule = plan(rows, length)

    board = BoardConfig.from_hardware(hardware, dict(extensions={"enabled": False}))
    stages = []
    previous = None
    for index, grid in enumerate(schedule):
        stages.append(OperatorStage(
            name=f"{index:03d}_{grid.phase}_{grid.name}",
            launch_mode="none",
            threads_per_cta=grid.threads,
            num_ctas=1,
            compute_cycles_override=service_cycles(grid, calibration),
            after=[] if previous is None else [previous],
        ))
        previous = stages[-1].name

    return execute_dag(board, _NEUTRAL_CARD, stages)
