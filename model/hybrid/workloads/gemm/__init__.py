"""GEMM workload evaluator using execute_dag simulation."""

from ...core import Prediction
from ...service import positive
from ...sim import OperatorStage, execute_dag


def evaluate(hardware, calibration, inputs):
    """Evaluate GEMM problems through DAG-based simulation.

    Request schema:
        inputs = {
            "problems": [
                {
                    "id": "m2048_n4096_k1024",
                    "M": 2048,
                    "N": 4096,
                    "K": 1024,
                    "batch": 1,
                    "precision": "tf32",
                },
                ...
            ]
        }

    Calibration schema:
        Standard execute_dag calibration card (see services.py REQUIRED_SCALAR_CALIBRATION_KEYS)
        Including:
        - kernel_launch_cycles
        - mma_efficiency: mapping from precision to efficiency factor
        - dram_read_gbs, dram_write_gbs, dram_copy_gbs, dram_latency_cycles
        - l2_bw_gbs, l2_gather_gbs, l2_latency_cycles
        - dram_gather_gbs, graph_launch_cycles, sfu_cycles_per_op, alu_cycles_per_op

    Returns:
        predictions: List of Prediction instances with timing spans
        analysis: Dict with per-problem DAG summaries
    """
    # Validate hardware
    if hardware.name != "rtx5090":
        raise ValueError(f"GEMM workload currently supports RTX 5090 only, got {hardware.name!r}")

    # Validate inputs structure
    if set(inputs) != {"problems"}:
        raise ValueError(f"Expected inputs with 'problems' key, got {set(inputs)}")

    problems = inputs["problems"]
    if not isinstance(problems, list) or len(problems) == 0:
        raise ValueError("Expected non-empty list of GEMM problems")

    # Validate each problem has required fields
    for prob in problems:
        required = {"id", "M", "N", "K", "batch", "precision"}
        if set(prob.keys()) != required:
            raise ValueError(f"Problem must have exactly {required}, got {set(prob.keys())}")
        if not isinstance(prob["id"], str) or not prob["id"].strip():
            raise ValueError("Problem id must be non-empty string")
        for dim in ("M", "N", "K", "batch"):
            if type(prob[dim]) is not int or prob[dim] <= 0:
                raise ValueError(f"Problem {dim} must be positive integer")
        if not isinstance(prob["precision"], str):
            raise ValueError("Problem precision must be string")

    # Build board configuration from hardware spec
    from ...hardware_model import BoardConfig
    board = BoardConfig.from_hardware(hardware)

    # Execute each problem
    predictions = []
    analysis = {}

    for prob in problems:
        problem_id = prob["id"]
        M, N, K = prob["M"], prob["N"], prob["K"]
        batch = prob["batch"]
        precision = prob["precision"]

        # Map common precision names to hardware-specific tensor rates
        # RTX 5090 uses _k16/_k32/_k64 suffixes for inner dimension sizes
        # tf32 has its own published rate (tf32_k16). fp32 has no tensor
        # path on this board and is mapped to the BF16 rate as a stand-in;
        # that mapping is an assumption, not a published figure.
        precision_map = {
            'tf32': 'tf32_k16',
            'fp32': 'bf16_k16',
            'bf16': 'bf16_k16',
            'fp16': 'fp16_k16',
            'fp8': 'fp8_k32',
            'int8': 'int8_k32',
            'int4': 'int4_k64',
        }

        hw_precision = precision_map.get(precision, precision)
        if hw_precision not in board.tensor_rates:
            raise ValueError(
                f"Precision {precision!r} maps to {hw_precision!r} which is not supported by {hardware.name}"
            )

        # Simple tile size estimation (can be refined later)
        # Using common CUTLASS-style tile: 128x128x32 for TF32
        if precision in ("tf32", "fp32"):
            tile_m, tile_n, tile_k = 128, 128, 32
        elif precision in ("fp16", "bf16"):
            tile_m, tile_n, tile_k = 128, 128, 64
        elif precision == "fp8":
            tile_m, tile_n, tile_k = 128, 128, 128
        elif precision == "int8":
            tile_m, tile_n, tile_k = 128, 128, 128
        elif precision == "int4":
            tile_m, tile_n, tile_k = 128, 128, 256
        else:
            raise ValueError(f"Unsupported precision {precision!r}")

        # Calculate tile counts
        num_tiles_m = (M + tile_m - 1) // tile_m
        num_tiles_n = (N + tile_n - 1) // tile_n
        num_tiles_k = (K + tile_k - 1) // tile_k
        num_tiles = num_tiles_m * num_tiles_n * batch

        # FLOPs for one output tile, i.e. the whole K reduction. The stage
        # below splits this tile into one panel per K step, but the engine
        # divides the tile's FLOPs and bytes evenly across those panels, so a
        # panel is an equal slice of the whole tile rather than one K step's
        # operands.
        flops_per_tile = 2 * tile_m * tile_n * K

        # Calculate memory traffic (read A, B, write C)
        # Assuming optimal K-dimension tiling with reuse
        if precision in ("fp16", "bf16"):
            bytes_per_elem = 2
        elif precision in ("fp8", "int8"):
            bytes_per_elem = 1
        elif precision == "int4":
            bytes_per_elem = 0.5
        else:
            bytes_per_elem = 4

        # A and B are read in full once and then reused from L2 across the
        # output tiles, so the DRAM traffic is one read of each input matrix
        # plus one write of the output. The per-tile figure is that total
        # spread over the tiles.
        total_read = int((M * K + K * N) * bytes_per_elem * batch)
        total_write = int(M * N * bytes_per_elem * batch)
        read_per_tile = total_read // num_tiles
        write_per_tile = total_write // num_tiles

        # Build a simple GEMM DAG: single stage with tiles as work items
        # In reality, GEMM has complex pipelining, but we start with simple model
        stage = OperatorStage(
            name="gemm_compute",
            launch_mode="kernel",
            threads_per_cta=256,  # Typical warp count
            regs_per_thread=128,  # Moderate register usage
            smem_bytes=64 * 1024,  # Shared memory for tiles
            num_ctas=num_tiles,
            mma_flops=flops_per_tile,
            mma_precision=hw_precision,
            read_bytes=read_per_tile,
            write_bytes=write_per_tile,
            # One panel per K step with a double buffer. The panels split the
            # tile evenly; they do not each carry one K step's operands.
            num_panels=num_tiles_k,
            panel_buffer_depth=2,
            after=[],
        )

        # Execute simulation
        summary = execute_dag(board, calibration, [stage])

        # Extract timing spans
        complete = summary.complete_cycles
        stage_summary = summary.stages["gemm_compute"]

        # Build prediction
        pred = Prediction(
            case=problem_id,
            design="gemm_dag",
            method="calibrated_dag_simulation",
            cycles={
                "complete": complete,
                "launch": stage_summary.launch_cycles,
                "compute": stage_summary.cycles - stage_summary.launch_cycles,
            }
        )
        predictions.append(pred)

        # Store detailed analysis
        analysis[problem_id] = {
            "tiles": {
                "m": num_tiles_m,
                "n": num_tiles_n,
                "k": num_tiles_k,
                "total": num_tiles,
            },
            "flops": {
                "per_tile": flops_per_tile,
                "total": flops_per_tile * num_tiles,
            },
            "memory": {
                "read_bytes": total_read,
                "write_bytes": total_write,
            },
            "simulation": {
                "waves": stage_summary.waves,
                "ctas_per_sm": stage_summary.ctas_per_sm,
                "dram_read_bytes": stage_summary.dram_read_bytes,
                "dram_write_bytes": stage_summary.dram_write_bytes,
                "l2_hit_bytes": stage_summary.l2_hit_bytes,
            }
        }

    return predictions, analysis
