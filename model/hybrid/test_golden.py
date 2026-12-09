"""Golden numerical regression oracles for the hybrid model.

The JSON files in ``model/hybrid/golden/`` pin model outputs only: predicted
cycles, simulation summaries and hashes. They never contain measured or
held-out times. A passing oracle proves that the model output is unchanged
relative to the pinned source revision. It says nothing about hardware accuracy.

Three groups of oracles are checked.

* ``dag_cases.json``: fixed ``execute_dag`` scenarios defined in this module
  and their full ``SimulationSummary`` outputs.
* ``synthetic.json``: the production ``core.evaluate`` path for CSA (software
  arms B0 and B1) and Copy on synthetic inputs, plus the CSA architecture
  composition functions on synthetic replay fixtures.
* ``csa_study.json`` and ``copy_study.json``: predicted cycles for the archived
  production requests. The request bodies stay in the local experiments
  archive. These tests skip when the archive is unavailable.

Regenerate with::

    python3 -B -m model.hybrid.test_golden --regenerate

Any change produced by regeneration alters a pinned model output. Justify every
regenerated change in the round README before committing it.
"""

from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import unittest
from collections.abc import Mapping

from . import core
from .cache_sim import AccessPattern, L2WorkingSetState
from .hardware_model import BoardConfig
from .sim import OperatorStage, TileWorkItem, execute_dag

GOLDEN = Path(__file__).resolve().with_name("golden")
DEFAULT_EXPERIMENTS = Path("/Users/liuyuxuan/Grad/final/Andante-project/Andante/experiments")
SCHEMA = "andante.golden.v1"

# Archived production requests and predictions, relative to the experiments root.
# Every listed copy of a request must have the same file hash.
ARCHIVES = {
    "csa": dict(
        oracle="csa_study.json",
        request="request.json",
        prediction="prediction.json",
        runs=(
            "level2-sm120/e05-operator/results/20261208-pr36-validation-dwIq9c9T",
            "level2-sm120/e05-operator/results/20261208-framework-zDEgSOGo",
            "level2-sm120/e05-operator/results/20261208-flashgpu-tools-R7VZ7352/study",
        ),
    ),
    "copy": dict(
        oracle="copy_study.json",
        request="copy.request.json",
        prediction="copy.prediction.json",
        runs=(
            "level2-sm120/e04-validation/results/20261208-framework-zDEgSOGo/verification/offline",
            "level2-sm120/e04-validation/results/20261208-framework-zDEgSOGo/verification/funhpc/qa",
        ),
    ),
}


# ---------------------------------------------------------------------------
# Deterministic serialization
# ---------------------------------------------------------------------------

def jsonable(value):
    """Convert dataclasses, mappings and sequences to plain JSON values.

    Floats are kept as Python floats. ``json`` writes them with ``repr``, which
    round-trips exactly, so a reloaded oracle compares with exact equality.
    """
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Cannot serialize {type(value).__name__} in a golden oracle")


def canonical(value) -> str:
    """Return the byte-stable text used to compare and store oracles."""
    return json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + "\n"


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# DAG scenarios (synthetic, defined here rather than copied from measurements)
# ---------------------------------------------------------------------------

def base_cal_card() -> dict:
    """Synthetic calibration card. A private copy keeps oracles independent of test_sim edits."""
    return {
        "dram_read_gbs": 1400.0,
        "dram_write_gbs": 1350.0,
        "dram_copy_gbs": 1300.0,
        "l2_bw_gbs": 4200.0,
        "l2_gather_gbs": 3000.0,
        "dram_gather_gbs": 700.0,
        "l2_latency_cycles": 200.0,
        "dram_latency_cycles": 350.0,
        "kernel_launch_cycles": 5500.0,
        "graph_launch_cycles": 1200.0,
        "mma_efficiency": {
            "bf16_k16": 0.85,
            "tf32_k16": 0.85,
            "fp16_k16": 0.85,
            "fp8_k32": 0.80,
            "mxfp4_k64": 0.90,
            "nvfp4_k64": 0.90,
            "int8_k32": 0.85,
            "int4_k64": 0.85,
        },
        "sfu_cycles_per_op": 1.0,
        "alu_cycles_per_op": 1.0,
        "topk_cycles_per_elem": 0.25,
        "csr_cycles_per_elem": 0.50,
    }


PROFILE = "rtx5090_sm120"
EXT_K64 = {"extensions": {"enabled": True, "dedicated_k64": True,
                          "streaming_selector": True, "k64_partitions": 4}}
EXT_ENABLED_ONLY = {"extensions": {"enabled": True}}
EXT_ONCHIP = {"extensions": {"enabled": True, "dedicated_k64": True, "streaming_selector": True,
                             "k64_partitions": 2, "onchip_index_sram_bytes": 2_000_000}}


def _double_buffer(depth):
    return [OperatorStage(name="attn", launch_mode="none", threads_per_cta=128, regs_per_thread=64,
                          num_ctas=170, read_bytes=1024 * 1024, num_panels=4,
                          panel_buffer_depth=depth, compute_cycles_override=2000)]


def _heterogeneous():
    items = [TileWorkItem(item_id=0, compute_cycles_override=100)]
    items.extend(TileWorkItem(item_id=i, compute_cycles_override=1000) for i in range(1, 170))
    items.append(TileWorkItem(item_id=170, compute_cycles_override=200))
    return [OperatorStage(name="causal", launch_mode="none", threads_per_cta=128, regs_per_thread=64,
                          smem_bytes=60000, work_items=items)]


def _k64_indexer_attention():
    return [
        OperatorStage(name="indexer", launch_mode="none", threads_per_cta=128, regs_per_thread=64,
                      num_ctas=170, mma_flops=8 * 64 * 1024 * 128 * 2, mma_precision="mxfp4_k64",
                      selection_rows=8, selection_candidates=1024, selection_k=512,
                      use_andante_k64=True, use_andante_selector=True),
        OperatorStage(name="attention", launch_mode="none", threads_per_cta=256, regs_per_thread=64,
                      num_ctas=170, mma_flops=32 * 512 * 512 * 2, mma_precision="bf16_k16",
                      sfu_ops=32 * 512),
    ]


def _l2_fit():
    return [
        OperatorStage(name="prod", launch_mode="none", num_ctas=1, write_bytes=1_000_000,
                      write_buffer="idx", compute_cycles_override=100),
        OperatorStage(name="cons", after=("prod",), launch_mode="none", num_ctas=1,
                      read_bytes=1_000_000, read_buffer="idx", compute_cycles_override=100),
    ]


def _l2_evict():
    return [
        OperatorStage(name="prod", launch_mode="none", num_ctas=1, write_bytes=1_000_000,
                      write_buffer="idx", compute_cycles_override=10),
        OperatorStage(name="thrash", after=("prod",), launch_mode="none", num_ctas=1,
                      read_bytes=20_000_000, compute_cycles_override=10),
        OperatorStage(name="cons", after=("thrash",), launch_mode="none", num_ctas=1,
                      read_bytes=1_000_000, read_buffer="idx", compute_cycles_override=10),
    ]


def _dram_non_dividing():
    # Transfer sizes that do not divide the per-cycle DRAM and L2 rates.
    return [
        OperatorStage(name="stream", launch_mode="kernel", num_ctas=7, read_bytes=2_857_143,
                      write_bytes=1_000_003, alu_ops=4099),
        OperatorStage(name="single", after=("stream",), launch_mode="none", num_ctas=1,
                      read_bytes=20_000_000, compute_cycles_override=17),
    ]


def _fan_in():
    return [
        OperatorStage(name="q_proj", launch_mode="kernel", num_ctas=96, threads_per_cta=256,
                      mma_flops=2 * 64 * 128 * 512, mma_precision="bf16_k16",
                      read_bytes=64 * 1024, write_bytes=16 * 1024, write_buffer="q"),
        OperatorStage(name="k_proj", launch_mode="kernel", num_ctas=128, threads_per_cta=128,
                      mma_flops=2 * 64 * 128 * 256, mma_precision="fp8_k32",
                      read_bytes=48 * 1024, write_bytes=8 * 1024, write_buffer="k"),
        OperatorStage(name="softmax", launch_mode="none", num_ctas=40, sfu_ops=65_537,
                      alu_ops=12_345),
        OperatorStage(name="combine", after=("q_proj", "k_proj", "softmax"), launch_mode="kernel",
                      num_ctas=170, threads_per_cta=256, read_bytes=24 * 1024, read_buffer="q",
                      mma_flops=2 * 128 * 128 * 64, mma_precision="bf16_k16", sfu_ops=4096,
                      num_panels=3, panel_buffer_depth=2),
        OperatorStage(name="index", after=("combine",), launch_mode="kernel", num_ctas=64,
                      index_rows=64, index_k=512, index_buckets=128, index_mode="page_map",
                      selection_rows=64, selection_candidates=4096, selection_k=256,
                      selection_mode="two_stage_topk", write_bytes=32 * 1024),
        OperatorStage(name="output", after=("index", "k_proj"), launch_mode="cooperative",
                      num_ctas=170, read_bytes=32 * 1024, read_buffer="k", write_bytes=8192),
    ]


def _sector_gather():
    misaligned = AccessPattern(entry_bytes=576, tokens_per_block=64, alignment_bytes=16,
                               num_selected_blocks=24, tail_tokens=37, total_pool_entries=4096,
                               sharing_queries=2)
    return [
        OperatorStage(name="gather_cold", launch_mode="none", num_ctas=170, threads_per_cta=256,
                      access_pattern=misaligned, mma_flops=2 * 64 * 64 * 576,
                      mma_precision="bf16_k16", num_panels=4, panel_buffer_depth=2),
        OperatorStage(name="ids", launch_mode="none", num_ctas=8, write_bytes=65_536,
                      write_buffer="kv", compute_cycles_override=50),
        OperatorStage(name="gather_resident", after=("ids", "gather_cold"), launch_mode="none",
                      num_ctas=8, read_buffer="kv",
                      access_pattern=AccessPattern(entry_bytes=64, tokens_per_block=4,
                                                   alignment_bytes=64, num_selected_blocks=16),
                      reuse_factor=2.0, compute_cycles_override=300),
    ]


def _graph_node():
    # The stage pair from the isolated stdlib test in test_sim.
    pat = AccessPattern(entry_bytes=64, tokens_per_block=4, alignment_bytes=64, num_selected_blocks=16)
    return [
        OperatorStage(name="score", launch_mode="graph_node", num_ctas=4, mma_flops=65536,
                      mma_precision="mxfp4_k64", write_bytes=4096, write_buffer="ids"),
        OperatorStage(name="attn", after=("score",), launch_mode="graph_node", num_ctas=4,
                      access_pattern=pat, mma_flops=65536, mma_precision="bf16_k16",
                      num_panels=2, panel_buffer_depth=2),
    ]


def _selector_modes():
    return [
        OperatorStage(name=f"select_{mode}", launch_mode="graph_node", num_ctas=170,
                      selection_rows=16, selection_candidates=8192, selection_k=512,
                      selection_mode=mode, use_andante_selector=True)
        for mode in ("threshold_mask", "radix_topk")
    ] + [
        OperatorStage(name="csr", launch_mode="graph_node", num_ctas=64, index_rows=32, index_k=16,
                      index_buckets=4096, index_mode="invert_csr"),
        OperatorStage(name="tail", launch_mode="kernel", num_ctas=32, index_rows=32, index_k=512,
                      index_buckets=128, index_mode="tail_append"),
    ]


def _onchip_pinned():
    # At 0ab0945 onchip_index_sram_bytes=0 (the base board) serves a pinned
    # buffer entirely on chip, while a finite SRAM serves only its share.
    return [
        OperatorStage(name="score", launch_mode="none", num_ctas=170, mma_flops=2 * 64 * 64 * 1024,
                      mma_precision="nvfp4_k64", use_andante_k64=True, write_bytes=1_500_000,
                      write_buffer="ids", pin_write_onchip_sram=True),
        OperatorStage(name="consume", after=("score",), launch_mode="none", num_ctas=170,
                      read_bytes=1_500_000, read_buffer="ids", mma_flops=2 * 64 * 64 * 128,
                      mma_precision="bf16_k16"),
    ]


def _occupancy_waves():
    # 48 KiB SMEM and 255 registers limit residency, forcing several waves.
    return [OperatorStage(name="waves", launch_mode="kernel", num_ctas=700, threads_per_cta=512,
                          regs_per_thread=96, smem_bytes=49_152, mma_flops=2 * 128 * 128 * 128,
                          mma_precision="int8_k32", alu_ops=1000, read_bytes=8192)]


def dag_scenarios():
    """Return name -> (overrides, stages, kwargs, andante_pools).

    ``andante_pools`` marks scenarios whose output depends on the Andante
    extension pools (dedicated K64, streaming selector or on-chip index SRAM).
    """
    return {
        "double_buffer_depth1": (None, _double_buffer(1), {}, False),
        "double_buffer_depth2": (None, _double_buffer(2), {}, False),
        "heterogeneous_cta_balance": (None, _heterogeneous(), {}, False),
        "andante_k64_base": (None, _k64_indexer_attention(), {"max_steps": 100_000}, False),
        "andante_k64_extension": (EXT_K64, _k64_indexer_attention(), {"max_steps": 100_000}, True),
        "l2_fit_chain": (None, _l2_fit(), {"max_steps": 100_000}, False),
        "l2_evict_chain": (None, _l2_evict(), {"max_steps": 100_000,
                                               "l2_state": ("L2WorkingSetState", 1_000_000)}, False),
        "dram_non_dividing": (None, _dram_non_dividing(), {"max_steps": 1_000_000}, False),
        "fan_in_dag": (None, _fan_in(), {"max_steps": 1_000_000}, False),
        "sector_gather": (None, _sector_gather(), {"max_steps": 1_000_000}, False),
        # 0.005 of the 96 MiB L2 is below the 1 MB producer buffer, so it spills.
        "l2_fit_low_assoc": (None, _l2_fit(), {"max_steps": 100_000,
                                               "l2_associativity_efficiency": 0.005}, False),
        "graph_node_base": (None, _graph_node(), {}, False),
        "graph_node_extension_enabled": (EXT_ENABLED_ONLY, _graph_node(), {}, False),
        "selector_modes_base": (None, _selector_modes(), {"max_steps": 1_000_000}, False),
        "selector_modes_extension": (EXT_K64, _selector_modes(), {"max_steps": 1_000_000}, True),
        "onchip_pinned_base": (None, _onchip_pinned(), {"max_steps": 1_000_000}, False),
        "onchip_pinned_extension": (EXT_ONCHIP, _onchip_pinned(), {"max_steps": 1_000_000}, True),
        "occupancy_waves": (None, _occupancy_waves(), {"max_steps": 1_000_000}, False),
    }


def run_dag(overrides, stages, kwargs):
    board = BoardConfig.from_profile(PROFILE, overrides=overrides)
    kwargs = dict(kwargs)
    if "l2_state" in kwargs:
        kwargs["l2_state"] = L2WorkingSetState(l2_capacity_bytes=kwargs["l2_state"][1])
    return jsonable(execute_dag(board, base_cal_card(), stages, **kwargs))


def dag_oracle():
    cases = {}
    for name, (overrides, stages, kwargs, pools) in dag_scenarios().items():
        cases[name] = dict(profile=PROFILE, overrides=overrides, andante_pools=pools,
                           summary=run_dag(overrides, stages, kwargs))
    return dict(schema=SCHEMA, kind="execute_dag", calibration_sha256=core.digest(base_cal_card()),
                cases=cases)


# ---------------------------------------------------------------------------
# Synthetic CSA and Copy through production entry points
# ---------------------------------------------------------------------------

def _csa_inputs():
    from .workloads.csa import software
    from .workloads.csa.test_baseline import case

    traces, controls, rates = {}, {}, {}
    card = None
    for i, k in enumerate(software.CONTEXTS, 1):
        traces[k], card = case(int(k))
        rates.update(card["cycles_per_unit"])
        controls[k] = dict(paired_delta_ms=-100 * i / software.CLOCK,
                           optimized_ms=170000 / software.CLOCK)
    return dict(card, cycles_per_unit=rates), traces, controls


def csa_synthetic_request():
    """The test_software fixture, wrapped as a full non-joint CSA request."""
    card, traces, controls = _csa_inputs()
    study = json.loads((Path(__file__).with_name("workloads") / "csa" / "study.json").read_text())
    device = core.Hardware.load("rtx5090")
    return core.request("csa", device, dict(card=card, frozen=controls),
                        dict(study=study, traces=traces))


def copy_synthetic_request():
    device = core.Hardware.load("rtx5090")
    mib = 1 << 20
    return core.request("copy", device,
                        dict(logical_gbs=1499.25, calibration_bytes=[128 * mib, 1024 * mib]),
                        dict(sizes_bytes=[128 * mib + 4096, 333 * 4096 * 256, 512 * mib, 1024 * mib - 4096]))


def _arch_wave(s, c, delay, barrier):
    return dict(scans=bool(s), consumers=bool(c), origin=100, begin=102, consumer_begin=100 + delay,
                calibrated_origin=80, calibrated_scan_end=80 + s, calibrated_consumer_end=80 + c,
                barrier=barrier)


def architecture_outputs():
    """CSA joint composition functions on the synthetic fixtures of the CSA tests.

    No committed fixture builds verified P2/P3 replays for the joint
    ``core.evaluate`` path, so the deepest reachable functions are pinned.
    """
    from .workloads.csa import architecture as arch

    data = dict(launch_credit=5, waves=[_arch_wave(12, 0, 0, 1), _arch_wave(12, 22, 2, 3),
                                        _arch_wave(12, 20, 0, 3), _arch_wave(0, 20, 0, 3)])
    p2_serial = dict(launch_credit=5, no_overlap=True,
                     waves=[_arch_wave(12, 23, 13, 3), _arch_wave(0, 20, 0, 3)])
    critical = {
        "mixed_nominal": arch.critical_path(data),
        "mixed_scan_x2": arch.critical_path(data, scan_scale=2),
        "mixed_consumer_x0.5": arch.critical_path(data, consumer_scale=0.5),
        "serial_nominal": arch.critical_path(p2_serial),
        "serial_scan_x2": arch.critical_path(p2_serial, scan_scale=2),
        "serial_scan_x2_consumer_x0.5": arch.critical_path(p2_serial, scan_scale=2, consumer_scale=0.5),
    }
    break_even = {"mixed_101_scan": arch.break_even(data, 101, "scan_scale"),
                  "mixed_101_consumer": arch.break_even(data, 101, "consumer_scale")}

    # Matched-ledger fixture from experiments/level2-sm120/hybrid/csa/test_study.py.
    waves = []
    for n in range(26):
        gate = 1 if n < 25 else 0
        scan = 100 * gate
        cost = gate + scan + (50 if n else 0) + 1
        waves.append(dict(wave=n + 1, groups=gate, origin=0, begin=gate, scan_end=gate + scan,
                          score_end=91 * gate, calibrated_origin=0, calibrated_release=cost))
    release = 10 + sum(w["calibrated_release"] for w in waves)
    p2 = dict(no_overlap=True, launch_credit=10, waves=waves, score_elements=25000, score_sum=2250,
              scan_sum=2500, calibrated_first_grant=15, calibrated_last_output=release - 1,
              calibrated_release=release)
    p3 = dict(p2, no_overlap=False, calibrated_last_output=release - 1001, calibrated_release=release - 1000)
    sw = dict(B0=arch.timeline(500, 4400, 4398, 20), B1=dict(arch.timeline(500, 4200, 4198, 20), index=3000),
              prediction=dict(work=dict(visible_scores=25000)),
              index_breakdown=dict(standalone_selection=40))
    control = dict(score_us=3, select_us=1, scores=25000, stage="resident")
    return jsonable(dict(
        timeline=arch.timeline(20, 150, 140, 8),
        distribute=arch.distribute(9, [dict(groups=i) for i in (2, 2, 1, 0)]),
        critical_path=critical,
        break_even=break_even,
        attribution=arch.attribution(sw, p2, p3, control, 0, 1000, 1000),
        attribution_sampled=arch.attribution(sw, p2, p3, control, 4096, 2895, 1500.0),
    ))


def synthetic_oracle():
    out = {}
    for name, job in (("csa", csa_synthetic_request()), ("copy", copy_synthetic_request())):
        prediction, analysis = core.evaluate(job)
        out[name] = dict(request_sha256=core.digest(job), prediction=prediction,
                         analysis=jsonable(analysis))
    out["csa_architecture"] = architecture_outputs()
    return dict(schema=SCHEMA, kind="synthetic", entry="core.evaluate", workloads=out)


# ---------------------------------------------------------------------------
# Archived production requests
# ---------------------------------------------------------------------------

def experiments_root() -> Path | None:
    env = os.environ.get("ANDANTE_EXPERIMENTS")
    if env:
        return Path(env)
    return DEFAULT_EXPERIMENTS if DEFAULT_EXPERIMENTS.is_dir() else None


def archive_oracle(workload, root: Path):
    spec = ARCHIVES[workload]
    present = [run for run in spec["runs"] if (root / run / spec["request"]).is_file()]
    if not present:
        raise FileNotFoundError(f"No archived {workload} request under {root}")
    hashes = {file_sha256(root / run / spec["request"]) for run in present}
    if len(hashes) != 1:
        raise ValueError(f"Archived {workload} requests differ across runs")
    job = json.loads((root / present[0] / spec["request"]).read_text())
    prediction = core.predict(job)
    return dict(
        schema=SCHEMA, kind="archived_request", workload=workload, archive_runs=list(spec["runs"]),
        request_file=spec["request"], request_file_sha256=hashes.pop(),
        request_sha256=core.digest(job), hardware=job["hardware"],
        hardware_sha256=job["hardware_sha256"], calibration_sha256=prediction["calibration_sha256"],
        prediction_sha256=core.digest(prediction),
        results=[dict(case=r["case"], design=r["design"], method=r["method"], cycles=r["cycles"])
                 for r in prediction["results"]],
    )


def load(name):
    return json.loads((GOLDEN / name).read_text())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class GoldenCase(unittest.TestCase):
    maxDiff = None

    def assertExact(self, actual, expected, label):
        # Structural equality first for a readable diff, then text equality to
        # catch int/float swaps (1 == 1.0) and any repr change of a float.
        self.assertEqual(actual, expected, label)
        self.assertEqual(canonical(actual), canonical(expected), label)


class TestDAGGolden(GoldenCase):
    def test_dag_scenarios(self):
        oracle = load("dag_cases.json")
        scenarios = dag_scenarios()
        self.assertEqual(sorted(oracle["cases"]), sorted(scenarios))
        self.assertEqual(oracle["calibration_sha256"], core.digest(base_cal_card()))
        for name, (overrides, stages, kwargs, pools) in scenarios.items():
            with self.subTest(scenario=name):
                case = oracle["cases"][name]
                self.assertEqual(case["overrides"], overrides)
                self.assertEqual(case["andante_pools"], pools)
                self.assertExact(run_dag(overrides, stages, kwargs), case["summary"], name)


class TestSyntheticGolden(GoldenCase):
    def test_synthetic_workloads(self):
        oracle = load("synthetic.json")["workloads"]
        actual = synthetic_oracle()["workloads"]
        self.assertEqual(sorted(actual), sorted(oracle))
        for name in oracle:
            with self.subTest(workload=name):
                self.assertExact(actual[name], oracle[name], name)


class TestArchivedGolden(GoldenCase):
    def _check(self, workload):
        root = experiments_root()
        if root is None:
            self.skipTest("Set ANDANTE_EXPERIMENTS to the main checkout's experiments/ directory "
                          "to check archived production requests")
        spec = ARCHIVES[workload]
        oracle = load(spec["oracle"])
        present = [run for run in oracle["archive_runs"] if (root / run / spec["request"]).is_file()]
        if not present:
            self.skipTest(f"No archived {workload} request under {root}")
        for run in present:
            with self.subTest(run=run):
                path = root / run / spec["request"]
                self.assertEqual(file_sha256(path), oracle["request_file_sha256"],
                                 f"Archived request changed: {path}")
                job = json.loads(path.read_text())
                self.assertEqual(core.digest(job), oracle["request_sha256"])
                prediction = core.predict(job)
                self.assertEqual(prediction["hardware_sha256"], oracle["hardware_sha256"])
                rows = [dict(case=r["case"], design=r["design"], method=r["method"], cycles=r["cycles"])
                        for r in prediction["results"]]
                self.assertExact(rows, oracle["results"], f"{workload} cycles")
                self.assertEqual(core.digest(prediction), oracle["prediction_sha256"])

    def test_csa_study(self):
        self._check("csa")

    def test_copy_study(self):
        self._check("copy")


# ---------------------------------------------------------------------------
# Regeneration
# ---------------------------------------------------------------------------

def _revision():
    try:
        return subprocess.run(["git", "-C", str(GOLDEN.parent), "rev-parse", "--short", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def regenerate(revision):
    """Rewrite every oracle. Justify any resulting diff in the round README."""
    GOLDEN.mkdir(exist_ok=True)
    outputs = {"dag_cases.json": dag_oracle(), "synthetic.json": synthetic_oracle()}
    root = experiments_root()
    for workload, spec in ARCHIVES.items():
        if root is None or not any((root / r / spec["request"]).is_file() for r in spec["runs"]):
            print(f"Keep {spec['oracle']}: archive unavailable")
            continue
        outputs[spec["oracle"]] = archive_oracle(workload, root)
    for name, value in outputs.items():
        value = dict(value, source_revision=revision)
        path = GOLDEN / name
        old = path.read_text() if path.is_file() else None
        text = canonical(value)
        path.write_text(text)
        print(f"{'Unchanged' if old == text else 'Wrote'} {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--regenerate", action="store_true", help="Rewrite the golden oracles")
    parser.add_argument("--revision", help="Source revision to record (default: git HEAD)")
    args, rest = parser.parse_known_args()
    if args.regenerate:
        regenerate(args.revision or _revision())
    else:
        unittest.main(argv=[parser.prog, *rest])


if __name__ == "__main__":
    main()
