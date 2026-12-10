"""Shared helpers for exporting untimed SM120 capture bundles."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
ENDPOINTS_PATH = REPO_ROOT / "model" / "sm120" / "endpoints.json"


def ensure_repo_on_path() -> Path:
    """Insert the repository root onto sys.path so model.sm120 resolves."""
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return REPO_ROOT


def load_endpoints() -> dict:
    """Load the authoritative endpoint and stage contract from model/sm120/endpoints.json."""
    return json.loads(ENDPOINTS_PATH.read_text(encoding="utf-8"))


def resolve_endpoint(workload: str, endpoint: str) -> tuple[dict, dict, list[dict]]:
    """Validate an endpoint against endpoints.json and return its executed stage list."""
    spec = load_endpoints()
    workloads = spec.get("workloads", {})
    if workload not in workloads:
        raise ValueError(f"Unknown workload {workload!r} in {ENDPOINTS_PATH}")
    wspec = workloads[workload]
    endpoints = wspec.get("endpoints", {})
    if endpoint not in endpoints:
        raise ValueError(f"Unknown endpoint {endpoint!r} for workload {workload!r}")
    ep_spec = endpoints[endpoint]
    if ep_spec.get("status") != "available":
        reason = ep_spec.get("reason", "status is not available")
        raise ValueError(f"Endpoint {workload}/{endpoint} is unavailable: {reason}")
    first_stage = ep_spec["first"]
    all_stages = wspec["stages"]
    start_idx = next(
        (idx for idx, stage in enumerate(all_stages) if stage["name"] == first_stage),
        None,
    )
    if start_idx is None:
        raise ValueError(
            f"Endpoint {workload}/{endpoint} references missing first stage {first_stage!r}"
        )
    return wspec, ep_spec, all_stages[start_idx:]


def tensor_to_array_spec(tensor, unit: str, producer: str) -> dict:
    """Convert a PyTorch tensor to a raw little-endian C-order bundle array record."""
    import numpy as np
    import torch

    dtype_map = {
        torch.int8: ("int8", "<i1"),
        torch.uint8: ("uint8", "<u1"),
        torch.int16: ("int16", "<i2"),
        torch.uint16: ("uint16", "<u2"),
        torch.int32: ("int32", "<i4"),
        torch.int64: ("int64", "<i8"),
        torch.float32: ("float32", "<f4"),
        torch.bfloat16: ("bfloat16", "<u2"),
    }
    if tensor.dtype not in dtype_map:
        raise TypeError(f"Unsupported capture dtype: {tensor.dtype}")
    dtype_name, le_dtype = dtype_map[tensor.dtype]
    cpu = tensor.detach().contiguous().cpu()
    shape = [int(dim) for dim in cpu.shape]
    raw = cpu.view(torch.uint16).numpy() if cpu.dtype == torch.bfloat16 else cpu.numpy()
    le_array = np.ascontiguousarray(raw.astype(le_dtype, copy=False))
    flat_u8 = le_array.reshape(-1).view(np.uint8)
    return {
        "data": memoryview(flat_u8),
        "dtype": dtype_name,
        "shape": shape,
        "unit": unit,
        "producer": producer,
    }


def tensor_sha256(tensor) -> str:
    """Compute the SHA-256 hex digest of a tensor's raw little-endian C-order bytes."""
    spec = tensor_to_array_spec(tensor, unit="raw", producer="input")
    return hashlib.sha256(spec["data"]).hexdigest()


def assert_bitwise_equal(actual, expected, name: str) -> None:
    """Assert that two tensors match in dtype, shape, and raw bit pattern."""
    import torch

    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError(
            f"{name} metadata mismatch: {(actual.dtype, tuple(actual.shape))} "
            f"!= {(expected.dtype, tuple(expected.shape))}"
        )
    a_u8 = actual.detach().contiguous().reshape(-1).view(torch.uint8)
    b_u8 = expected.detach().contiguous().reshape(-1).view(torch.uint8)
    if not torch.equal(a_u8, b_u8):
        raise AssertionError(f"{name} graph replay differs bitwise from eager reference")


def build_stages_and_arrays(
    executed_stages: list[dict],
    captured: dict[str, tuple[object, str]],
) -> tuple[list[dict], dict[str, dict], dict[str, list[str]]]:
    """Assemble contract stages, producer-tagged arrays, and backend kernels map."""
    writer_for_array: dict[str, str] = {}
    for stage in executed_stages:
        for arr_name in stage["writes"]:
            if arr_name in writer_for_array:
                raise ValueError(
                    f"Array {arr_name!r} has multiple writers in endpoint stages"
                )
            writer_for_array[arr_name] = stage["name"]

    arrays: dict[str, dict] = {}
    for arr_name, (tensor, unit) in captured.items():
        producer = writer_for_array.get(arr_name, "input")
        arrays[arr_name] = tensor_to_array_spec(tensor, unit=unit, producer=producer)

    stages = [
        {
            "name": stage["name"],
            "outputs": [arr_name for arr_name in stage["writes"] if arr_name in arrays],
        }
        for stage in executed_stages
    ]
    kernels = {stage["name"]: [stage["native"]] for stage in executed_stages}
    return stages, arrays, kernels


def git_source_info(driver: str) -> dict:
    """Collect checkout git revision (with -dirty suffix if modified), driver path, and command."""
    head = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            text=True,
        ).strip()
    )
    revision = f"{head}-dirty" if dirty else head
    return {
        "revision": revision,
        "driver": driver,
        "command": shlex.join(sys.argv),
    }


def flashinfer_revision() -> str:
    """Return the installed FlashInfer git revision if present, otherwise its package version."""
    import flashinfer

    package = Path(flashinfer.__file__).resolve().parent
    repo_dir = package.parent
    if (repo_dir / ".git").exists():
        try:
            rev = subprocess.check_output(
                ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "-C", str(repo_dir), "status", "--porcelain"],
                    text=True,
                ).strip()
            )
            return f"{rev}-dirty" if dirty else rev
        except Exception:
            pass
    return str(getattr(flashinfer, "__version__", "unknown"))


def collect_device_info(device_index: int | None = None) -> dict:
    """Collect descriptive CUDA device facts (name, UUID, SM count, driver version)."""
    import torch

    if device_index is None:
        device_index = torch.cuda.current_device()
    prop = torch.cuda.get_device_properties(device_index)
    info: dict[str, object] = {
        "name": prop.name,
        "sm_count": int(prop.multi_processor_count),
        "compute_capability": f"{prop.major}.{prop.minor}",
    }
    prop_uuid = getattr(prop, "uuid", None)
    if prop_uuid is not None:
        info["uuid"] = f"GPU-{prop_uuid}"
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            driver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver, bytes):
                driver = driver.decode()
            info["driver"] = driver
            if "uuid" not in info:
                handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
                nvml_uuid = pynvml.nvmlDeviceGetUUID(handle)
                if isinstance(nvml_uuid, bytes):
                    nvml_uuid = nvml_uuid.decode()
                info["uuid"] = nvml_uuid
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    return info


def write_capture_bundle(
    output_dir: Path,
    *,
    workload: str,
    endpoint: str,
    backend: dict,
    source: dict,
    device: dict,
    case: dict,
    layout: dict,
    stages: list[dict],
    arrays: dict[str, dict],
) -> None:
    """Write a capture bundle via model.sm120.ir.bundle.write_bundle."""
    ensure_repo_on_path()
    from model.sm120.ir.bundle import write_bundle

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    write_bundle(
        output_dir,
        workload=workload,
        endpoint=endpoint,
        backend=backend,
        source=source,
        device=device,
        case=case,
        layout=layout,
        stages=stages,
        arrays=arrays,
    )
