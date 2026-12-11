"""Workload validation and untimed address-stream reconstruction for SM120 captures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..ir.bundle import Bundle, CaptureError, read_bundle
from .csa import check_csa
from .csa_schedule import (
    CSAConsumerConfig,
    build_csa_consumer_plan,
    compile_csa_consumer_bundle,
)
from .msa import check_msa

REPORT_SCHEMA = "andante.sm120.capture-report.v1"

_CHECKERS = {
    "csa": check_csa,
    "msa": check_msa,
}


def check_bundle(bundle_or_path: Bundle | str | Path) -> dict[str, Any]:
    """Validate a capture bundle and return its untimed reconstruction report."""
    bundle = bundle_or_path if isinstance(bundle_or_path, Bundle) else read_bundle(bundle_or_path)
    checker = _CHECKERS.get(bundle.workload)
    if checker is None:
        raise CaptureError(f"No frontend checker registered for workload {bundle.workload!r}")
    totals = checker(bundle)
    arrays_report = {
        name: {
            "sha256": arr.sha256,
            "dtype": arr.dtype,
            "shape": list(arr.shape),
            "unit": arr.unit,
            "producer": arr.producer,
        }
        for name, arr in bundle.arrays.items()
    }
    return {
        "schema": REPORT_SCHEMA,
        "manifest_sha256": bundle.manifest_sha256,
        "workload": bundle.workload,
        "endpoint": bundle.endpoint,
        "mode": bundle.mode,
        "case": dict(bundle.case),
        "layout": dict(bundle.layout),
        "stages": [
            {"name": st["name"], "outputs": list(st["outputs"])}
            for st in bundle.stages
        ],
        "arrays": arrays_report,
        "totals": totals,
    }


__all__ = [
    "CSAConsumerConfig",
    "REPORT_SCHEMA",
    "build_csa_consumer_plan",
    "check_bundle",
    "check_csa",
    "check_msa",
    "compile_csa_consumer_bundle",
]
