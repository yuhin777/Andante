"""Bundle schema, strict binary array storage and endpoint validation."""

from .bundle import (
    DTYPES,
    Bundle,
    BundleArray,
    CaptureError,
    load_endpoints,
    read_bundle,
    write_bundle,
)

__all__ = [
    "Bundle",
    "BundleArray",
    "CaptureError",
    "DTYPES",
    "load_endpoints",
    "read_bundle",
    "write_bundle",
]
