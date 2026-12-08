"""Model a coalesced copy using sustained logical read plus write service."""

from ...core import Prediction
from ...service import positive, transfer


def evaluate(hardware, calibration, inputs):
    if (hardware.name != "rtx5090" or set(calibration) != {"logical_gbs", "calibration_bytes"}
            or set(inputs) != {"sizes_bytes"}):
        raise ValueError("Expected the native RTX 5090 copy protocol")
    gbs = positive(calibration["logical_gbs"], "logical GB/s")
    low, high = calibration["calibration_bytes"]
    l2 = hardware.spec["l2"]
    capacity = l2["line_bytes"] * l2["sets"] * l2["ways"] * l2["partitions"]
    if (type(low) is not int or type(high) is not int or not capacity < low < high
            or low % 4096 or high % 4096):
        raise ValueError("Invalid calibration range")
    estimates = []
    for size in inputs["sizes_bytes"]:
        if type(size) is not int or size % 4096 or not low < size < high:
            raise ValueError("Use an aligned payload strictly between the calibration sizes")
        cycles = transfer(2 * size, hardware.mhz, gbs)
        estimates.append(Prediction(str(size), "stream_copy", "calibrated_service", {"complete": cycles}))
    return estimates, {}
