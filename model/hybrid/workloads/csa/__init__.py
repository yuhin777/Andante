"""Cached sparse attention services and the optional Andante joint schedules."""

from ...core import Prediction
from ...service import positive
from . import architecture, software
from .replay.check import verify, verify_pair


def compose(hardware, calibration, inputs):
    """Return the per-case timing ledger used by both the CLI and the CSA study."""
    joint = "schedules" in inputs
    fields = {"card", "frozen"}
    if joint:
        fields.update(("sustained_gbs", "consumer_ms", "selection"))
    if (hardware.name != "rtx5090" or set(calibration) != fields or
            set(inputs) != ({"study", "traces", "schedules"} if joint else {"study", "traces"})):
        raise ValueError("Unexpected CSA hardware, calibration or workload inputs")
    study = inputs["study"]
    if set(study) != {"profile", "workload", "andante", "designs"}:
        raise ValueError("Unexpected CSA study fields")
    architecture.validate_config({**hardware.spec, **study})
    estimates = software.predict(calibration["card"], inputs["traces"], calibration["frozen"])
    if not joint:
        return {k: dict(arms={name: sw[name] for name in ("B0", "B1")}) for k, sw in estimates.items()}

    schedules = inputs["schedules"]
    rate = positive(calibration["sustained_gbs"], "sustained GB/s")
    if (set(schedules) != set(estimates) or set(calibration["consumer_ms"]) != set(estimates)
            or set(calibration["selection"]) != {"128", "512"} or rate > hardware.peak_gbs):
        raise ValueError("Incomplete or invalid CSA services")
    for source, control in calibration["selection"].items():
        stage = "resident" if source == "128" else "scan"
        expected = estimates[source]["prediction"]["work"]["visible_scores"]
        if (control["stage"] != stage or type(control["scores"]) is not int
                or control["scores"] != expected):
            raise ValueError("Wrong selection control or source score count")
        for field in ("score_us", "select_us"):
            positive(control[field], field)
    ledgers = {}
    for k, sw in estimates.items():
        if set(schedules[k]) != {"P2", "P3"}:
            raise ValueError("Expected matched serialized and overlapped schedules")
        for name, data in schedules[k].items():
            architecture.replay_identity(data, int(k), study["andante"],
                                         positive(calibration["consumer_ms"][k], "consumer ms"),
                                         rate / hardware.peak_gbs, serialized=name == "P2")
            verify(data)
        verify_pair(schedules[k]["P2"], schedules[k]["P3"])
        control = calibration["selection"]["128" if k == "128" else "512"]
        sampled = sum(chunk["sample_tile_lanes"] for chunk in inputs["traces"][k]["chunks"])
        ledgers[k] = architecture.attribution(
            sw, schedules[k]["P2"], schedules[k]["P3"], control, sampled, hardware.mhz, rate)
    return ledgers


def evaluate(hardware, calibration, inputs):
    ledgers = compose(hardware, calibration, inputs)
    estimates = []
    for k, ledger in ledgers.items():
        for name, arm in ledger["arms"].items():
            if name in ("P2", "P3"):
                method = "calibrated_joint_replay"
            elif name in ("B0", "B1"):
                method = "calibrated_service"
            else:
                method = "analytical_counterfactual"
            spans = {span: arm[span] for span in architecture.SPANS}
            estimates.append(Prediction(k, name, method, spans))
    return estimates, ledgers
