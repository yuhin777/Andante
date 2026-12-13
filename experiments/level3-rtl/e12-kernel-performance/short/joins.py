"""Read continuous launch completion times for the proposed two-row schedules."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import kernels


def measure(steps, events):
    """Tick zero precedes the first preload. Only a consumer join delivers output."""
    previous = 0
    completions = []
    for step, event in zip(steps, events, strict=True):
        if any(event[k] != value for k, value in step.items()):
            raise ValueError("wrong request, launch order or scan row count")
        end = event["tick"]
        if event["first_err"] != 0 or type(end) is not int or end <= previous:
            raise ValueError("failed join or discontinuous clock")
        if step["native"] or step["consume"]:
            completions.append(end)
        previous = end
    gaps = [b-a for a, b in zip(completions, completions[1:])]
    result = dict(total=previous, completed_at=completions)
    if len(completions) >= 4:
        result["interior"] = gaps[1:-1]
        result["interval"] = mean(result["interior"])
        if len(completions) == 4:
            result["forecast_8_requests"] = previous + 4 * result["interval"]
    return result


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def report(plan, traces):
    requests = len(plan["images"])
    expected = kernels.launches(requests)
    if (list(plan["images"]) != list(kernels.labels(requests)) or plan["rows"] != kernels.ROWS
            or plan["launches"] != expected or traces.keys() != expected.keys()):
        raise ValueError("incomplete or inconsistent plan or trace")
    digest = plan_digest(plan)
    config = traces["native"]["config_id"]
    if not config or any(t["config_id"] != config or t["plan_sha256"] != digest
                         for t in traces.values()):
        raise ValueError("trace configuration or plan mismatch")
    arms = {name: measure(steps, traces[name]["events"]) for name, steps in expected.items()}
    ratios = {}
    for metric in ("total", "interval", "forecast_8_requests"):
        if metric in arms["mixed"]:
            native, serial, mixed = (arms[k][metric] for k in ("native", "serial", "mixed"))
            ratios[metric] = dict(native_over_mixed=native/mixed, native_over_serial=native/serial,
                                  serial_over_mixed=serial/mixed)
    return dict(requests=requests, rows_per_request=kernels.ROWS, config_id=config,
                plan_sha256=digest, arms=arms, ratios=ratios)


def validate(short_plan, short, long_plan, long):
    """Check the four-request prediction without changing any coefficient."""
    varying = {"images", "launches", "min_scan_ddr_bytes"}
    if (short["requests"] != 4 or long["requests"] != 8
            or short["config_id"] != long["config_id"]
            or any(long_plan[k] != v for k, v in short_plan.items() if k not in varying)
            or any(long_plan["images"][k] != v for k, v in short_plan["images"].items())):
        raise ValueError("unmatched four- and eight-request runs")
    errors = {}
    for prediction, observation in (("forecast_8_requests", "total"), ("interval", "interval")):
        errors[observation] = {
            arm: values[prediction] / long["arms"][arm][observation] - 1
            for arm, values in short["arms"].items()}
        for ratio, value in short["ratios"][prediction].items():
            errors[observation][ratio] = value / long["ratios"][observation][ratio] - 1
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("--check", nargs=2, type=Path, metavar=("LONG_PLAN", "LONG_EVENTS"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    summary = report(plan, json.loads(args.events.read_text()))
    if args.check:
        other_plan = json.loads(args.check[0].read_text())
        other = report(other_plan, json.loads(args.check[1].read_text()))
        errors = validate(plan, summary, other_plan, other)
        summary = dict(anchor=summary, observed=other, relative_error=errors)
    print(json.dumps(summary, indent=2))
