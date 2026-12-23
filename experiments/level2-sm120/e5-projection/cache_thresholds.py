"""Paired latency margins, sampled parity crossings and deficit decomposition."""

from itertools import pairwise

import contention_sweep as v8
from tile_audit import same


METRICS = (*v8.RATIOS, "best_native_over_async")


def sign(value):
    return (value > 1.) - (value < 1.)


def brackets(values):
    """Record all sampled transitions, including recoveries and equality."""
    changes = [(a, b) for a, b in pairwise(values) if sign(a[1]) != sign(b[1])]
    if not changes:
        position = {-1: "below", 0: "at", 1: "above"}[sign(values[0][1])]
        yield f"{position}_at_all_samples", 0, values[0], values[-1]
    for a, b in changes:
        yield "loss_of_margin" if a[1] > b[1] else "recovery", len(changes), a, b


def thresholds(records, curves, offset):
    """No interpolation. A median bracket compares medians of paired ratios.

    Latency margins are signed. A positive value is additional time that can
    be charged to this denominator while this comparison's numerator is fixed.
    Bandwidth and K perturbations re-simulate both modeled schedules.
    """
    base = records["nominal"]
    for metric in METRICS:
        if base[metric] == "":
            continue
        for axis, points in curves.items():
            start = base["key_external_share"] if axis == "k_external" else 0.
            values = [(start, base[metric], 0., 0.)]
            for x, label in points.items():
                row = records[label]
                # Concurrent traffic only affects Async. Other scenarios
                # change the byte budget of both schedules by the same amount.
                fixed = metric == "native_over_serial" and axis in ("hit_loss", "persistent_loss")
                values.append((x, row[metric], 0. if fixed else row["delta_dram_bytes"],
                               0. if fixed else row["delta_dram_pct"]))
            for status, count, a, b in brackets(values):
                yield dict(profile=base["profile"], length=base["length"], batch=base["batch"],
                           offset=offset, metric=metric, nominal=base[metric],
                           latency_slack_us=base[metric + "_slack_us"],
                           latency_slack_pct=100 * (base[metric] - 1),
                           axis=axis, status=status, transitions=count,
                           left_pct=100*a[0], right_pct=100*b[0], left_ratio=a[1], right_ratio=b[1],
                           left_extra_dram_bytes=a[2], right_extra_dram_bytes=b[2],
                           left_extra_dram_pct=a[3], right_extra_dram_pct=b[3],
                           minimum_sampled_ratio=min(t[1] for t in values))


def parts(row, metric):
    numerator, arm = metric.split("_over_")
    ref, duration = row[numerator + "_us"], row[arm + "_us"]
    solo, control = row["main_solo_us"], row["dispatch_us"]
    wait = row[arm + "_main_joint_us"]
    outside = duration - solo - wait - control
    return dict(ref_us=ref, duration_us=duration, solo_main_us=solo, main_joint_us=wait,
                outside_main_us=outside, control_us=control, deficit_us=duration-ref)


def loss_detail(group, reference, metric, old, nominal):
    """Use the offset producing this median, including for the timing bridge."""
    i = sorted(range(len(group)), key=lambda j: group[j][metric])[1]
    r, ref = group[i], reference[i]
    a, b = parts(r, metric), parts(ref, metric)
    delta = {f: a[f] - b[f] for f in a}
    same(delta["deficit_us"], delta["solo_main_us"] + delta["main_joint_us"]
         + delta["outside_main_us"] + delta["control_us"] - delta["ref_us"], "Timing bridge")
    return dict(scenario=r["scenario"], profile=r["profile"], length=r["length"], batch=r["batch"],
                offset=r["offset"], metric=metric, ratio=r[metric], v7_median=old[metric],
                v8_median=nominal[metric], comparison=ref["scenario"], **a,
                **{"delta_" + k: value for k, value in delta.items()})


def analyze(points, groups, curves, limits, losses):
    """Flag each regression in the summary and trace every median below one."""
    nominal, old = points["nominal"], points["v7"]
    for label, point in points.items():
        available = [m for m in METRICS if point[m] != ""]
        for name, baseline in (("v7", old), ("v8", nominal)):
            # Ignore roundoff when classifying a change, never when reporting a ratio.
            point["regressions_vs_" + name] = " ".join(
                m for m in available if point[m] < baseline[m] - 1e-10)
            point["new_losses_vs_" + name] = " ".join(
                m for m in available if point[m] < 1 <= baseline[m])
        comparison = "v7" if label == "nominal" else "nominal"
        for metric in available:
            if point[metric] < 1:
                losses.append(loss_detail(groups[label], groups[comparison], metric, old, nominal))
    for i, offset in enumerate(v8.OFFSETS):
        limits.extend(thresholds({name: group[i] for name, group in groups.items()}, curves, offset))
    limits.extend(thresholds(points, curves, "median"))


def extrema(label, points):
    """Retain the worst shape in each scope, including competitive anchors."""
    for row in v8.ranges(label, points):
        row["evidence"] = basis(label)
        scope = row["scope"]
        subset = [r for r in points if scope == "all" or (scope == "multi" and r["batch"] > 1)
                  or (scope == "multi_anchor" and r["batch"] == v8.BATCHES[r["length"]])]
        for metric in METRICS:
            worst = min((r for r in subset if r[metric] != ""), key=lambda r: r[metric])
            row[metric + "_worst"] = f"{worst['profile']}/{worst['length']}/B{worst['batch']}"
            row[metric + "_new_losses_vs_v8"] = sum(
                metric in r["new_losses_vs_v8"].split() for r in subset)
        yield row


def basis(label):
    if label == "m0":
        return "Ideal control with private links"
    if label in ("nominal", "per_source", "equal_client", "v7"):
        return "Model comparison with frozen solo proxies"
    if label in ("target_ports", "target_ports_post"):
        return "Substitute measured read rates only"
    if label == "k_quad":
        return "Transfer the four-neighbor scan proxy"
    if label == "transfer":
        return "External hit-loss sensitivity only"
    if label in ("fewer_misses", "fewer_hits"):
        return "Assumed cross-device read variation"
    return "Counterfactual stress"
