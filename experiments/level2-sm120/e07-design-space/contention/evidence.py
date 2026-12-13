"""Read matched Q85 pairs from the E4 study.py reports. No E7 measurements."""

from math import isclose


def pair(data, heads, variant):
    """Translate one complete publication-router wave to two service parameters."""
    frame = 16 * (4 + heads // 2)
    solo, joint = ("D", "J") if heads == 64 else ("DH32", "H32")
    cases = data["cases"]
    a = cases["uniform-off85"]
    d, j = (cases[f"{variant}-{mode}"] for mode in (solo, joint))
    obs = data["comparisons"][variant]["observed"]
    if (heads, variant) not in ((64, "random"), (64, "sync"), (32, "random"), (32, "private")):
        raise ValueError("Unexpected E4 condition")
    identity = ("board_sha256", "app_sha256", "runtime_sha256", "observer_sha256",
                "manifest_sha256", "blocks_sha256")
    for case, mode, study in ((a, "off85", "uniform"), (d, solo, variant), (j, joint, variant)):
        if (case["case"] != mode or case["study"] != study or "ANDANTE_NETWORK" in case["switches"]
                or not case["numerics_pass"] or not case["launcher_pass"]
                or case["clock_domains_mhz"] != "2895:2895:2317:13801"
                or any(case[k] != a[k] for k in identity)):
            raise ValueError("Mismatched E4 inputs or failed launch")
    # D holds a Q1 grid. Only A and J have the same Q85 outputs.
    outputs = ("bf16_sha256", "lse_sha256", "native_bf16_sha256", "native_lse_sha256")
    if d["ctas"] != 2 or any(j[k] != a[k] for k in outputs):
        raise ValueError("Mismatched E4 grid or Q85 output identity")
    origin = a["first_issue"]
    overlap = j["scan"]["cycles"]
    if (not a["timing"]["passed"] or a["ctas"] != j["ctas"] or a["ctas"] != 170
            or d["first_issue"] != d["scan"]["finish"]
            or not origin == j["first_issue"] == d["scan"]["release"] == j["scan"]["release"]
            or not 0 < overlap == obs["overlap"] == obs["scan_finish"] <= j["active_cycles"]
            or j["active_cycles"] != obs["attention_finish"]
            or not isclose(obs["attention_ratio"], j["active_cycles"] / a["active_cycles"])
            or not isclose(obs["scan_ratio"], overlap / d["scan"]["cycles"])):
        raise ValueError("Expected simultaneous release and a scan contained in the wave")
    useful = 128 * 184320
    waits = []
    for case in (d, j):
        scan, sites = case["scan"], case["sites"]
        recurring = sum(s["recurring"] for s in sites)
        if ([s["sm"] for s in sites] != [i * 170 // 128 for i in range(128)]
                or scan["outstanding"] or scan["finish"] - origin != scan["cycles"]
                or scan["cycles"] != max(s["elapsed"] + s["skew"] for s in sites)
                or scan["producer_totals"]["recurring"] != recurring
                or any(s["recurring"] < 0 or s["initial"] < 0
                       or s["completed"] * frame != useful // 128
                       or s["issued"] != s["returned"] or s["issued"] != 34 * s["completed"]
                       or s["elapsed"] != s["initial"] + s["recurring"] + useful // 128
                       for s in sites)):
            raise ValueError("Incomplete or inconsistent DMA evidence")
        waits.append(recurring)
    if any((s["sm"], s["skew"]) != (t["sm"], t["skew"])
           for s, t in zip(d["sites"], j["sites"], strict=True)):
        raise ValueError("Changed SM assignment or launch skew")
    # The solo tail is outside the joint interval. The synchronized isolate
    # is pathological. Stress it with absolute joint gaps relative to v4.
    loss = (j["active_cycles"] - a["active_cycles"]) / overlap
    change = (waits[1] - waits[0]) / useful
    extra = waits[1] / useful if variant == "sync" else change
    if not 0 <= loss < 1 or extra < 0:
        raise ValueError("Unexpected sign. Review the chosen pair before transferring it.")
    return dict(heads=heads, variant=variant, solo_a=a["active_cycles"], joint_a=j["active_cycles"],
                solo_k=d["scan"]["cycles"], joint_k=overlap, overlap=overlap,
                attention_ratio=obs["attention_ratio"], scan_ratio=obs["scan_ratio"],
                useful_sm=useful, solo_recurring=waits[0], joint_recurring=waits[1],
                last_joint_gap=j["scan"]["last_gap_group"], signed_change=change,
                attention_loss=loss, extra_per_key_cycle=extra)
