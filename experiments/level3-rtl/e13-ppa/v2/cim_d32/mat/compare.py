"""Separate access, arithmetic, layout and internal-read contrasts."""
import json
from pathlib import Path
import sys


def load(p):
    return json.loads(p.read_bytes())


def first_key(macro, basis):
    """First-order pin reload. Preserve the held-circuit comparison by cut."""
    old = load(basis/"spice/paired.json")["first_key_fj"]
    new = load(macro/"fused/charges.json")
    out = {}
    for w in ("csa", "dots3"):
        cuts = old[w]["cuts"]
        out[w] = {}
        for stage in ("direct", "quad"):
            scores = {}
            for name, data in cuts.items():
                mode = stage + ("_three" if name == "raw" else "_pp")
                read = data["adjusted_fj"] - data["gate_fj"] - data["cap_population_fj"]
                digital = 1000*new[mode][w]["charged_directional_pj"]
                scores[name] = read + digital
            for name in ("sense","split","clamp"):
                assert abs(scores[name]-scores["near"]
                           - cuts[name]["vs_near"]["adjusted_delta_fj"]) < 1e-6
            out[w][stage] = scores
    return out


def contrast(cases, wires, w, mem):
    def subtotal(arch, scheme="h1", pins=None):
        row = cases[f"{arch}_{w}_{scheme}"]
        net = wires[arch+"-"+pins][w+"_"+scheme]["total"] if pins else 0.
        return row[mem]["subtotal_fj"]+net

    d = "direct_three"
    seq = [
        ("ordinary_held", "held_c12", "u1"),
        ("factor", "held_factored", "u1"),
        ("select", "held_three", "u1"),
        ("mask_logic", "held_mask", "u1"),
        ("mask_read", "held_mask", "h1"),
        ("quad_factor", "quad", "h1"),
        ("quad_select", "quad_three", "h1"),
        ("direct_factor", "direct", "h1"),
        ("direct_select", d, "h1")
    ]
    table = {name:subtotal(arch, mode) for name, arch, mode in seq}
    mask = table["mask_read"]
    budget = {}
    for mode in ("h1", "h2", "h4", "p1", "u1"):
        m = cases[d+"_"+w+"_"+mode]["m"]
        x = subtotal(d, mode, "mirror")
        delta = x - subtotal(d, "h1", "mirror")
        budget[mode] = dict(local_with_wire=x, delta=delta,
                            extra_per_access=delta/(1-1/m) if m > 1 else None)
    edge = {a:{p:subtotal(a, "h1", p) for p in ("opposite", "beside", "mirror")}
            for a in ("quad_three",d)}
    return dict(excluding_wire=table, direct_vs_mask=table["direct_select"]/mask-1,
                gate_fraction=cases[d+"_"+w+"_h1"]["gate_fj"]/table["direct_select"],
                direct_mirror=budget, pin_layout=edge)


if __name__ == "__main__":
    root, basis = map(Path, sys.argv[1:])
    cases = load(root/"ledger.json")["cases"]
    wires = load(root/"wires.json")
    totals = {k:{w:contrast(cases,wires,w,k) for w in ("csa","dots3")}
              for k in ("6T_16","6T_128","8T_16","8T_128")}
    print(json.dumps(dict(units="fJ/useful D32 except fractions",
                          first_key_reload=first_key(root.parent,basis),
                          first_four_keys=totals), indent=2, allow_nan=False))
