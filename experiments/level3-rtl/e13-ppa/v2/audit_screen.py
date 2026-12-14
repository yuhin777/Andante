"""Audit managed screen records and report visible NLDM range excursions."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

from module_screen import SEALS, digest, write

AXES = "e0d247ec0b5a7e91bfacf6d7e139f78977c9b27bdbebd6e9415d329c015e19f7"


def read(path):
    return json.loads(path.read_text())


def require(condition, name):
    if not condition:
        raise ValueError(f"Review {name}")


def inventory(archive):
    tools = archive / "tools-t4"
    manifest = tools / "SHA256SUMS"
    require(digest(manifest) == SEALS["tools-t4"], manifest)
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        require(digest(tools / name) == expected, name)
    axes = archive / "preflight/axes.json"
    require(digest(axes) == AXES, axes)
    sys.path.insert(0, str(tools.resolve()))
    return read(axes), read(archive / "t4-native-receiver-a/reports/technology.json")


def query(src, axes):
    from paths import paths
    from closure_report import extrapolated
    from evidence import checks
    rows = {}
    for p in sorted(src.glob("*.rpt")):
        if p.stem in ("violations", "stress", "check_setup"):
            continue
        samples = rows[p.stem] = []
        for record in paths(p):
            points = extrapolated(record, axes)
            samples.append(dict(start=record["start"], end=record["end"], slack_ps=record["slack"],
                                arrival_ps=record["rows"][-1]["arrival"], arcs=points["checked_arcs"],
                                excursions=Counter(e["side"] for e in points["outside"]),
                                high=[e for e in points["outside"] if e["side"] == "high"]))
    require(rows.get("min") and rows.get("max"), "unfiltered paths")
    log = (src / "sta.log").read_text().splitlines()
    warnings = [s for s in log if s.startswith(("Error", "Warning"))]
    return dict(electrical=checks(src / "violations.rpt"), samples=rows, warnings=warnings,
                setup_checks=(src / "check_setup.rpt").read_text().splitlines())


def audit(root, axes, reference):
    from technology import IMAGE, same_technology, digest as file_digest
    run = read(root / "run.json")
    require(run["state"] == "succeeded" and run["exit_code"] == 0, root)
    require(run["environment"]["image_id"] == IMAGE and run["archive"]["status"] == "verified", root)
    for folder, group in (("logs", "logs"), ("artifacts", "files")):
        for path, meta in run["archive"][group].items():
            rel = Path(path)
            require(not rel.is_absolute() and ".." not in rel.parts, path)
            require(file_digest(root / folder / rel) == meta["sha256"], rel)
    src = root / "artifacts/reports"
    tech = read(src / "technology.json")
    require(same_technology(reference, tech), "tool or library identity")
    linked = (src / "link.json").is_file()
    config = read(src / ("link.json" if linked else "screen.json"))
    for name, expected in config["inputs"].items():
        require(run["source_files"][name]["sha256"] == expected, name)
    if "variants" in config:
        return {k: audit_graph(src / k, dict(config, **v), axes, tech, linked)["."]
                for k, v in config["variants"].items()}
    return audit_graph(src, config, axes, tech, linked)


def audit_graph(src, config, axes, tech, linked):
    if linked:
        groups = ["continuous", *config["routers"]]
    else:
        raw, cross = read(src / "logic.json"), read(src / "cross.json")
        local = read(src / "local8/buffers.json")
        h = hashlib.sha256()
        with gzip.open(src / "netlist.v.gz", "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        require(h.hexdigest() == raw["netlist_sha256"] == local["collapsed_sha256"], "raw map")
        require(cross["collapsed_sha256"] == local["netlist_sha256"], "receiver input")
        require(local["max_branch_fanout"] <= 8 and cross["max_branch_degree"] <= 8, "branch degree")
        area = raw["area_um2"] + (local["buffers"] + cross["buffers"]) * tech["area_um2"][local["buffer"]]
        require(abs(area - read(src / "summary.json")["area_um2"]) < 1e-5, "area")
        require(not [c for c in raw["cell_counts"] if c.startswith(("FAx", "HAx"))],
                "mapped cells affected by SIMPLE output-pin warnings")
        groups = ["."]
        if config.get("request_peer"):
            require(read(src / "request/summary.json")["simt_sha256"] == cross["netlist_sha256"],
                    "different SIMT graphs in request comparison")
            groups.append("request")
    return {g: query(src / g, axes) for g in groups}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    inventory_data = inventory(args.archive)
    args.dest.mkdir(exist_ok=True)
    for root in args.runs:
        checks = audit(root, *inventory_data)
        write(args.dest / (root.name + ".json"), checks)
        for name, result in checks.items():
            print(root.name, name, result["samples"]["max"][0]["slack_ps"],
                  result["electrical"]["counts"], len(result["setup_checks"]))
