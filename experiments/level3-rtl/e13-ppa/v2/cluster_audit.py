"""Check a managed cluster run, area, repair lineage, timing contract and path cohorts."""
import argparse
from collections import Counter
import gzip
import hashlib
from pathlib import Path
import re
import tarfile

from audit_screen import inventory, query, read, require
from cluster_screen import queries
from module_screen import write


def sha(path, compressed=False):
    h = hashlib.sha256()
    with (gzip.open if compressed else open)(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def check_transfer(root, record, bundle, allow_sparse, prefix):
    require(record["state"] == "succeeded" and record["exit_code"] == 0 and
            record["archive"]["status"] == "verified", "managed terminal state")
    require(record["source_files"][bundle.name]["sha256"] == sha(bundle), "input archive")
    omitted = []
    for sub, key in (("logs", "logs"), ("artifacts", "files")):
        for name, meta in record["archive"][key].items():
            if key == "files" and prefix and not name.startswith(prefix):
                continue
            rel = Path(name)
            require(not rel.is_absolute() and ".." not in rel.parts, name)
            f = root / sub / rel
            if not f.is_file() and allow_sparse and key == "files" and name.endswith(
                    (".v.gz", "/map.log.gz", "/area.txt")):
                omitted.append(name)
            else:
                require(sha(f) == meta["sha256"], str(f))
    return omitted


def check_input(bundle, reports, arm):
    import json
    with tarfile.open(bundle) as tgz:
        members = {str(Path(m.name)): m for m in tgz if m.isfile()}

        def raw(name):
            return tgz.extractfile(members[name]).read()

        require(raw("SHA256SUMS") == (reports / "inputs.sha256").read_bytes(), "source manifest")
        for line in raw("SHA256SUMS").decode().splitlines():
            expected, name = line.split(maxsplit=1)
            require(hashlib.sha256(raw(name)).hexdigest() == expected, name)
        release = read(reports / "release.json")
        require(json.loads(raw("bound/" + arm + ".json")) == release, "bound release")
        require(raw("cluster_screen.py") == (reports / "cluster_screen.py").read_bytes(),
                "driver identity")
    require(release["parameters"] == dict(NUM_CORES=2, DOT_P=2, L2_BYTES=131072,
            ENABLE_K32=1, ENABLE_DIRECT=1, ENABLE_VEC=1, ENABLE_IDX=0,
            ENABLE_FOLD=int(arm == "andante"), ATTENTION_ONLY=1), "attention parameters")
    return release["git_sha"]


def check_logic(root, run, src, census, revision, tech, prefix):
    raw = read(src / census["arm"] / "logic.json")
    buf, local, cross = [read(src / (n + ".json")) for n in ("buffers", "local8", "cross")]
    ram = read(src / "storage.json")
    count = {"native": 110, "andante": 142}[census["arm"]]
    require(count == raw["macro_instances"] == census["bank_count"] == ram["bank_count"], "banks")
    require(census["cell_count"] == raw["digital_cells"] + count + buf["buffers"], "cell census")
    require(census["git_sha"] == raw["git_sha"] == buf["git_sha"] == revision, "revision")
    require(buf["source_sha256"] == raw["netlist_sha256"] ==
            local["source_sha256"] == local["collapsed_sha256"], "local rollback")
    require(buf["local8_sha256"] == local["netlist_sha256"] ==
            cross["source_sha256"] == cross["collapsed_sha256"], "receiver rollback")
    require(buf["netlist_sha256"] == cross["netlist_sha256"] and
            buf["buffers"] == local["buffers"] + cross["buffers"], "buffer accounting")
    require(local["max_branch_fanout"] <= 8 and cross["max_branch_degree"] <= 8, "branch limits")
    for name, key, source in (("graphs/netlist.v.gz", "mapped", raw),
                              ("graphs/local8/netlist.v.gz", "local", local),
                              ("cross.v.gz", "repaired", cross)):
        require(run["archive"]["files"][prefix + name]["sha256"] == census[key + "_sha256"], name)
        graph = root / "artifacts" / prefix / name
        if graph.is_file():
            require(sha(graph, compressed=True) == source["netlist_sha256"], "expanded " + name)
    repair_area = buf["buffers"] * tech["area_um2"][buf["buffer"]]
    require(abs(census["logic_um2"] - raw["area_um2"] - repair_area) < 1e-5, "logic area")
    require(abs(census["macro_um2"] - ram["scenarios"]["nominal"]["area_um2"]) < 1e-5, "RAM area")
    return dict(census=census, total_um2=census["logic_um2"] + census["macro_um2"],
                local_buffers=local["buffers"], receiver_buffers=cross["buffers"],
                buffer_um2=repair_area, flops=raw["flops"], banks=ram["counts"],
                affected_adder_types=[k for k in raw["cell_counts"] if k.startswith(("FAx", "HAx"))])


def check_timing(src, axes, period):
    from paths import paths, summarize
    require(sha(src / "interface.lib") ==
            "e3aa3bf945dfa766c62ae962e73cf62a7cbc48ce16a551bb45c1b84388d1976b", "SRAM view")
    require(sha(src / "timing.tcl") ==
            "c8d1c5b5fb1ba00c9445d9c2cd1cc64f1ce09d45fff872e606064a381dcf45bb", "base constraints")
    script = queries((src / "timing.tcl").read_text()) + '\nputs "SCREEN_DONE"\n'
    if period == 5000:
        script = script.replace("-period 2000", "-period 5000").replace(
            "-group_path_count 100 ", "-group_path_count 10 ")
    require((src / "screen.tcl").read_text() == script, "actual STA script")
    log = (src / "sta.log").read_text()
    require(all(k in log for k in ("IO_BITS 975 11638", "GLOBAL_PATHS_DONE", "LIBRARY_CHECKS_DONE",
                                    "SCREEN_DONE")) and "Error" not in log, "STA markers")
    checks = query(src, axes)
    result = dict(period_ps=period, checks=checks, paths={}, tns_ps={}, cohorts={})
    for mode in ("max", "min"):
        for prefix in ("", "reg_", "in_", "ports_"):
            require(checks["samples"][prefix + mode], "missing " + prefix + mode)
        worst, = re.findall(r"^worst slack " + mode + r" ([-.0-9]+)$", log, re.M)
        tns, = re.findall(r"^tns " + mode + r" ([-.0-9]+)$", log, re.M)
        require(abs(float(worst) - checks["samples"][mode][0]["slack_ps"]) < .001, "slack")
        result["tns_ps"][mode] = float(tns)
    for name, samples in checks["samples"].items():
        file = src / (name + ".rpt")
        if not samples:
            require("No paths found" in file.read_text(), "empty " + name)
            continue
        traces = list(paths(file))
        result["paths"][name] = summarize(traces[0], period=period)
        if name in ("max", "min"):
            families = Counter((r["start"].rpartition("/")[0], r["end"].rpartition("/")[0])
                               for r in traces)
            result["cohorts"][name] = [[a, b, n] for (a, b), n in families.most_common()]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "bundle", "run", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--arm", choices=("native", "andante"), help="Paired run subdirectory")
    p.add_argument("--reports-only", action="store_true")
    p.add_argument("--historical-5ns", action="store_true")
    args = p.parse_args()
    run = read(args.run / "run.json")
    prefix = args.arm + "/" if args.arm else ""
    missing = check_transfer(args.run, run, args.bundle, args.reports_only, prefix)
    axes, reference = inventory(args.archive)
    from technology import IMAGE, same_technology
    src = args.run / "artifacts" / prefix / "reports"
    tech = read(src / "technology.json")
    require(run["environment"]["image_id"] == IMAGE and same_technology(tech, reference),
            "binary or library change")
    census = read(src / "census.json")
    require(not args.arm or args.arm == census["arm"], "arm folder")
    revision = check_input(args.bundle, src, census["arm"])
    result = check_logic(args.run, run, src, census, revision, tech, prefix)
    result.update(check_timing(src, axes, 5000 if args.historical_5ns else 2000))
    result["omitted"] = missing
    write(args.output, result)
    print(census["arm"], revision, result["total_um2"], result["paths"]["max"]["slack"],
          result["paths"]["min"]["slack"], result["checks"]["electrical"]["counts"],
          len(result["checks"]["setup_checks"]), len(missing))


if __name__ == "__main__":
    main()
