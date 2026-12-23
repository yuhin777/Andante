"""Check paired E14 evidence and report distinct device, command and transfer ratios."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from reduce import measure, require


def compare(fixture, runs):
    profile = fixture["profile"]
    rows = {}
    for mode, (log, image) in runs.items():
        row = measure(log, profile, image["mhz"])
        arm = {"native": "native", "serial": "andante", "mixed": "andante"}[mode]
        require(row["mode"] == mode and image["arm"] == arm and image["verified"] is True,
                "wrong arm or unverified image")
        require(row["transport"]["image"] == image["uuid"] and
                int(row["transport"]["bank"]) == image["bank"], "wrong CU or DDR bank")
        require(row["history"] == fixture["history"] and row["requests"] == fixture["requests"] and
                int(row["meta"]["bytes"]) == fixture["request_bytes"] * fixture["requests"],
                "fixture shape mismatch")
        rows[mode] = row
    a, b = rows["native"], rows["mixed"]
    require(a["meta"] == b["meta"] and a["mhz"] == b["mhz"] and
            a["transport"]["device"] == b["transport"]["device"] and
            runs["native"][1]["interface"] == runs["mixed"][1]["interface"] and
            a["transport"]["image"] != b["transport"]["image"], "unmatched pair")
    ratios = {k: a[k]/b[k] for k in ("device_cycles", "commands_seconds", "data_seconds")}
    if "serial" in rows:
        serial = rows["serial"]
        require(runs["serial"][1] == runs["mixed"][1] and
                serial["transport"]["device"] == b["transport"]["device"] and
                serial["meta"] == b["meta"], "serial control requires the same device, image and work")
        ratios.update(hardware=a["commands_seconds"]/serial["commands_seconds"],
                      scheduling=serial["commands_seconds"]/b["commands_seconds"])
    one = a.get("single_command", False)
    require(all(row.get("single_command", False) == one for row in rows.values()),
            "different launch policies")
    require(not one or "serial" in rows, "incomplete single-command comparison")
    if a["requests"] == 6 and not one:
        ratios.update(observed=b["requests_per_s"]/a["requests_per_s"],
                      active=b["active_requests_per_s"]/a["active_requests_per_s"])
    return dict(profile=profile, history=fixture["history"], requests=fixture["requests"],
                input_sha256=fixture["input_sha256"], speedup=ratios, **rows)


def collect(fixture, native, mixed, serial=None):
    """Each arm contains a board log, image record, E12 audit and input manifest."""
    runs = {}
    roots = {"native": native, "mixed": mixed}
    if serial is not None:
        roots["serial"] = serial
        digests = {}
        for name, root in roots.items():
            with (root/"raw/output.bin").open("rb") as fp:
                digests[name] = hashlib.file_digest(fp, "sha256").hexdigest()
                require(fp.seek(0, 2) == fixture["requests"] * fixture["request_bytes"] and
                        digests[name] == (root/"output.sha256").read_text().split()[0],
                        "incomplete or corrupted readback")
        require(digests["serial"] == digests["mixed"], "serial/async DDR mismatch")
    for mode, root in roots.items():
        runs[mode] = ((root/"board.log").read_text().splitlines(),
                      json.loads((root/"image.json").read_text()))
    for file in ("inputs.sha256", "images.json", "host.sha256"):
        require(len({(root/file).read_bytes() for root in roots.values()}) == 1, "different "+file)
    host = (native/"host.sha256").read_text().splitlines()
    require(len(host) == 2 and all(re.fullmatch(r"[0-9a-f]{64}  .+", line) for line in host) and
            {Path(line[66:]).name for line in host} == {"board", "host.cpp"}, "invalid host manifest")
    audit = json.loads((native/"images.json").read_text())
    lines = (native/"inputs.sha256").read_text().splitlines()
    files = {str(Path(x[66:])): x[:64] for x in lines}
    require(len(files) == len(lines) and fixture["input_sha256"] == files["input.bin"] and
            fixture["layout_sha256"] == files["layout.h"], "input digest mismatch")
    result = compare(fixture, runs)
    for mode in runs:
        for launch in result[mode]["launches"]:
            name = launch["name"]
            require(name in audit["images"] and
                    files[name+"/code.bin"] == audit["images"][name]["sha256"],
                    "unknown or changed program")
            if result[mode].get("single_command"):
                image = audit["images"][name]
                require(audit["input_sha256"] == files["input.bin"] and
                        audit["layout_sha256"] == files["layout.h"] and
                        image["expected_ctas_per_hart"] == int(launch["ctas"]) and
                        image["scan_rows"] == int(launch["rows"]), "batch plan mismatch")
            if not name.startswith("scan"):
                require(files[name+"/main.bin"] == audit["main"], "different Main code")
    result["main_sha256"] = audit["main"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("--serial", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(json.loads(args.fixture.read_text()), args.native, args.mixed, args.serial),
                     indent=2, allow_nan=False))
