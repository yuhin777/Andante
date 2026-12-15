"""Pin and check the V2 ASAP7 library and tools before opening a design."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

IMAGE = "sha256:e4e71714221bbabba09242c03d3c093af07f6231d4a76de17ecc6408061c6802"
IMAGE_ROOT = Path("/OpenROAD-flow-scripts")
ORFS = Path(os.environ.get("OB4_ORFS", IMAGE_ROOT))
if not ORFS.is_absolute():
    raise ValueError("Use an absolute path for the private tool package")
NLDM = ORFS / "flow/platforms/asap7/lib/NLDM"
TOOLS = ORFS / "tools/install"
YOSYS = TOOLS / "yosys/bin/yosys"
SLANG = TOOLS / "yosys/share/yosys/plugins/slang.so"
STA = TOOLS / "OpenROAD/bin/sta"
LIBRARIES = {
    "AO": "fe9f1c18e88ab129d63ad82adc256f3a85c7e38e47dabbe0a96749b41087dea1",
    "INVBUF": "8d6db2c2f83c3c162be54a5e102b2d379fcaaaef2db5f0b1d4152c395d01fea1",
    "OA": "bbe6d904d58c7367de1ed7639e4eae386c65fa0a5af26ae62dc5e4e2ec52b08b",
    "SIMPLE": "073ac4b6b08f272b6953b0ad54d1d9743767a7d15a0e2964ed86cf44c3dbe00e",
    "SEQ": "57a0b403485b99ebd676942af4673ac086b86c7c75fbdc3e5c0038501dd22ba3",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def same_technology(actual, reference):
    """Compare all recorded fields except Python's compiler stamp and build date."""
    if not actual.get("tools") or not actual.get("sha256"):
        return False
    def normalize(d):
        return dict(d, python=d["python"].split()[0])
    return normalize(actual) == normalize(reference)


def libraries(root, unpack=None):
    hashes, areas = {}, {}
    for kind, expected in LIBRARIES.items():
        path, = root.glob(f"asap7sc7p5t_{kind}_RVT_TT_nldm_2*.lib*")
        if digest(path) != expected:
            raise ValueError(f"Liberty identity changed: {path}")
        hashes[path.name] = expected
        data = (gzip.open if path.suffix == ".gz" else open)(path, "rt")
        with data:
            content = data.read()
        header, *cells = content.split("\n  cell (")
        for field in ('nom_voltage : 0.7;', 'nom_temperature : 25;', 'nom_process : 1;',
                      'time_unit : "1ps";', 'current_unit : "1mA";', 'voltage_unit : "1V";',
                      'capacitive_load_unit (1,ff);', 'leakage_power_unit : "1pW";',
                      f'default_max_transition : {4000 if kind == "SIMPLE" else 320};', 'default_operating_conditions : PVT_0P7V_25C;'):
            if field not in header:
                raise ValueError(f"{path} missing {field}")
        for block in cells:
            name = block.split(")", 1)[0]
            match = re.search(r"\barea\s*:\s*([0-9.]+)", block)
            if name in areas or not match or float(match[1]) <= 0:
                raise ValueError(f"Invalid or repeated cell {name}")
            areas[name] = float(match[1])
        if unpack is not None:
            (unpack / f"{kind}.lib").write_text(content)
    if len(areas) != 202:
        raise ValueError(f"Unexpected cell inventory {len(areas)}")
    return dict(sha256=hashes, area_um2=areas, process="ASAP7 RVT TT NLDM",
                voltage_v=0.7, temperature_c=25,
                default_max_transition_ps={k: 4000 if k == "SIMPLE" else 320 for k in LIBRARIES},
                units=["ps", "fF", "pW", "mA", "V"])


def audit(out, work):
    info = libraries(NLDM, work)
    info.update(expected_image=IMAGE, python=sys.version,
                tools={str(IMAGE_ROOT/p.relative_to(ORFS)): digest(p) for p in
                       (YOSYS, YOSYS.with_name("yosys-abc"), SLANG, STA)})
    if ORFS != IMAGE_ROOT:
        save(out/"runtime.json", dict(root=str(ORFS), container=False, interpreter=sys.executable,
                                     source_image=IMAGE, python=sys.version))
    for name, args in [("yosys", [YOSYS, "-V"]), ("sta", [STA, "-version"]),
                       ("abc", [YOSYS.with_name("yosys-abc"), "-c", "version"])]:
        info[name] = subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    probe = [YOSYS, "-Q", "-m", SLANG, "-p", "help read_slang"]
    slang = subprocess.check_output(probe, text=True)
    if "read_slang" not in slang or "No such command" in slang:
        raise ValueError("slang plugin unavailable")
    (out / "slang.log").write_text(slang)
    script = out / "units.tcl"
    script.write_text("".join(f"read_liberty {work}/{k}.lib\n" for k in LIBRARIES)
                      + "report_units\nhelp report_activity_annotation\nhelp report_check_types\n")
    with (out / "units.log").open("w") as log:
        subprocess.run([STA, "-no_init", "-exit", script], stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    save(out / "technology.json", info)
    print(info["yosys"], info["sta"], info["abc"], len(info["area_um2"]))
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views", type=Path, help="Library validation only, without tools")
    args = p.parse_args()
    if args.views:
        libs = libraries(args.views)
        print(libs["process"], len(libs["area_um2"]), libs["units"])
    else:
        Path("reports").mkdir()
        Path("work").mkdir()
        audit(Path("reports"), Path("work"))
