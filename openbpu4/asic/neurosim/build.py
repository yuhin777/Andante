"""Fetch only hash-pinned NeuroSim components. Patch and build a private copy."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "source.json").read_text())
RAW = f"https://raw.githubusercontent.com/neurosim/NeuroSim/{LOCK['commit']}/{LOCK['subdir']}"
PATCHES = {
    "Param.cpp": [
        ("technode = 1;", "technode = 7;"),
        ("memcelltype = 4;", "memcelltype = 1;"),
        ("numColMuxed=numColPerSynapse;", "numColPerSynapse = 1;\n\tnumColMuxed=numColPerSynapse;"),
        ("synchronous = true;", "synchronous = false;"),
        ("validated = true;", "validated = false;"),
    ],
    "RowDecoder.cpp": [("if (numColInv > 0)", "if (numInvPerCol > 0)")],
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def adapter_sha256():
    """Bind a catalog to the local driver and pricing sources even in a Git-free export."""
    return {name: digest((ROOT.parent / name).read_bytes()) for name in (
        "memory.py", "neurosim/banks.py", "neurosim/build.py",
        "neurosim/circuit.cpp", "neurosim/source.json")}


def prepare(work, source):
    """Keep the downloaded source and all CC BY-NC notices out of the repository."""
    patched = {}
    for name, expected in LOCK["sha256"].items():
        if source is None:
            with urlopen(f"{RAW}/{name}", timeout=60) as response:
                data = response.read()
        else:
            data = (source / name).read_bytes()
        if digest(data) != expected:
            raise ValueError(f"NeuroSim SHA-256 mismatch for {name}")
        for old, new in PATCHES.get(name, []):
            if data.count(old.encode()) != 1:
                raise ValueError(f"Unexpected patch site in {name}")
            data = data.replace(old.encode(), new.encode())
        (work / name).write_bytes(data)
        patched[name] = digest(data)
    return patched


def compile_model(work, source, out):
    patched = prepare(work, source)
    (work / "circuit.cpp").write_bytes((ROOT / "circuit.cpp").read_bytes())
    cxx = os.environ.get("CXX", "c++")
    cmd = [cxx, "-std=c++17", "-O1", "-ffp-contract=off", "-o", "circuit",
           "circuit.cpp", *sorted(f for f in patched if f.endswith(".cpp"))]
    provenance = {
        "source": LOCK, "changes": PATCHES, "patched_sha256": patched, "compile": cmd,
        "compiler": subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
        "adapter_sha256": adapter_sha256(),
    }
    (out / "build.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with (out / "compile.log").open("w") as log:
        subprocess.run(cmd, cwd=work, check=True, stdout=log, stderr=subprocess.STDOUT)
    return work / "circuit"
