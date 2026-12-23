"""Common file and process handling for the OpenBPU4 comparisons."""

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ARMS = {"native": "Baseline", "andante": "Andante"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
        return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


def table(path, rows):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def tools(*names, rv64=False):
    if rv64:
        prefix = os.environ.get("CROSS_COMPILE", "riscv64-unknown-elf-")
        names += tuple(prefix + cmd for cmd in ("gcc", "nm", "objcopy"))
    missing = [name for name in names if not shutil.which(name)]
    require(not missing, "Missing tools: " + ", ".join(missing))


def fresh(path):
    path = path.absolute()
    require(not path.is_symlink() and not path.exists(), f"Use a new output directory: {path}")
    require(not any(c.isspace() for c in str(path.resolve())), "Use paths without spaces")
    path.mkdir(parents=True)
    return path.resolve()


def run(*cmd, cwd=ROOT, env=None, stdout=None):
    print("+", shlex.join(list(map(str, cmd))), flush=True)
    settings = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for key, value in (env or {}).items():
        if value is None:
            settings.pop(key, None)
        else:
            settings[key] = str(value)
    subprocess.run(cmd, cwd=cwd, env=settings, stdout=stdout, check=True)


def rtl_hashes():
    manifest = "openbpu4/rtl/files.f"
    files = [manifest, *(ROOT / manifest).read_text().splitlines()]
    return {name: digest(ROOT / name) for name in files}


def provenance(out):
    """Bind the run to its implementation even in a source export."""
    head = None
    if (ROOT / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    save(out / "source.json", dict(head=head, rtl=rtl_hashes()))
