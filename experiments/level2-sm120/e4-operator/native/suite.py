"""Stage the private-prefix operator files and verify their manifest."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
FILES = ("benchmark.py", "operator_input.py", "dispatch.py", "suite.py")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.name != "manifest.json"}


def bundle(sglang, directory):
    import stage
    if directory.exists():
        raise FileExistsError(directory)
    stage.stage(sglang, directory / "package4")
    for name in FILES:
        shutil.copy2(ROOT / name, directory / name)
    (directory / "manifest.json").write_text(json.dumps(inventory(directory), indent=2) + "\n")


def validate(directory):
    manifest = directory / "manifest.json"
    actual = inventory(directory)
    if actual != json.loads(manifest.read_text()) or not set(FILES) <= actual.keys():
        raise ValueError("Bundle changed. Stage a fresh package and recheck it.")
    return digest(manifest)


def check_board(uuid):
    import torch
    sys.path.insert(0, str(ROOT / "package4"))
    import capture
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one physical GPU")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode("measure", p.name, (p.major, p.minor), p.multi_processor_count,
                       str(p.uuid), uuid)
