#!/usr/bin/env python3
"""Check a source export before building the two Andante platforms."""
import os
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "openbpu4"
GPU = ROOT / "sm120"
SKIP = {".git", ".venv", "__pycache__", "build", "obj_dir", "results"}
SOURCES = {".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".py", ".sh", ".sv",
           ".svh", ".tcl", ".v", ".vh", ".S", ".inc", ".ld", ".mk"}
LINK = re.compile(r"\]\(([^\s)]+)\)")


def files():
    for root, dirs, names in os.walk(ROOT):
        dirs[:] = sorted(set(dirs) - SKIP)
        for name in sorted(names):
            if name != "AGENTS.md":
                yield Path(root) / name


def check_manifest(path):
    # Processor and K32 lists use checkout paths. Component suites use
    # the platform as their build root, including Vortex's external adapter.
    cwd = ROOT if path in (HW / "rtl/files.f", HW / "test/k32/files.f") else HW
    seen = set()
    for line in path.read_text().splitlines():
        item = line.strip()
        if not item or item.startswith(("#", "//")):
            continue
        source = (cwd / item).resolve()
        if not source.is_relative_to(HW) or not source.is_file():
            yield f"missing or external source {item}"
        if source in seen:
            yield f"duplicate source {item}"
        seen.add(source)
    if not seen:
        yield "empty HDL manifest"


def check(path):
    if path.suffix == ".md":
        for token in LINK.findall(path.read_text()):
            url = urlsplit(token)
            if url.scheme or url.netloc or not url.path:
                continue
            dest = (path.parent / unquote(url.path)).resolve()
            if not dest.is_relative_to(ROOT) or not dest.exists():
                yield f"missing local link {token}"
    if path.is_relative_to(HW) and path.suffix == ".f":
        yield from check_manifest(path)
    if path.name != "Makefile" and path.suffix not in SOURCES:
        return
    if not (path.is_relative_to(HW) or path.is_relative_to(GPU)):
        return
    # Catch literal path components, including pathlib joins and imports.
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if re.search(r"""(?:^|[/\s'"(])experiments(?:[/.'"]|\s+import\b)""", line):
            yield f"line {number} refers to an experiment source"


def main():
    errors = []
    for path in (HW / "rtl/files.f", HW / "sim/sim.sh", HW / "fpga/u250/build.sh",
                 HW / "asic/flow.py", HW / "kernels/csa/assemble.sh",
                 HW / "kernels/dots3/assemble.sh", GPU / "model/runtime/Makefile",
                 GPU / "kernels/csa/build.sh", GPU / "kernels/csa/index.cu", GPU / "test/test_prefill.py"):
        if not path.is_file():
            errors.append(f"Missing entry point {path.relative_to(ROOT)}")
    for path in files():
        errors.extend(f"{path.relative_to(ROOT)}: {message}" for message in check(path))
    if errors:
        print(*errors, sep="\n", file=sys.stderr)
        return 1
    print("PASS documentation paths, HDL file lists and platform source boundaries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
