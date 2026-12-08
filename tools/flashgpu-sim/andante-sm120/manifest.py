"""Bind simulator controls to one original SM120a PTX/cubin image pair."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


FORMS = {
    "submit": ("mov.u32", "u32", r"%r\d+"),
    "wave_sync": ("cvt.u32.u64", "u64", r"%rd\d+"),
}


def sites(data, entry):
    # cuobjdump emits ASCII PTX. Count bytes, including blank lines and CRs.
    text = data.decode("ascii")
    for directive in (".version 9.2", ".target sm_120a", ".address_size 64"):
        if directive not in text.splitlines():
            raise ValueError(f"Expected {directive}")
    # The marked module owns the reassigned K64 paths for its full lifetime.
    # Check device functions too. An unmarked CSA image still uses native K64.
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    if re.search(r"\bmma(?:\.[a-zA-Z0-9_:]+)*\.m16n8k64\b", code):
        raise ValueError("Native K64 is reserved by the Andante indexer")
    declarations = list(re.finditer(r"\.(entry|func)\s+([^\s(]+)\s*\(", text))
    starts = [d for d in declarations if d[1] == "entry" and d[2] == entry]
    if len(starts) != 1:
        raise ValueError("Missing or ambiguous entry")
    start = starts[0].end()
    end = next((d.start() for d in declarations if d.start() >= start), len(text))
    if text.count("andante_idx_") != len(FORMS):
        raise ValueError("Expected one labeled site per control")
    result = []
    for tag, (opcode, typ, reg) in FORMS.items():
        pattern = (rf"(?m)^\s*andante_idx_{tag}:\s*"
                   rf"(?P<site>(?:(@!?%p\d+)\s+)?{re.escape(opcode)}\s+"
                   rf"(%r\d+)\s*,\s*({reg})\s*;)[ \t]*$")
        matches = list(re.finditer(pattern, text[start:end]))
        if len(matches) != 1:
            raise ValueError(f"Missing, ambiguous or ill-typed {tag}")
        m = matches[0]
        offset = start + m.start("site")
        result.append(dict(operation="idx." + tag.replace("_", "."),
                           offset=offset, line=data.count(b"\n", 0, offset) + 1,
                           predicate=m[2] or "-", dst=["u32", m[3]], src=[typ, m[4]]))
    return result


def image(binary, entry, selected=None):
    if not re.fullmatch(r"[a-zA-Z_$][\w$]*", entry, re.ASCII):
        raise ValueError("Invalid entry name")
    cuda = os.environ.get("CUDA_INSTALL_PATH")
    tool = str(Path(cuda) / "bin/cuobjdump") if cuda else "cuobjdump"
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("-xptx", "-xelf"):
            subprocess.run([tool, kind, "all", str(binary.resolve())], cwd=tmp,
                           check=True, stdout=subprocess.DEVNULL)
        modules = [p.read_bytes() for p in Path(tmp).glob("*.sm_120a.ptx")
                   if b"andante_idx_" in p.read_bytes()]
        cubins = [p.read_bytes() for p in Path(tmp).glob("*.sm_120a.cubin")
                  if b".text." + entry.encode("ascii") + b"\0" in p.read_bytes()]
    if len(modules) != 1 or len(cubins) != 1:
        raise ValueError("Expected one marked PTX and one matching cubin")
    if selected and selected.read_bytes() != modules[0]:
        raise ValueError("The simulator selected different PTX")
    return dict(entry=entry, ptx=hashlib.sha256(modules[0]).hexdigest(),
                cubin=hashlib.sha256(cubins[0]).hexdigest(), sites=sites(modules[0], entry))


def verify(doc, binary, selected):
    bound = doc["image"]
    if bound != image(binary, bound["entry"], selected):
        raise ValueError("Stale Andante marker manifest")
    grid = doc["schedule"]
    controls = [doc[k] for k in ("rows", "slots", "panels")]
    if not all(type(x) is int and 0 < x <= 8 for x in controls):
        raise ValueError("Invalid dispatch parameters")
    feedback = doc.get("peer_feedback", False)
    if not isinstance(feedback, bool):
        raise ValueError("peer_feedback must be a boolean")
    print(bound["entry"], *controls, int(feedback))
    for site in bound["sites"]:
        print(site["line"], site["predicate"], site["dst"][1], site["src"][1])
    if grid == "b32":
        print("b32")
        return
    if not isinstance(grid, list) or not grid or not 1 <= len(grid[0]) <= 170:
        raise ValueError("Invalid grid")
    print("grid", len(grid), len(grid[0]))
    for wave in grid:
        if len(wave) != len(grid[0]):
            raise ValueError("Changing grid size")
        for assignment in wave:
            if len(assignment) != 3 or not all(type(v) is int and 0 <= v < 2**32
                                                for v in assignment):
                raise ValueError("Expected unsigned [pair, peer, role]")
            print(*assignment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("binary", type=Path)
    create.add_argument("entry")
    create.add_argument("output", type=Path)
    create.add_argument("--schedule", required=True, help="JSON schedule file or b32")
    create.add_argument("--rows", type=int, default=8)
    create.add_argument("--slots", type=int, default=6)
    create.add_argument("--panels", type=int, default=2)
    create.add_argument("--peer-feedback", action="store_true",
                        help="Enable scan progress reports and lead limits for paired readers")
    check = commands.add_parser("verify")
    check.add_argument("binary", type=Path)
    check.add_argument("selected", type=Path)
    check.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        grid = "b32" if args.schedule == "b32" else json.loads(Path(args.schedule).read_text())
        doc = dict(image=image(args.binary, args.entry), schedule=grid,
                   rows=args.rows, slots=args.slots, panels=args.panels,
                   peer_feedback=args.peer_feedback)
        args.output.write_text(json.dumps(doc, indent=2) + "\n")
    else:
        verify(json.loads(args.manifest.read_text()), args.binary, args.selected)


if __name__ == "__main__":
    main()
