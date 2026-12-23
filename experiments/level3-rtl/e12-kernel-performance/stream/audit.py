"""Check IRAM contents and freeze inputs before the first timed submission."""
import hashlib
import json
from pathlib import Path
import string
import sys

sys.path.insert(0, "openbpu4/test/kernel")
from kernel_contract import scan, MAIN

def audit(root, requests, index, serial=False):
    records = {}
    labels = string.ascii_uppercase[:requests]
    need = ["native"+c for c in labels]
    if index:
        need.extend("scan"+c for c in labels)
    else:
        if serial:
            need.extend(kind+c for c in labels for kind in ("scan", "attend"))
        else:
            need.extend(["scanA", "attend"+labels[-1]])
        need.extend("mixed"+c for c in labels[:-1])
    main = None if index else (root / "nativeA/main.bin").read_bytes()
    for name in need:
        image = (root / name / "code.bin").read_bytes()
        kind = name[:-1]
        records[name] = scan(kind, image, dict(scan=1, native=3, mixed=3, attend=2)[kind])[0]
        if kind != "scan" and not index:
            if (not main or (root / name / "main.bin").read_bytes() != main
                    or image[MAIN:] != main.ljust(len(image)-MAIN, b"\0")):
                raise ValueError(f"{name}: different or incomplete linked Main")
    print(json.dumps(dict(images=records, main=hashlib.sha256(main).hexdigest()
                          if main else None), indent=2, sort_keys=True))

if __name__ == "__main__":
    audit(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "index", sys.argv[3] == "triple")
