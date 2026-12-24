"""Derive the separate post hoc x4-cadence acquisition from frozen sources."""
from pathlib import Path
import hashlib
import sys

# Keep the acquisition, field names and frozen panel independent of this
# follow-up. The new lag_cycles field reports actual SM cycles after scaling.
FILES = {
    "design.py": ("1acff67d698a8884f208258f654dfea4499c135cab4dbd3f9a17cb32b54f397d",
                  [("lag_cycles=keys*p*q//4", "lag_cycles=keys*p*q")]),
    "scan.cu": ("66c51997e86a3ca97d8bb615bf5fd5a0b0a344e7adab44682bf494bd19a88afd",
                [("unsigned halves = keys/8;", "p *= 4;  // Scale the half gate and its lateness threshold.\n  unsigned halves = keys/8;"),
                 ("r.lag==r.quarters*r.keys*r.p/4", "r.lag==r.quarters*r.keys*r.p")]),
    "reduce.py": ("c374cf7366936416bb919d96ed69c6ccb498e7109d45f6c41de934e26735c961",
                  [("n = keys//64", "p *= 4  # Compare against stretched gates.\n    n = keys//64")]),
    "run.sh": ("61e78f53a912ca1964114146f5b4fd1e1ee6684bceb026a455f7c2c9de291c33", []),
}


def derive(out):
    out.mkdir(parents=True, exist_ok=False)
    for filename, (digest, edits) in FILES.items():
        original = Path(__file__).with_name(filename).read_bytes()
        if hashlib.sha256(original).hexdigest() != digest:
            raise ValueError(filename)
        text = original.decode()
        for old, new in edits:
            if text.count(old) != 1:
                raise ValueError(old)
            text = text.replace(old, new)
        (out/filename).write_text(text)


if __name__ == "__main__":
    derive(Path(sys.argv[1]))
