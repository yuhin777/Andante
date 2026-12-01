"""Extract per-function static opcode counts from the pinned indexer's cuobjdump stream."""

import csv
import re
import sys
from collections import Counter

function = None
counts = {}
for line in sys.stdin:
    if match := re.search(r"Function : (\S+)", line):
        function = match[1]
        if any(name in function for name in ("score_kernel", "tau_kernel", "finalize")):
            counts.setdefault(function, Counter())
    elif function in counts:
        if match := re.search(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)\s", line):
            counts[function][match[1]] += 1
if not counts or not any("SHFL.UP" in op for ops in counts.values() for op in ops):
    raise ValueError("Expected long-context selection and warp shuffle instructions")
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["function", "opcode", "static_count"])
for function, ops in sorted(counts.items()):
    for opcode, count in sorted(ops.items()):
        writer.writerow([function, opcode, count])
