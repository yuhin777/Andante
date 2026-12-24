"""Check both packaged designs, including the absence of optional instances."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from check_pe import cells

expected = Counter(
    openbpu4_simt_core=2,
    openbpu4_tc_dot_array=2,
    openbpu4_direct_fetch=2,
    openbpu4_vec=2, openbpu4_vec_lane=16,
    openbpu4_k32=2, blackwell_f4f6f8_dot=4,
    blackwell_f16tf32_dot=4,
)
folded = int(sys.argv[2])
if folded:
    expected.update(
        openbpu4_fold_ctrl=2, openbpu4_fold_engine=2,
        openbpu4_fold_score=2, openbpu4_cim_d32=8,
        openbpu4_cim_k64=4, openbpu4_stream_select=2,
        openbpu4_stream_fetch=2, openbpu4_heap=2, openbpu4_order=2,
    )
else:
    expected["blackwell_fp4_dot"] = 4
private = ("openbpu4_idx_", "openbpu4_fold_", "openbpu4_cim_",
           "openbpu4_stream_", "openbpu4_heap", "openbpu4_order")
actual = Counter()
for _, name in cells(sys.argv[1]):
    if name == "blackwell_fp4_dot" or name in expected or name.startswith(private):
        actual[name] += 1
if actual != expected:
    raise ValueError(f"missing {expected - actual}, excess {actual - expected}")
print("PASS XRT structural check", folded, dict(actual))
