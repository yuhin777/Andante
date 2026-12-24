"""Check the post-audit paced AX repeat against split and the original paced run."""

from pathlib import Path
import sys

from audit import read
from design import check, sha, write


def compare(root):
    logs, identities = {}, {}
    for panel, tag in (("paced", "q1"), ("split", "p1"), ("paired", "q2")):
        raw = next((root/tag/"artifacts/out/time").iterdir())
        identities[panel] = sha(next(raw.glob("ax-*.bin.json")))
        logs[panel] = {
            r["case"]: r["i_digest"] for r in read(raw/"events.csv")
            if r["mode"]=="I" and r["case"].startswith("ax-")}
    check(len(set(identities.values()))==1, "Native fixture changed")
    first = {(r["case"],r["mode"]):r for r in read(root/"paced/bench.csv")}
    nxt = read(root/"paired/bench.csv")
    check(len(nxt)==30 and len(logs["paired"])==2, "Incomplete matched repeat")
    for r in nxt:
        case, mode = r["case"],r["mode"]
        check(logs["paired"][case]==logs["split"][case], "Split K checksum missing")
        q = first[case,mode]
        a = dict(case=case, mode=mode, native_sha256=identities["paired"],
                 split_checksum=logs["split"][case], earlier_checksum=logs["paced"][case],
                 repeat_checksum=logs["paired"][case])
        for k in ("lr", "lw", "dr", "dw", "elapsed_ns", "i_ns", "a_ns", "hit_pct"):
            x, y = float(q[k]), float(r[k])
            a["earlier_"+k] = x
            a["repeat_"+k] = y
            a["delta_"+k] = y-x
            a["relative_"+k+"_pct"] = 100*(y/x-1) if x>0 else ""
        yield a


if __name__ == "__main__":
    root = Path(sys.argv[1])
    write(root/"paired/matched.csv", list(compare(root)))
