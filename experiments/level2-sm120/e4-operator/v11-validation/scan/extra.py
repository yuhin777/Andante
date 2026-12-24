"""Second registration after the first validation panel. Leave the first unchanged."""
import hashlib
from pathlib import Path
import shutil
import sys
from design import case, groups, panel as primary


def panel(which):
    assert which=="test"
    for m in (61,62,63,65,66,67,69,70,71,73,76,84):
        for q in (24,40):
            yield case(f"XC{m:03}q{q:02}","extra_capacity",32,32,groups(m),"lag",q=q,target=m)
    for m in (80,104,144,176,224,256):
        for period,ratio in ((640,125),(768,150)):
            c,streams=case(f"XD{m:03}r{ratio}","extra_divergence",84,84,groups(m),
                           f"ratio{ratio}",target=m)
            for s in streams[42:]:
                s["half_period"]=period
            c["nominal_cycles"]=2*c["groups"]*period
            yield c,streams


def prepare(root):
    # Only the panel generator changes. Copy its function into a standalone
    # design file for the original acquisition and reduction scripts.
    import inspect
    src=Path(__file__).parent
    old=(src/"design.py").read_bytes()
    if hashlib.sha256(old).hexdigest()!="4a300044a9d9c35c6b0dab89308634111c5443be1dc0560e3c5c10e9230399ee":
        raise ValueError("unexpected primary design")
    original=old.decode()
    begin=original.index("def panel(")
    end=original.index("def write(")
    amended=original[:begin]+inspect.getsource(panel)+"\n\n"+original[end:]
    root.mkdir(parents=True,exist_ok=False)
    (root/"design.py").write_text(amended)
    for name in ("run.sh","submit.sh","scan.cu","reduce.py"):
        shutil.copy(src/name,root/name)


def signature(rows):
    return tuple((s["base_byte"],s["key_bytes"],s["start_cycles"],s["half_period"]) for s in rows)


if __name__=="__main__":
    first={signature(r) for t in ("smoke","test") for _,r in primary(t)}
    extra={signature(r) for _,r in panel("test")}
    if len(extra)!=36 or first.intersection(extra):
        raise ValueError("expected 36 fresh geometries")
    prepare(Path(sys.argv[1]))
