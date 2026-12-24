"""Test index timing offline and optionally check a verified consumer capture."""
import argparse
from pathlib import Path
import re
from shutil import copytree
from tempfile import TemporaryDirectory

from reduce import analyze, RATE, require, V2
from one.trace import check_work


def check_workloads():
    # At a full token boundary hart 0 skips the last pair in both rows.
    # Hart 1 still issues two complete phases against the last pair.
    for n in (524288, 1048576):
        cfg = dict(batch=3, history=n)
        groups = 3*n//16
        full = 3*2*64*n
        rows = [dict(k64=0, groups=groups, fold_live=full-3*64*missing,
                     fold_issue=full, service=full+56*groups) for missing in (5, 1)]

        def reject():
            try:
                check_work(cfg, "dots3", "mixed", rows)
            except ValueError:
                return
            raise AssertionError("accepted inconsistent scan counters")

        if n == 524288:
            check_work(cfg, "dots3", "mixed", rows)
        else:
            reject()
        rows[0]["fold_issue"] -= 3*4*64
        reject()
        rows[0]["service"] -= 3*4*64
        check_work(cfg, "dots3", "mixed", rows)
        rows[1]["fold_live"] += 64
        reject()
    # At N/4, the last key remains paired with a live neighbor in all
    # four rows. The causal mask changes live beats but skips no phases.
    full = 2*32*262144
    rows = [dict(k64=0, groups=16384, fold_live=full-32*missing, fold_issue=full,
                 service=full+56*16384) for missing in (2, 1)]
    check_work(dict(batch=1, history=1048576), "glm", "serial", rows)
    print("PASS exact four-row scan counters for full and compressed schedules")


def check(directory):
    good = analyze(directory)
    require(good["heads"] and good["n"] >= 4, "need at least four consumer requests")
    for key in ("native", "serial", "quad"):
        if key not in good:
            continue
        arm = good[key]
        cuts = arm["complete_ticks"]
        require(arm["fill"]+sum(arm["intervals"])+arm["drain"] == arm["ticks"], "cuts")
        require(arm["requests_per_s"] == (len(cuts)-2)*RATE/(cuts[-2]-cuts[0]), "rate")
        require(arm["interior_stats"]["ticks"] == arm["interior"], "duration")
    with TemporaryDirectory() as tmp:
        ev = Path(tmp)/"case"
        copytree(directory,ev)

        def reject(file, pattern, replacement, reason):
            path = ev/file
            old = path.read_text()
            text, count = re.subn(pattern,replacement,old,count=1,flags=re.M)
            require(count == 1 and text != old, "test target absent")
            path.write_text(text)
            try:
                analyze(ev)
            except ValueError as e:
                require(reason in str(e), str(e))
                print("PASS rejected", reason)
            else:
                raise AssertionError("bad record accepted")
            finally:
                path.write_text(old)

        reject("mixed.log","core_thirds_ps=10000","core_thirds_ps=9999","wrong service")
        reject("native.log",r"^JOIN nativeA 26 ","JOIN nativeA 27 ","noncontiguous clock")
        reject("mixed.log",r"^AXI scanA [0-9]+ ","AXI scanA 0 ","DDR publication")
        reject("mixed.log",r"^PC mixedA 0 .*? submit .*\n","","submit and join")
        reject("native.log",r"^PC nativeA 0 .*? csa_attention_done .*\n","","Main markers")
        reject("mixed.log",r"^(AXI mixedA .* )\d+$",r"\g<1>999999999","overlap")
        # Preserve the total retirement count while corrupting the mix.
        def change_mix(match):
            words = match.group().split()
            for op, diff in [("mulmax", 1), ("pack", -1)]:
                pos = 3 + V2.split().index(op)
                words[pos] = str(int(words[pos]) + diff)
            return " ".join(words)

        if "serial" in good:
            reject("serial.sha256",r"^[a-f0-9]{64}  output.bin$","0"*64+"  output.bin","payload mismatch")
            reject("serial.log",r"^JOIN scanB ", "JOIN scanA ", "duplicate join")
        reject("mixed.log",r"^V2 mixedA 0 .*",change_mix,"vector operation mix")
        reject("commands.log",r"^(CASE \w+ \w+ \d+ \d+ )\d+$",
               r"\g<1>"+str(16 if good["heads"] == 8 else 8),"incorrect Main head")
        reject("mixed.sha256",r"^[a-f0-9]{64}  main0.bin$","0"*64+"  main0.bin","main0.bin")
        reject("native.check",r"PASS","FAIL","oracle")
        reject("commands.log",r"^VERIFIED_PAIR$","FAILED_PAIR","unverified pair")
        require(analyze(ev)["finite_speedup"] == good["finite_speedup"],"recovery")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, nargs="?")
    args = parser.parse_args()
    check_workloads()
    if args.evidence is not None:
        check(args.evidence)
