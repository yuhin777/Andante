"""Predeclared disjoint experiments for scanner fan-out and cache pressure."""
import csv
from pathlib import Path
import sys

CAPACITY = (8,16,32,48,56,60,64,68,72,80,96,128,192,256)
FAN = (1,2,4,8,16,32,42,84)
MIB = 1 << 20
GROUP = 16*68
ALIGN = 4096


def groups(mib):
    return (mib*MIB+GROUP//2)//GROUP


def case(name, family, n, fan, count, mode, tick=512, q=0, extra=0, target=0):
    """q is the start separation in thirty-seconds of the leading scan."""
    assert n%fan==0 and n+extra<=84
    requests = n//fan
    size = count*GROUP
    stride = ((size+ALIGN-1)//ALIGN)*ALIGN
    period = count*2*tick
    rows = []
    for b in range(n+extra):
        bg = b>=n
        # Alternate private address intervals across adjacent readers.
        req = b%requests if not bg else requests+b-n
        cohort = int(b>=n//2)
        step = tick
        lag = period*q*cohort//32
        if mode == "drift4":
            cohort = b//(n//4)
            step = (tick*(100+5*cohort)+50)//100
        if mode == "ratio2" and cohort:
            step *= 2
        if bg:
            # Keep the two background streams identical in amount and speed
            # when moving them from the overlap to after both K cohorts.
            cohort = 2
            lag = period//4 if mode=="pollute" else period*2
        rows.append(dict(case=name,source=b,key_bytes=size,start_cycles=lag,
                         half_period=step,base_byte=req*stride,
                         kind="bg" if bg else "key", request=req,cohort=cohort))
    elapsed=max(r["start_cycles"]+r["half_period"]*2*count for r in rows)
    layout = dict(case=name, family=family,mode=mode,readers=n,fan=fan,requests=requests,
                  target_mib=target,groups=count,key_bytes=size,half_period=tick,
                  lag_32=q,bg_readers=extra,active_sms=n+extra,
                  natural=int(mode=="natural"),
                  logical_bytes=(n+extra)*size,unique_bytes=(requests+extra)*size,
                  logical_k_bytes=n*size,unique_k_bytes=requests*size,
                  nominal_cycles=elapsed)
    assert (requests+extra)*stride<=1024*MIB and elapsed<2**32
    return layout, rows


def panel(which):
    if which=="smoke":
        yield case("dev0","dev",6,3,groups(5)+1,"natural",tick=448,target=5)
        yield case("dev1","dev",12,12,groups(11)+2,"pollute",tick=448,q=19,extra=2,target=11)
        yield case("dev2","dev",20,20,groups(7)+1,"ratio2",tick=192,q=7,target=7)
        return
    assert which=="test"
    # E1. Every fixed-logical row reads 688128 groups, exactly 714 MiB.
    # The 64- and 84-reader panels overlap at fan 1, 2 and 4.
    for n,fans in ((64,(1,2,4,8,16,32)),(84,(1,2,4,42,84))):
        for fan in fans:
            yield case(f"L{n:02}f{fan:02}","fixed_logical",n,fan,688128//n,"sync")
    for fan in FAN:
        yield case(f"U{fan:02}","fixed_physical",fan,fan,groups(24),"sync",target=24)
    # E2. Two cohorts of 16 CTAs, a single shared prefix.
    for m in CAPACITY:
        shifts=(0,1,24,40)
        if m in (60,68,96):
            shifts += (8,16,20,28,32)
        for q in shifts:
            family="capacity" if q in (0,1,24,40) else "stair"
            yield case(f"C{m:03}q{q:02}",family,32,32,groups(m),"lag",q=q,target=m)
    for m in (56,64,68,72,96):
        for tick in (128,256,1024):
            yield case(f"V{m:03}p{tick}","speed",32,32,groups(m),"lag",tick=tick,q=24,target=m)
        yield case(f"R{m:03}","interleave",32,16,groups(m),"interleave",q=24,target=m)
        for mode in ("pollute","after"):
            yield case(f"B{m:03}{mode}","pollution",32,32,groups(m),mode,q=24,extra=2,target=m)
    for m in (68,96,128,192):
        for mode in ("natural","drift4","ratio2"):
            # The 640-cycle ungated release avoids the previous 84-way,
            # 68-MiB nominally synchronous designs at 128/256/512/1024.
            tick=640 if mode=="natural" else 512
            yield case(f"D{m:03}{mode}","divergence",84,84,groups(m),mode,tick=tick,target=m)


def write(path, rows):
    with path.open("x") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def emit(which, root):
    root.mkdir(parents=True,exist_ok=False)
    specs=list(panel(which))
    cases=[x[0] for x in specs]
    sources=[r for _,rows in specs for r in rows]
    assert len({x["case"] for x in cases})==len(specs)
    seen=set()
    for c, rows in specs:
        signature=(c["natural"],tuple(tuple(r[k] for k in
                   ("key_bytes","start_cycles","half_period","base_byte")) for r in rows))
        assert signature not in seen
        seen.add(signature)
        assert c["fan"]*c["requests"]==c["readers"]
        assert c["target_mib"]!=68 or c["readers"]!=84 or c["mode"] in ("drift4","ratio2","natural")
    write(root/"cases.csv",cases)
    write(root/"sources.csv",sources)
    with (root/"launch.txt").open("x") as f:
        for c,rows in specs:
            print(c["case"],c["natural"],len(rows),file=f)
            for r in rows:
                print(r["key_bytes"]//GROUP,r["start_cycles"],r["half_period"],r["base_byte"]//16,file=f)
    print(which,len(cases),"cases",len(sources),"sources")


if __name__=="__main__":
    emit(sys.argv[1],Path(sys.argv[2]))
