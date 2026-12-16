"""Characterize a complete 7-bit decoder, pulse network and segmented wordlines."""
from pathlib import Path
import sys
import json
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import shutil

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"spice"))
from cards import campaign, cards, device, simulate

V = .7
RAILS = ("address","pre","row","drive","qual","periph")


def design(arch,old,new,op="read",span=65,skew=0,corner="TT",temp=25,seed_dc=False,warm=0):
    assert arch in ("mono","twin","mirror")
    assert op in ("read","write","idle")
    width = 128 if arch=="mono" else 64
    branches = 2 if arch=="twin" else 1
    active = op!="idle"
    lines = ["One complete decode and local control domain",cards(corner),
             f".temp {temp}",".options method=gear itl4=60 reltol=.002 abstol=1e-9 vntol=1e-5"]
    ideal = []
    initial = {}
    def seed(name,value):
        initial[name]=int(value)
        if seed_dc:
            lines.append(f".nodeset v({name})={V*value}")
    for r in RAILS:
        lines.append(f"V{r} {r} 0 {V}")
    def stim(name,start,x,y,pw=None):
        start+=warm
        if x==y:
            s = str(x*V)
        elif pw is None:
            s = f"pwl(0 {x*V} {start}p {x*V} {start+20}p {y*V})"
        else:
            s = f"pulse({x*V} {y*V} {start}p 15p 15p {pw}p 3333p)"
        lines.append(f"V{name} {name} 0 {s}")
        ideal.append(name)
        initial[name]=x
    fins = []
    def mos(out,g,s,rail,p=False,n=1):
        fins.append(n)
        lines.append(f"N{len(fins)} "+device(out,g,s,rail if p else "0",p,n))
    def inv(y,a,rail,m=1):
        seed(y,1-initial[a])
        mos(y,a,rail,rail,True,m)
        mos(y,a,"0",rail,False,m)
    def nand(y,terms,rail):
        seed(y,not all(initial[t] for t in terms))
        for i,a in enumerate(terms):
            mos(y,a,rail,rail,True)
            mos(y if not i else y+str(i)+"m",a,
                "0" if i==len(terms)-1 else y+str(i+1)+"m",rail,False,len(terms))
    def cap(x,c):
        lines.append(f"C{x} {x} 0 {c}f")
    def segment(inp,out,r,c):
        seed(out,initial[inp])
        lines.append(f"R{out} {inp} {out} {r}")
        cap(out,c)
    for i in range(7):
        stim(f"i{i}",60+(i%2)*skew,old>>i&1,new>>i&1)
        inv(f"n{i}",f"i{i}","address",2)
        inv(f"t{i}",f"n{i}","address",2)
        for name in ("n","t"):
            cap(name+str(i),.25)
    groups = ((0,2),(2,2),(4,3))
    for offset,size in groups:
        for code in range(1<<size):
            p = f"p{offset}_{code}"
            nand(p+"b", [("t" if code>>k&1 else "n")+str(offset+k) for k in range(size)],"pre")
            inv(p,p+"b","pre",8)
            # Sixteen wire sections span the row decoder height.
            for g in range(16):
                segment(p if not g else p+"s"+str(g-1),p+"s"+str(g),28,.20)
    # An active-low pulse is distributed to groups of eight output rows.
    stim("go",350,1,int(not active),470 if op=="write" else span)
    inv("gb","go","qual",4)
    inv("gp","gb","qual",12)
    for g in range(16):
        net = "gp"+str(g)
        segment("gp" if not g else "gp"+str(g-1),net,28,.2)
        inv("b"+net,net,"qual",2)
        inv("q"+net,"b"+net,"qual",6)
    far = []
    for row in range(128):
        g = str(row//8)
        terms = [f"p{o}_{(row>>o)&((1<<s)-1)}s{g}" for o,s in groups]
        word,sel = f"w{row}",f"d{row}"
        nand(sel,terms,"row")
        seed(word,0)
        # NOR with the global inhibit first in the PMOS stack.
        mos(word+"x","qgp"+g,"row","row",True,2)
        mos(word,sel,word+"x","row",True,2)
        mos(word,sel,"0","row")
        mos(word,"qgp"+g,"0","row")
        inv(word+"b",word,"drive",4)
        for j in range(branches):
            name = f"{word}_{j}"
            inv(name,word+"b","drive",16 if width==128 else 10)
            last = name
            # Both access-gate charges obtained from the column experiment.
            length = 8 if row==new else 1
            for i in range(length):
                n = name+"x"+str(i)
                segment(last,n,6*width/length,(.04+.06)*width/length)
                last = n
            far.append(last)
    clocks = []
    # Each local branch drives a 16-column section. Separately driven true
    # and complementary latch clocks include short wire and far-end loads.
    for name,load,start,pw in (("pc",.36,275,440 if op=="read" else 820),
                               ("en",.45,535,450),("ph",.12,700,125),("pb",.12,700,125)):
        val = int(name=="pb")
        use = active and (op=="read" or name=="pc")
        stim("s"+name,start,val,1-val if use else val,pw)
        inv(name+"b","s"+name,"periph",3)
        inv(name,name+"b","periph",8)
        for j in range(width*branches//16):
            node = name+"m"+str(j)
            segment(name if not j else name+"m"+str(j-1),node,96,.64)
            inv(node+"b",node,"periph",4)
            inv(node+"y",node+"b","periph",18 if load>.2 else 6)
            segment(node+"y",node+"f",48,16*(.04+load))
        clocks.append(node+"f")
    # Internal diffusion / local metal. Include the same small load on
    # every transistor drain with no explicit long segment.
    internal = {x.split()[1] for x in lines if x.startswith("N")}
    for i,name in enumerate(sorted(internal)):
        lines.append(f"Cstub{i} {name} 0 .06f")
    probes = [f"i(v{k})" for k in [*RAILS,*ideal]] + [f"v({k})" for k in far+clocks]
    tran="tran 2p 3333p 0 2p"
    if warm:
        # Bypass DC initialization, discard startup before taking samples.
        tran=f"tran 2p {warm+3333}p {warm}p 2p uic"
    lines += [".control",f"pre_osdi {Path.cwd()}/bsimcmg.osdi","set wr_singlescale",
              "set wr_vecnames","set numdgt=8",tran,"wrdata samples "+" ".join(probes),
              "quit",".endc",".end"]
    return "\n".join(lines)+"\n",dict(fets=len(fins),fins=sum(fins),areas=branches,
                                      far=far,ideal=ideal,clocks=clocks)


def calc(p,cfg,d):
    with (p/"samples").open() as f:
        w = dict(zip(next(f).split(),zip(*[list(map(float,l.split())) for l in f])))
    t = [v*1e12-cfg.get("warm",0) for v in w["time"]]
    assert -.01<=t[0]<2.01
    assert abs(t[-1]-3333)<.01 and all(math.isfinite(x) for col in w.values() for x in col)
    e = {}
    for r in [*RAILS,*d["ideal"]]:
        a = w[f"i(v{r})"]
        e[r] = -500*V*sum((y-x)*(i+j) for x,y,i,j in zip(t,t[1:],a,a[1:]))
    def edge(key,invert=False):
        v = [(1-x/V if invert else x/V) for x in w[f"v({key})"]]
        def cross(lim,down=False):
            for j,(a,b) in enumerate(zip(v,v[1:])):
                if b<lim<=a if down else a<lim<=b:
                    return t[j]+(t[j+1]-t[j])*(lim-a)/(b-a)
            return -1
        return dict(peak=max(v),at=cross(.5),width=cross(.5,True)-cross(.5),
                    rise=cross(.9)-cross(.1),fall=cross(.1,True)-cross(.9,True))
    n = d["areas"]
    idx = cfg["new"]
    active = [edge(k) for i,k in enumerate(d["far"]) if i//n==idx]
    bad = max(max(w[f"v({k})"]) for i,k in enumerate(d["far"]) if i//n!=idx)
    idle = cfg.get("op")=="idle"
    passed = bad<.2*V and all((r["peak"]<.2 if idle else
                             r["peak"]>.9 and r["width"]>35 and r["at"]>350) for r in active)
    return dict(active=active,other_max_v=bad,valid=passed,energy_fj=e,
                controls=[edge(k,i==3) for i,k in enumerate(d["clocks"])],
                total_fj=sum(e[k] for k in RAILS))


def run(arg):
    i,cfg = arg
    p = Path("raw")/str(i)
    text,d = design(**cfg)
    result = dict(i=i,cfg=cfg,sha=hashlib.sha256(text.encode()).hexdigest(),fets=d["fets"],fins=d["fins"])
    try:
        simulate(p,text)
        result.update(calc(p,cfg,d))
        if result["valid"]:
            # Use one compact waveform per basic organization.
            if i>=3:
                shutil.rmtree(p)
            else:
                loc = p/"samples"
                with loc.open() as f:
                    cols = next(f).split()
                    keep = [j for j,k in enumerate(cols) if j==0 or k.startswith("i(")
                            or k in ["v("+s+")" for s in d["clocks"]+d["far"][cfg["new"]*d["areas"]:(cfg["new"]+1)*d["areas"]]]]
                    with (p/"short").open("w") as out:
                        print(*[cols[k] for k in keep],file=out)
                        for line in f:
                            values=line.split()
                            print(*[values[k] for k in keep],file=out)
                loc.unlink()
    except FileExistsError:
        raise
    except Exception as e:
        result["error"] = str(e)[:1400]
    if (p/"samples").exists():
        (p/"samples").unlink()
    return result


if __name__=="__main__":
    args = campaign()
    with ProcessPoolExecutor(args.workers) as pool,Path("raw/rows.jsonl").open("x") as f:
        for r in pool.map(run,enumerate(json.loads(Path("cases.json").read_text()))):
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
            print(r["i"],r.get("valid"),r.get("total_fj"),r.get("error","")[-140:],flush=True)
