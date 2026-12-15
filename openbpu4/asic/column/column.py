"""Differential and full-swing six-device storage with independent read capture."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"spice"))
from cards import cards, device

VDD = .7
RAILS = ("store","pre","sense","hold","write")


def deck(op="r", q=0, old=1, cap=2, rows=128, full=False, corner="TT", temp=25,
         depth=-1, pulse=55, blcap=.04, resistance=6, style="sa", step=3,
         fins=2, launch=450, skew=0, wledge=15, stub=.04, solver="gear",same=False):
    assert style in ("sa","full")
    assert op in ("r","w","idle","masked","skip")
    assert 0 <= (addr:=depth%rows)<rows
    read, write = op=="r", op=="w"
    normal = read or op in ("masked","skip")
    sa = style=="sa"
    short = sa and normal
    width = pulse if short else 470
    sae = launch + pulse + 25 + 2*wledge
    phi = launch + pulse + 2*wledge + (180 if sa else 140)
    stage = ["Loaded 6T column with hold",cards(corner),f".temp {temp}",
             f".options reltol=.001 abstol=1e-10 method={solver} itl4=80 vntol=1e-5"]
    for rail in RAILS:
        stage.append(f"V{rail} {rail} 0 {VDD}")
    controls = []
    def control(signal, enabled, start, high, inverted=False):
        controls.append(signal)
        a,b = (".7","0") if inverted else ("0",".7")
        edge = wledge if signal=="wl" else 15
        pulse = f"pulse({a} {b} {start}p {edge}p {edge}p {high}p 3333p)" if enabled else a
        stage.append(f"V{signal} {signal} 0 {pulse}")
    control("wl",read or write or op=="skip",launch,width)
    control("pc",normal or write,launch-145,330+pulse+2*wledge if short else 790+2*wledge)
    control("w0",write and not q,launch-80,590+2*wledge)
    control("w1",write and q,launch-80,590+2*wledge)
    if sa:
        control("en",read,sae,450)
    control("ph",read,phi,125)
    control("pb",read,phi,125,True)
    counts = {}
    def fet(d,g,s,rail,p=False,n=1,model="rvt"):
        key = (rail, "p" if p else "n", n)
        counts[key] = counts.get(key,0)+1
        spec = device(d,g,s,rail if p else "0",p,n,model)
        stage.append(f"N{sum(counts.values())} "+spec)
    def inv(out,inp,rail="hold",f=1):
        fet(out,inp,rail,rail,True,f)
        fet(out,inp,"0",rail,False,f)
    # Matched precharge pair, equalizer, complementary write pull-up/down.
    fet("bl","pc","pre","pre",True,3)
    fet("bb","pc","pre","pre",True,3)
    fet("bl","pc","bb","pre",True,2)
    for line,g,other in (("bl","w0","w1"),("bb","w1","w0")):
        fet(line,g,"0","write",False,4)
        # Pull up the other bitline through the active-low write gate.
        inv("n"+other,other,"write")
        fet(line,"n"+other,"write","write",True,2)
        stage.append(f".ic v({line})=.7")
    for r in range(rows):
        selected = r==addr
        data = (1-q if write and not same else q) if selected else r%2
        for line,side in (("bl",0),("bb",1)):
            prev = line+str(r-1) if r else line
            node = line+str(r)
            stage += [f"R{node} {prev} {node} {resistance}",f"C{node} {node} 0 {blcap}f"]
            x = f"x{r}_{side}"
            bit = data ^ side
            if full or selected:
                y = f"x{r}_{1-side}"
                stage.append(f".ic v({x})={VDD*bit}")
                fet(x,y,"store","store",True,1,"sram")
                fet(x,y,"0","store",False,2,"sram")
            else:
                x = "store" if bit else "0"
            fet(node,"wl" if selected else "0",x,"store",False,1,"sram")
    if sa:
        # Track both bitlines through p pass gates. Isolate, then regenerate
        # the sampled differential in a shared-tail voltage latch.
        for node,other,line in (("s","sb","bl"),("sb","s","bb")):
            fet(node,"en",line,"sense",True,2)
            fet(node,other,"sense","sense",True,1)
            fet(node,other,"tail","sense",False,2)
            stage += [f"C{node} {node} 0 {.25+(skew if node=='s' else 0)}f",
                      f".ic v({node})=.7"]
        fet("tail","en","0","sense",False,5)
        stage.append("Ctail tail 0 .1f")
        inv("raw","sb","sense")
        inv("dummy","s","sense")
    else:
        inv("raw","bb","sense")
    # Transparent sampling followed by static feedback. An additional
    # buffered output prevents data-load dependent feedback settling.
    for node,g,h in (("raw","ph","pb"),("hq","pb","ph")):
        fet("lat",g,node,"hold")
        fet("lat",h,node,"hold",True)
    inv("hn","lat")
    inv("hq","hn")
    inv("out","hn",f=fins)
    stage += [f".ic v(lat)={old*VDD} v(hq)={old*VDD} v(hn)={(1-old)*VDD} v(out)={old*VDD}",
              f"Cout out 0 {cap}f"]
    if stub:
        nodes = ["lat","hn","hq","nw0","nw1","raw"]
        if sa:
            nodes += ["dummy"]
        for n in nodes:
            stage.append(f"C_{n} {n} 0 {stub}f")
    probes = ["bl","bb",f"bl{addr}",f"bb{addr}",f"x{addr}_0",f"x{addr}_1",
              "raw","lat","hn","hq","out",*controls]
    if sa:
        probes += ["s","sb","tail"]
    if full:
        for r in sorted({0,1,rows//2,(addr+1)%rows,(addr-1)%rows}-{addr}):
            probes.extend([f"x{r}_0",f"x{r}_1"])
    probes = ["v("+x+")" for x in probes]+["i(v"+x+")" for x in (*RAILS,*controls)]
    stage += [".control", f"pre_osdi {Path.cwd()}/bsimcmg.osdi",
              "set wr_singlescale", "set wr_vecnames", "set numdgt=10",
              f"tran {step}p 3333p 0 {step}p", "wrdata sample "+" ".join(probes),
              "quit", ".endc", ".end"]
    return "\n".join(stage)+"\n",controls,counts
