"""Join calibrated Q column, decoder and routed receiver costs once per useful D32."""
from collections import Counter
import gzip
import json
import re
from pathlib import Path
import sys
from price import MODES, PERIOD, connections
from rcx import nets
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"glitch"))
from charge import pins

CYCLES=586
LIVE=512
STREAMS=16
COUNT=LIVE*STREAMS
OVERHEAD=CYCLES/LIVE
PROFILE={"csa":6143.25,"dots3":14334.5}
V2=.7**2


def get(path):
    return json.loads(path.read_bytes())


def sample(path):
    rows=path.read_text().splitlines()
    assert len(rows)==STREAMS*CYCLES
    counts=Counter()
    rises=Counter()
    for i in range(0,len(rows),CYCLES):
        group=[z.split() for z in rows[i:i+CYCLES]]
        assert sum(int(s[1]) for s in group)==LIVE
        assert sum(int(s[0]) for s in group)==4
        assert group[-1][1]=="0"
        for a,b in zip(group,group[1:]):
            q=int(a[3],16)
            y=int(b[3],16)
            if int(a[1]):
                counts["01"]+=(~q&y).bit_count()
                counts["10"]+=(q&~y).bit_count()
                counts["11"]+=(q&y).bit_count()
                counts["00"]+=128-(q|y).bit_count()
            else:
                assert q==y
            for n,name in enumerate(("load_key_i","read_i","key_i","response_i")):
                mask=int(b[n],16)&~int(a[n],16)
                while mask:
                    bit=(mask&-mask).bit_length()-1
                    rises[name if n<2 else f"{name}[{bit}]"]+=1
                    mask&=mask-1
    assert sum(counts.values())==128*COUNT
    assert sum(v for k,v in rises.items() if k.startswith("response_i"))==counts["01"]
    return counts,rises


def caps(path,lib,detail):
    t=gzip.decompress(path.read_bytes()).decode()
    def gr():
        assert "*C_UNIT 1 FF" in t and '"PIN_CAP NONE"' in t
        for p in t.split("\n*D_NET ")[1:]:
            k,c=p.splitlines()[0].split()
            yield k,float(c),p
    result={}
    for k,c,part in (nets(t) if detail else gr()):
        if not k.startswith(("response_i","key_i")) and k not in ("read_i","load_key_i","clk"):
            continue
        assert k not in result
        inputs=re.findall(r"^\*I [^ :]+:(\w+) I \*D (\w+)",part,re.M)
        assert len(inputs)==part.count(" I *D ")
        a,b=zip(*(lib[typ,pin] for pin,typ in inputs))
        result[k]=(c,max(sum(a),sum(b)))
    assert len(result)==259,len(result)
    return result


def area(path):
    text=(path/"route.log" if (path/"route.log").exists() else path/"openroad.log").read_text()
    cell=float(re.findall(r"Instances area: ([.\d]+) um",text)[-1])
    assert abs(cell-float(re.findall(r"Design area ([.\d]+) um",text)[-1]))<1
    raw=path/("final.v.gz" if (path/"route.log").exists() else "placed.v.gz")
    graph=connections(gzip.decompress(raw.read_bytes()).decode())
    checks=(path/("rcx_electric.rpt" if (path/"route.log").exists() else "electrical.rpt")).read_text()
    return dict(cell_um2=cell,flops=sum("QN" in p for _,p in graph.values()),
                cts_cells=sum(k.startswith(("clkload","clkbuf")) for k in graph),
                setup_ps=float(re.findall(r"worst slack max ([-.\d]+)",text)[-1]),
                hold_ps=float(re.findall(r"worst slack min ([-.\d]+)",text)[-1]),
                electrical_violations=checks.count("VIOLATED"))


def power(path):
    entries={}
    for line in (path/"power.rpt").read_text().splitlines():
        v=line.split()
        if v and v[0] in ("Sequential","Combinational","Clock","Total"):
            entries[v[0]]=[float(c) for c in v[1:5]]
    assert abs(sum(entries[k][-1] for k in ("Clock","Sequential","Combinational"))-entries["Total"][-1])<5e-6*entries["Total"][-1]
    return {k:v[-1]*PERIOD*1000*OVERHEAD for k,v in entries.items()}|dict(
        leak_uW=entries["Total"][2]*1e6,internal_fj=entries["Total"][0]*PERIOD*1000*OVERHEAD,
        switching_fj=entries["Total"][1]*PERIOD*1000*OVERHEAD)


def ledger(root):
    p=root/"physical"
    lib=pins(root.parent/"20261214-v2-timing-closure/t3-andante-map-a/work",
             get(root/"glitch/placed/identity.json"))
    column=get(root/"column/prices.json")
    actual=get(root/"column/two_beat.json")
    decoder=get(root/"decoder/decoder.json")["org"]
    streams={k:sample(root/"glitch/settled"/(k+".trace")) for k in PROFILE}
    # Common engineering allowance, charged even where a signal might already
    # be available in the parent. No clock gating credit in the main estimate.
    control=dict(ff_per_cycle=16,ff_fj=3,phases=5,switched_ff_per_phase=8,
                 write_onehot_ff=.275,write_extra_ff_per_bit=2)
    aux=control["ff_per_cycle"]*control["ff_fj"]*OVERHEAD
    aux+=V2*control["phases"]*control["switched_ff_per_phase"]
    results=dict(control=control,read_hist={k:v[0] for k,v in streams.items()},rows={})
    for mode in MODES:
        styles=["mono"]+([] if mode.startswith("held") else ["twin","mirror"])
        if (p/"rcx").is_dir():
            styles.append("detail")
        if mode=="quad_three" and (p/"variant_power").is_dir():
            styles.extend(("detail_twin","detail_mirror","detail_separate"))
        for style in styles:
            variant=style.startswith("detail_")
            detail=style=="detail" or variant
            mono=style in ("mono","detail")
            layout="mono" if mono else style.removeprefix("detail_")
            geom="mono" if layout=="separate" else layout
            prefix=mode+"-"+layout
            route=p/("variants" if variant else "detail" if detail else "mono" if mono else "splits")/prefix
            power_root=p/("variant_power" if variant else "rcx" if detail else "powers" if mono else "splitpower")
            wi=caps(route/("detail.spef.gz" if detail else "gr.spef.gz"),lib,detail)
            qloads=[sum(v) for k,v in wi.items() if k.startswith("response_i")]
            assert len(qloads)==128
            d=decoder[geom]
            ar=area(route)
            if detail:
                load_root=p/("variant_loaded" if variant else "loaded")
                report=(load_root/prefix/"sta.log").read_text()
                ar["loaded_setup_ps"]=float(re.findall(r"worst slack max ([-.\d]+)",report)[-1])
                ar["loaded_hold_ps"]=float(re.findall(r"worst slack min ([-.\d]+)",report)[-1])
                ar["below_2ff"]=sum(v<2 for v in qloads)
            ar.update(q_min_ff=min(qloads),q_max_ff=max(qloads),over_11ff=sum(q>11 for q in qloads))
            # Symmetric capacity proxy. No custom mat footprint is known.
            ar.update(box_um2=36*(36+21.6*(2 if geom=="mirror" else 1)),
                      array_proxy_um2=2*16.720*21.600)
            results["rows"][mode+"-"+style]=rec=dict(physical=ar)
            for shape,(counts,rises) in streams.items():
                assert not (rises.keys()-wi.keys())
                primary=Counter()
                for k,(wire,pin) in wi.items():
                    n=OVERHEAD if k=="clk" else rises[k]/COUNT
                    bucket=k.split("[")[0]
                    primary[bucket+"_pin"]+=pin*V2*n
                    primary[bucket+"_wire"]+=wire*V2*n
                def price(m):
                    return sum(m[k]*n for k,n in counts.items())/COUNT
                read=price(column["sa"]["read"])
                idle=128*column["sa"]["idle"]+d["idle_fj"]
                write=128*sum(column["sa"]["write"].values())/4+d["write_fj"]
                write+=128*V2*(control["write_onehot_ff"]+control["write_extra_ff_per_bit"])
                write+=control["ff_per_cycle"]*control["ff_fj"]
                write+=V2*control["phases"]*control["switched_ff_per_phase"]
                # The body window is separate from the programming scenario.
                shared=dict(column=read,decoder=d["read_fj"],idle=idle*(OVERHEAD-1),
                            interface=sum(primary.values()),control_proxy=aux)
                rec[shape]=data=dict(common_fj=shared,ports_fj=primary,write_proxy_fj=write,
                      write_per_live_fj=write/PROFILE[shape],memory_idle_uW=idle*1000/PERIOD,
                      shaped_column_delta_fj=price(actual[geom]["second_read_fj"])-read,
                      full_swing_column_delta_fj=price(column["full"]["read"])-read,
                      md32_s=1e6/PERIOD/OVERHEAD,peak_md32_s=1e6/PERIOD,
                      gd32_s_mm2=1e9/PERIOD/OVERHEAD/ar["box_um2"],waves={})
                jobs=[(power_root,w,w) for w in ("placed","nominal","strong","weak","aligned","spread")]
                if detail:
                    load_root=p/("variant_loaded" if variant else "loaded")
                    jobs.extend((load_root,w,"loaded_"+w) for w in ("placed","nominal","strong","weak"))
                    light_root=p/("variant_light" if variant else "light")
                    if light_root.is_dir():
                        rpt=light_root/prefix
                        log=(rpt/"sta.log").read_text()
                        ar["light_setup_ps"]=float(re.findall(r"worst slack max ([-.\d]+)",log)[-1])
                        ar["light_hold_ps"]=float(re.findall(r"worst slack min ([-.\d]+)",log)[-1])
                        ar["light_violations"]=(rpt/"electrical.rpt").read_text().count("VIOLATED")
                        jobs.extend((light_root,w,"light_"+w) for w in ("placed","nominal","strong","weak"))
                for folder,experiment,wave in jobs:
                    part=folder/(prefix+"-"+experiment+"-"+shape)
                    if not part.is_dir():
                        assert wave not in ("placed","nominal") and not detail
                        continue
                    assert "not found" not in (part/"sta.log").read_text()
                    gate=power(part)
                    modeled=gate["Total"]+sum(shared.values())-aux
                    total=modeled+aux
                    data["waves"][wave]=dict(logic_fj=gate,joined_fj=modeled,
                              with_proxy_fj=total,td32_j=1000/total,
                              mean_mW=total/PERIOD/OVERHEAD,with_program_fj=total+write/PROFILE[shape])
    return results


if __name__=="__main__":
    print(json.dumps(ledger(Path(sys.argv[1])),indent=2))
