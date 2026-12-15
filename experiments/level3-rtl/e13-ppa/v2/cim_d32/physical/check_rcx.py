"""Reconstruct every nominal driver output charge from routed wires and pins."""
import sys
import re
import gzip
import json
from pathlib import Path
from ledger import connections,pins,get,nets,V2,PERIOD,OVERHEAD,COUNT


def check(root):
    p=root/"physical"
    lib=pins(root.parent/"20261214-v2-timing-closure/t3-andante-map-a/work",
             get(root/"glitch/placed/identity.json"))
    results={}
    for folder,layout in (("rcx","detail"),("variant_power","variants"),("loaded","detail"),("variant_loaded","variants"),
                          ("light","detail"),("variant_light","variants")):
        for rep in sorted((p/folder).glob("*/annotation.rpt")):
            summary=rep.read_text().splitlines()
            assert summary[-1]=="Found 0 partially unannotated drivers."
            unconnected={key.strip().split("/")[0] for key in summary[1:-1]}
            assert all(k.startswith("clkload") for k in unconnected)
            label=rep.parent.name
            route=p/layout/label
            source=gzip.decompress((route/"detail.spef.gz").read_bytes()).decode()
            graph=connections(gzip.decompress((route/"final.v.gz").read_bytes()).decode())
            def normalize(name):
                return name.replace("\\","").replace(" ","")
            pairs=list(nets(source))
            wire={normalize(k):c for k,c,_ in pairs}
            assert len(wire)==len(pairs)
            load={}
            for k,(typ,ports) in graph.items():
                for pin,y in ports.items():
                    if pin not in ("Y","QN"):
                        a,b=lib[typ,pin]
                        charge=load.setdefault(y,[0,0])
                        charge[0]+=a
                        charge[1]+=b
            for shape in ("csa","dots3"):
                tag=label+"-nominal-"+shape
                case=p/folder/tag
                assert "not found" not in (case/"sta.log").read_text()
                text=gzip.decompress((p/folder/(tag+".saif.gz")).read_bytes()).decode()
                tc={k:int(n) for k,n in re.findall(r"^\(INSTANCE (\w+) \(NET .*?\(TC (\d+)\)",text,re.M)}
                assert len(tc)+258==int((case/"coverage.rpt").read_text().split()[1])
                paid={v[-1]:float(v[1])*PERIOD*1000*OVERHEAD for v in
                      (line.split() for line in (case/"cells.rpt").read_text().splitlines()[3:])}
                assert graph.keys()==paid.keys()
                worst=0
                total=0
                for k,(typ,ports) in graph.items():
                    net=ports.get("Y",ports.get("QN"))
                    if k in unconnected:
                        assert not paid[k] and net not in wire and net not in load
                        continue
                    n=COUNT*OVERHEAD if k.startswith("clkbuf") else tc[k]/2
                    external=3.898 if net.startswith(("active_o","partial_o","steer_o")) else 0
                    ff=wire[normalize(net)]+max(load.get(net,[0,0]))+external
                    fj=n/COUNT*V2*ff
                    worst=max(worst,abs(fj-paid[k]))
                    total+=fj
                assert worst<1e-5,(tag,worst)
                results[folder+"/"+tag]=dict(instances=len(graph),no_sink=len(unconnected),
                        max_abs_error_fj=worst,output_switching_fj=total)
    assert results
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    check(Path(sys.argv[1]))
