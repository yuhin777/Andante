"""CPU-only bit-parallel simulation of the mapped local8 scorer components."""
from graphlib import TopologicalSorter
from pathlib import Path
import gzip
import re
from hashlib import sha256
import shutil

from power import HERE,cells,digest,read,require,save,compact,saif
from vectors import IN,OUT,traces,batch
from stage import CASES
TT={'AO':'b1ece108c0a2acd8d01c05cee6daee2834425037b1d9aad625d6f1dd640f1940',
    'OA':'6529c6c72465cd133dfbfb03952327ab2774bb6aa4be866d78fd7bc6c58c9f6f',
    'SEQ':'57a0b403485b99ebd676942af4673ac086b86c7c75fbdc3e5c0038501dd22ba3',
    'SIMPLE':'fa92e6ab1481810602811b1eea54bc016a341f11fb5188d7512c026599adf038',
    'INVBUF':'a4ceb32e418e1aac8667e28fbd8e9e46baf520180be4db075598a4d7c681a56e'}


def library(e13):
    folder=e13/'20261214-v2-timing-closure/t3-andante-map-a/work'
    result={}
    for name,h in TT.items():
        file=folder/(name+'.lib')
        require(digest(file)==h,'TT '+name)
        for line in file.read_text().split('\n  cell (')[1:]:
            result[line.split(')')[0]]=line
    return result


def wires(widths):
    return [k if w==1 else f'{k}[{i}]' for k,w in widths.items() for i in range(w)]


def parse(text,lib,flops):
    pins={n:i for i,n in enumerate(wires(IN))}
    regs,comb,graph={},{},{}
    for cell,inst,pin,y,ports in cells(text):
        require(y not in pins,'duplicate '+y)
        pins[y]=len(pins)
        if pin=='QN':
            require(cell=='DFFHQNx1_ASAP7_75t_R' and ports['CLK']=='clk','DFF')
            regs[y]=ports['D']
        else:
            f,=re.findall(r'\bfunction : "([^"]+)";',lib[cell])
            require(re.fullmatch(r'[A-E123!*+() ]+',f),f)
            comb[y]=(f.replace('*','&').replace('+','|').replace('!','~'),ports)
            graph[y]=list(ports.values())
    require(len(regs)==flops and len(regs)+len(comb)==text.count('_ASAP7_75t_R '),'coverage')
    needed=set(regs.values()).union(*(v for v in graph.values())).union(wires(OUT))
    require(needed<=pins.keys(),f'unavailable wires {sorted(needed-pins.keys())[:20]}')
    # Compile only enumerated Liberty functions and local integer indices.
    code=['def evaluate(v):']
    for y in TopologicalSorter(graph).static_order():
        if y in comb:
            f,ports=comb[y]
            expr=re.sub(r'[A-E][123]?',lambda m:'v['+str(pins[ports[m[0]]])+']',f)
            code.append(f' v[{pins[y]}]=({expr})&255')
    scope={}
    exec('\n'.join(code),scope)
    return scope['evaluate'],pins,[(pins[q],pins[d]) for q,d in regs.items()]


def packed(rows,widths):
    return [sum(((v.get(name,0)>>bit)&1)<<i for i,v in enumerate(rows))
            for name,w in widths.items() for bit in range(w)]


def stimulus(data,m):
    streams=[]
    counts={}
    for name,group in data.items():
        counts[name]=[]
        for q,k,limits,h,full in group:
            rows,stats,_,_=batch(q,k,limits,h,m,full)
            require(len(rows)==586 and stats['live']==512,'window length')
            counts[name].append(dict(stats))
            streams.append(rows)
    require(len(streams)==8,'stream count')
    packed_edges=[]
    for cycle,parts in enumerate(zip(*streams)):
        actual,expected=zip(*parts)
        require(all(tuple(x)==tuple(expected[0]) for x in expected),'live equivalence')
        order={k:OUT[k] for k in expected[0]}
        packed_edges.append((packed(actual,IN),wires(order),packed(expected,order)))
    return counts,packed_edges


def simulate(sim,edges):
    evaluate,index,flops=sim
    n=len(index)
    v=[0]*n
    for q,d in flops:
        v[q]=255
    p=sum(IN.values())
    old=None
    # Track both workload histograms in disjoint fields of one integer.
    # The eight bit-parallel traces are four independent descriptor pairs.
    # No transition crosses from one request or core to another.
    lut=[(i&15).bit_count()+((i>>4).bit_count()<<12) for i in range(256)]
    hist=[0]*n
    for t,(pi,names,golden) in enumerate(edges):
        v[:p]=pi
        evaluate(v)
        if any(v[index[key]]!=g for key,g in zip(names,golden)):
            mismatch=[(k,v[index[k]],g) for k,g in zip(names,golden) if v[index[k]]!=g]
            raise ValueError(f'gate mismatch edge {t} {mismatch[:10]}')
        if old is None:
            hist=[lut[a] for a in v]
        else:
            hist=[h+lut[a]+(lut[a^b]<<24) for a,b,h in zip(v,old,hist)]
        old=v
        v=[0]*n
        for q,d in flops:
            v[q]=255^old[d]
    return [[((v>>k)&4095,(v>>(24+k))&4095) for v in hist] for k in (0,12)]


def stage(e13,job,out):
    source=Path(str(job)+'.reports/artifacts/reports')
    require(digest(source/'job.json')==digest(job/'job.json'),'mapping stage')
    out.mkdir()
    for f in ('technology.py','reference.json'):
        shutil.copyfile(job/f,out/f)
    shutil.copyfile(HERE/'power.py',out/'power.py')
    tech=library(e13)
    data=dict(traces(e13))
    traffic={}
    meta=dict(pi=wires(IN),cases={},job=digest(job/'job.json'))
    for mode,name in enumerate(CASES):
        m=1<<(mode//2)
        if m not in traffic:
            traffic[m]=stimulus(data,m)
        summary,edges=traffic[m]
        folder=source/name
        payload=gzip.decompress((folder/'local8/netlist.v.gz').read_bytes())
        require(sha256(payload).hexdigest()==read(folder/'local8/buffers.json')['netlist_sha256'],name)
        net=payload.decode()
        (out/(name+'.v.gz')).write_bytes(gzip.compress(payload,compresslevel=9,mtime=0))
        evaluator=parse(net,tech,read(folder/'logic.json')['flops'])
        histories=simulate(evaluator,edges)
        meta['cases'][name]={}
        for case,history in zip(('csa','dots3'),histories):
            label=name+'_'+case
            blob=saif(net,meta['pi'],history)
            (out/(label+'.bin')).write_bytes(compact(history))
            meta['cases'][name][label]=dict(pins=len(history),sha256=sha256(blob.encode()).hexdigest(),
                                            counts=summary[case])
            header=(folder/'screen.tcl').read_text().split('check_setup')[0]
            text=header+f'''read_saif -scope dut work/signals.saif
report_activity_annotation -report_annotated > reports/{label}/coverage.rpt
report_power -digits 9 > reports/{label}/power.rpt
report_power -instances [get_cells *] -digits 9 > reports/{label}/cells.rpt
puts REUSE_POWER_DONE
'''
            (out/(label+'.tcl')).write_text(text)
            print(label,len(history),flush=True)
    save(out/'samples.json',meta)
    save(out/'lock.json',{p.name:digest(p) for p in out.iterdir()})
