"""Verify mapped costs, annotation, driven loads and separate per-component activity."""
import argparse
from collections import Counter,defaultdict
from functools import cache
import gzip
import math
from pathlib import Path
import re
import sys
from power import PERIOD,CYCLES,cells,digest,unpack,read,require,save
from gates import library,wires,IN,OUT
from stage import CASES

LOAD=3.898
V=0.70
COLS=('internal','switching','leakage','total')


def topology(text,lib,m,capture):
    @cache
    def cap(cell,pin):
        detail=lib[cell].split('    pin ('+pin+') {')[1].split('    pin (')[0]
        return [float(re.search(r'\b'+e+r'capacitance\s*:\s*([.\d]+)',detail)[1])
                for e in ('','rise_','fall_')]
    raw,rise,fall=defaultdict(float),defaultdict(float),defaultdict(float)
    pi=wires(IN)
    ports=set(wires(OUT))
    names={n:n for n in pi}
    gates,ff,drivers={},{},{}
    for cell,inst,pin,y,inputs in cells(text):
        names[y]=inst+'/'+pin
        drivers[y]=inst
        if pin=='QN':
            ff[y]=inputs['D']
        else:
            gates[y]=tuple(inputs.values())
        for p,n in inputs.items():
            a,r,f=cap(cell,p)
            raw[n]+=a
            rise[n]+=r
            fall[n]+=f
    for y in ports:
        require(y in drivers,'port driver')
        raw[y]+=LOAD
        rise[y]+=LOAD
        fall[y]+=LOAD
    @cache
    def roots(net):
        if net not in gates:
            return frozenset([net])
        return frozenset().union(*(roots(i) for i in gates[net]))

    labels={}
    # Identify K, scale, and FP banks and partial pipeline by their driving
    # data sources, stopping at sequential boundaries. QN is inverted.
    for y,d in ff.items():
        types={a.split('[')[0] for a in roots(d) if a.split('[')[0] in IN}
        for field,label in [('payload_i','key_bank'),('scale_i','scale_bank'),
                            ('result_i','fp_context'),('response_i','term')]:
            if field in types:
                require(y not in labels,'ambiguous FF')
                labels[y]=label
    for y,d in ff.items():
        if y in labels:
            continue
        src={labels.get(a) for a in roots(d)}
        if 'key_bank' in src:
            labels[y]='key_capture'
        if 'scale_bank' in src:
            labels[y]='scale_capture'
    for origin,label in [('term','quad'),('quad','partial')]:
        for y,d in ff.items():
            if y not in labels and any(labels.get(a)==origin for a in roots(d)):
                labels[y]=label
    for y in ff:
        labels.setdefault(y,'control')
    counts=Counter(labels.values())
    expected=Counter(key_bank=512*m,scale_bank=32*m,fp_context=384*m,
                     key_capture=512*int(capture),scale_capture=32,term=1152,quad=356,partial=108,
                     control=4+(m if not capture and m>1 else 0))
    require(counts==expected,f'FF accounting {counts!r} vs {expected!r}')
    uses=defaultdict(set)
    def mark(y,label):
        if y in gates and label not in uses[y]:
            uses[y].add(label)
            for parent in gates[y]:
                mark(parent,label)
    for q,d in ff.items():
        mark(d,labels[q])
    for y in ports:
        output=y.split('[')[0]
        role={'enable_o':'steer','read_o':'steer','lhs_o':'fp_context','rhs_o':'fp_context',
              'kscale_o':'scale_capture','active_o':'partial','partial_o':'partial','valid_o':'control'}
        mark(y,role[output])
    owners={}
    for y,inst in drivers.items():
        if y in labels:
            owners[inst]=labels[y]+'_ff'
            continue
        use=uses[y]
        require(use,'orphan gate')
        if 'steer' in use:
            owners[inst]='steering' if len(use)==1 else 'steering_shared'
        elif len(use)>1:
            owners[inst]='shared'
        elif use=={'term'}:
            signal=roots(y)
            owners[inst]=('product' if any(n.startswith('response_i') for n in signal)
                          else 'key_select')
        else:
            owners[inst]=next(iter(use))+'_logic'
    effective={n:max(rise[n],fall[n]) for n in raw}
    return names,drivers,owners,effective,raw


def check_run(path):
    bundle=Path(str(path)+'.reports')
    manifest=read(bundle/'artifact-manifest.json')
    require(manifest['status']=='verified','unverified results')
    for name,item in manifest['files'].items():
        require(digest(bundle/'artifacts'/name)==item['sha256'],name)
    report=bundle/'artifacts/reports'
    sys.path.insert(0,str(path))
    from technology import same_technology
    tech=read(report/'technology.json')
    run=read(bundle/'run.json')
    require(run['state']=='succeeded' and run['environment']['image_id']==tech['expected_image']
            and same_technology(tech,read(path/'reference.json')),'container or technology')
    return report


def audit(path,report,label,graph):
    names,drivers,owners,effective,scalar=graph
    counts=dict(zip(names,unpack(path/(label+'.bin')),strict=True))
    require(all(0<=ones<=CYCLES and 0<=tc<=CYCLES-4 for ones,tc in counts.values()),'counts')
    log=(report/'sta.log').read_text()
    require('REUSE_POWER_DONE' in log and 'Error' not in log and
            re.search(r'^core\s+3333\.00\s+0\.00\s+1666\.50\s*$',log,re.M),'STA status')
    annotation=re.findall(r'^ saif\s+(\S+)',(report/'coverage.rpt').read_text(),re.M)
    require(len(annotation)==len(names) and set(annotation)==set(names.values()),'annotation')
    cells={}
    for line in (report/'cells.rpt').read_text().splitlines()[3:]:
        fields=line.split()
        if fields:
            require(len(fields)==5 and fields[4] not in cells,'table')
            cells[fields[4]]=[float(x)*PERIOD for x in fields[:4]]
    require(cells.keys()==owners.keys(),'coverage')
    total,=[[float(x)*PERIOD for x in line.split()[1:5]]
             for line in (report/'power.rpt').read_text().splitlines() if line.startswith('Total ')]
    require(all(math.isclose(a,b,rel_tol=5e-5) for a,b in zip(total,map(math.fsum,zip(*cells.values())))),
            'power sum')
    require(math.isclose(sum(total[:3]),total[3],rel_tol=1e-6),'power components')
    rows=defaultdict(list)
    for inst,v in cells.items():
        rows[owners[inst]].append(v)
    split={k:dict(count=len(v),**dict(zip(COLS,map(math.fsum,zip(*v))))) for k,v in rows.items()}
    def cost(wire,cap):
        transitions=counts[wire][1] if wire!='clk' else 2*CYCLES
        return 0.5*cap*V**2*transitions/CYCLES*1e-3
    for y,inst in drivers.items():
        require(math.isclose(cost(y,effective[y]),cells[inst][1],abs_tol=1e-13,rel_tol=1e-5),
                f'{inst} {y}: {cost(y,effective[y])} vs {cells[inst][1]}')
    def groups(widths,external):
        result={}
        for field,w in widths.items():
            pins=wires({field:w})
            caps=[LOAD if external else effective[x] for x in pins]
            result[field]=dict(ff=sum(caps),min_ff=min(caps),max_ff=max(caps),
                               flips=sum(counts[x][1] for x in pins),
                               pj=math.fsum(cost(x,c) for x,c in zip(pins,caps)))
        return result
    inputs=groups(IN,False)
    outputs=groups(OUT,True)
    clock=cost('clk',effective['clk'])
    require(math.isclose(clock,cost('clk',scalar['clk'])),'clock model')
    transitions=Counter()
    for y,inst in drivers.items():
        transitions[owners[inst]]+=counts[y][1]
    digital=total[-1]+clock
    qout=outputs['enable_o']['pj']+outputs['read_o']['pj']
    return dict(annotations=len(annotation),cells=len(cells),cycles=CYCLES,
                gate_pj=dict(zip(COLS,total)),owners_pj=split,inputs=inputs,outputs=outputs,
                transitions_by_owner=transitions,
                external_clock_pj=clock,clock_ff=effective['clk'],charged_gate_pj=digital,
                charged_without_q_driver_proxy_pj=digital-qout,
                per_live_d32_pj=digital*586/2048,per_live_without_q_driver_proxy_pj=(digital-qout)*586/2048,
                warnings=sorted({l for l in log.splitlines() if l.startswith('Warning')
                                 and not l.startswith('Warning 1212: work/SIMPLE.lib')}))


def mapping(path):
    report=check_run(path)
    require(digest(report/'job.json')==digest(path/'job.json'),'mapping job checksum')
    job=read(path/'job.json')
    for f,h in job['files'].items():
        require(digest(path/f)==h,'mapping source '+f)
    summary=read(report/'results.json')
    require(summary.keys()==set(CASES),'mapping cases')
    for i,case in enumerate(CASES):
        d=report/case
        stats=summary[case]
        m=1<<(i//2)
        require(stats['flops']==1652+928*m+(512 if i%2 else m if m>1 else 0),'context bits')
        require(not (d/'setup.rpt').read_text().strip(),'constraints')
        require((d/'electrical.rpt').read_text().count('VIOLATED')==stats['violations'],'electrical')
        require('940.2545' in (d/'response_max.rpt').read_text(),'response arrival')
        for label,v in stats['slack_ps'].items():
            found=re.findall(r'^\s*([-\d.]+)\s+slack \((?:MET|VIOLATED)\)',
                             (d/(label+'.rpt')).read_text(),re.M)
            require(min(map(float,found))==v,'timing result '+label)
        stats['capture']=bool(i%2)
        stats['m']=m
        stats['union_arrival_ps']=PERIOD-50-100-stats['slack_ps']['union_max']
        stats['context_arrival_ps']=PERIOD-50-100-stats['slack_ps']['context_max']
    return summary,report


def compare(e13,job,power,out):
    from hashlib import sha256
    summary,folder=mapping(job)
    data=check_run(power)
    require(digest(data/'lock.json')==digest(power/'lock.json'),'activity lock')
    require(all(digest(power/name)==h for name,h in read(power/'lock.json').items()),'power inputs')
    samples=read(power/'samples.json')
    require(samples['job']==digest(job/'job.json') and samples['pi']==wires(IN),'activity identity')
    lib=library(e13)
    result={}
    for case,stats in summary.items():
        blob=gzip.decompress((power/(case+'.v.gz')).read_bytes())
        ref=read(folder/case/'local8/buffers.json')
        require(sha256(blob).hexdigest()==ref['netlist_sha256'] and
                stats['area_um2']==ref['area_um2'],'netlist or area')
        graph=topology(blob.decode(),lib,stats['m'],stats['capture'])
        for profile in ('csa','dots3'):
            label=case+'_'+profile
            v=audit(power,data/label,label,graph)
            sample=samples['cases'][case][label]
            require(sample['pins']==v['annotations'],'checked pins')
            counts=Counter()
            for row in sample['counts']:
                counts.update(row)
            require(counts['live']==2048 and counts['read']==2048//stats['m'] and
                    counts['response_flips']==v['inputs']['response_i']['flips'],'stimuli')
            v['sample']=counts
            result[label]=v
            print(label,round(v['per_live_d32_pj'],6),v['annotations'],flush=True)
    require(not out.exists(),'Use a fresh result')
    save(out,dict(map=summary,power=result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('e13','job','power','out'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    compare(args.e13,args.job,args.power,args.out)
