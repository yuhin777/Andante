"""Verify the fetched D32 job and recover actual response-pin capacitance ranges."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import math
from pathlib import Path
import re
import sys
import tempfile
from screen import HERE, MODES, PERIOD, TCL, read, require, save, sha, stage


def pins(text,lib,n):
    roles = ('ll','lh','hl','hh','e0','e1','sign') if n==224 else ('f','e0','e1','sign')
    loads = defaultdict(list)
    for cell,inst,body in re.findall(r"^  (\w+_ASAP7_75t_R) (\w+) \(\n(.*?)\n  \);",text,re.S|re.M):
        for pin,idx in re.findall(r"^    \.(\w+)\(response_i\[(\d+)\]\)",body,re.M):
            require(lib[cell,pin]['role']=='input','Output at response')
            loads[int(idx)].append((cell,pin))
    require(set(loads)==set(range(n)) and sum(map(len,loads.values()))==text.count('(response_i['),
            'Incomplete response-pin accounting')
    data = {}
    for idx,targets in loads.items():
        values = {edge:[sum(lib[key][edge][j] for key in targets) for j in range(2)] for edge in ('rise','fall')}
        data[idx]=dict(role=roles[idx%len(roles)],fanout=len(targets),**values)
    return data


def case(folder,mode,job,tech,lib,held=False):
    from flow import mapping, area_ledger
    s = read(folder/'summary.json')
    rel = read(folder/'release.json')
    require(rel['parameters']==dict(MODE=mode) and rel['top']=='d32','Mode')
    prefix = f'reports/{folder.name}'
    expected = mapping(rel).replace('reports/',prefix+'/')
    require(expected==(folder/'map.ys').read_text(),'Recipe')
    census = area_ledger(read(folder/'area.json'),tech,'d32')
    raw = gzip.decompress((folder/'netlist.v.gz').read_bytes())
    net = gzip.decompress((folder/'local8/netlist.v.gz').read_bytes())
    buf = read(folder/'local8/buffers.json')
    require(hashlib.sha256(raw).hexdigest()==buf['collapsed_sha256']==buf['source_sha256'] and
            hashlib.sha256(net).hexdigest()==buf['netlist_sha256'],'Netlist')
    cells = Counter(re.findall(r"^  (\w+_ASAP7_75t_R) \w+ \($",net.decode(),re.M))
    expected_ff = 532
    if held:
        expected_ff += 128 if mode < 9 else 96 if mode >= 18 else 0
    require(cells==Counter(census['cell_counts'])+Counter({buf['buffer']:s['buffers']})
            and census['flops']==s['flops']==expected_ff,'Cell counts')
    require(math.isclose(sum(tech['area_um2'][c]*num for c,num in cells.items()),s['area_um2']),
            'Charged cell area')
    require(buf['limit']==8 and not buf['modules']['d32']['skipped_high_fanout'],'Fanout')
    log = (folder/'sta.log').read_text()
    require('Error' not in log and 'D32_DONE' in log and ' time 1ps' in log and ' capacitance 1fF' in log
            and re.search(r'^core\s+3333\.00\s+0\.00\s+1666\.50\s*$',log,re.M),'Clock or units')
    warnings = re.findall(r'^Warning.*',log,re.M)
    require(len(warnings)==10 and all(x.startswith('Warning 1212: work/SIMPLE.lib') for x in warnings),
            'Unknown warnings')
    actual = (folder/'screen.tcl').read_text()
    tcl = TCL.replace('{key_i* read_i}', '{key_i* read_i load_key_i}') if held else TCL
    require(actual==tcl.replace('@OUT@',prefix).replace('@CQ@',str(job['query_cq_ps']))
                        .replace('@PERIOD@',str(PERIOD)),'Constraints')
    require(not any((folder/f).read_text().strip() for f in ('setup.rpt','electrical.rpt')),
            'Electrical or setup diagnostic')
    inputs = pins(net.decode(),lib,s['ports'][0])
    result = {}
    for side in ('max','min'):
        worst = float(re.search(r'^worst slack '+side+r' ([-\d.]+)$',log,re.M)[1])
        require(worst>=0 and float(re.search(r'^tns '+side+r' ([-\d.]+)$',log,re.M)[1])==0,'WNS/TNS')
        for family in ('global','key','steer','reg','response','partials'):
            name = family+'_'+side
            report = (folder/(name+'.rpt')).read_text()
            slack = list(map(float,re.findall(r'^\s*([-\d.]+)\s+slack \(MET\)',report,re.M)))
            require(len(slack)==(8 if family=='global' else 1) and min(slack)>=0,name)
            target = worst if family=='global' else s['slack_ps'][name]
            require(abs(min(slack)-target)<.001,'Slack '+name)
            if family=='response':
                cap,pol,idx = re.search(r'^\s*\d+\s+([.\d]+)\s+20\.0000\s+0\.0000\s+[.\d]+\s+([v^]) response_i\[(\d+)\] \(in\)',report,re.M).groups()
                required = inputs[int(idx)]['rise' if pol=='^' else 'fall'][int(side=='max')]
                require(abs(required-float(cap))<.00011,(name,required,cap))
                result[side+'_response_role'] = inputs[int(idx)]['role']
    for label,allow in [('all',lambda _:True),('pp',lambda x:x['role'] in ('ll','lh','hl','hh'))]:
        subset = [row for row in inputs.values() if allow(row)]
        if not subset:
            continue
        high = [max(v['rise'][1],v['fall'][1]) for v in subset]
        low = [min(v['rise'][0],v['fall'][0]) for v in subset]
        result[label] = dict(total_bits=len(high),min_ff=min(low),max_ff=max(high),
                             sum_high_ff=sum(high),mean_high_ff=sum(high)/len(high))
    return dict(summary=s,inputs=inputs,loads=result,setup_response_budget_ps=
                {p:p-PERIOD+s['slack_ps']['response_max']+job['query_cq_ps'] for p in (3333,2500,2000)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('results','staged','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--held',action='store_true')
    args = parser.parse_args()
    if args.held:
        from held import stage as prepare, CASES
    else:
        prepare, CASES = stage, dict(enumerate(MODES))
    dest = args.staged.resolve()
    bundle = Path(str(dest)+'.reports')
    folder = bundle/'artifacts/reports'
    job = read(folder/'job.json')
    with tempfile.TemporaryDirectory() as d:
        staged = Path(d)/'source'
        prepare(args.results,staged)
        require(read(staged/'job.json')==job==read(dest/'job.json'),'Source binding')
    for name,h in job['files'].items():
        require(sha(dest/name)==h,name)
    manifest = read(bundle/'artifact-manifest.json')
    require(manifest['status']=='verified','Artifact manifest')
    for name,row in manifest['files'].items():
        require(sha(bundle/'artifacts'/name)==row['sha256'],name)
    sys.path[:0] = [str(dest),str(HERE.parents[1])]
    from root_repair import libraries
    from technology import same_technology
    lib = libraries(args.results/'20261214-v2-timing-closure/t3-andante-map-a/work')
    tech = read(folder/'technology.json')
    actual = read(bundle/'run.json')
    require(actual['state']=='succeeded' and actual['environment']['image_id']==tech['expected_image']
            and same_technology(tech,read(dest/'reference.json')),'Tool identity')
    data = {}
    for i,name in CASES.items():
        data[name] = case(folder/name,i,job,tech,lib,args.held)
        print(name,data[name]['loads'])
    require(read(folder/'results.json')=={n:d['summary'] for n,d in data.items()},'Aggregate drift')
    require(not args.output.exists(),'Use a fresh audit output')
    save(args.output,data)


if __name__=='__main__':
    main()
