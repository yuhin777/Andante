"""Compare the fused 586-edge controls against the archived single-key case."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from integrated import CASES,once
from stage import require,HERE,sha,read,save
from power import unpack,CYCLES,cells
from collections import Counter
import gzip
import math
from hashlib import sha256
from vectors import IN

BASE='m1_local'
OLD_POWER='ob4-cim-reuse-power-1215b'


def derive():
    # Use the same checked runner for all cell, load, SAIF, FF and path
    # reports. Only change the two case names and first/second FF widths.
    file=HERE/'audit.py'
    require(sha(file)=='40b7c2696ecd280dff6dff96aa1027cdd4384aefd92de1a532b33ce3d1e5cd24','base verifier')
    script=once(file.read_text(),'from stage import CASES','CASES='+repr(CASES))
    script=once(script,"1652+928*m+(512 if i%2 else m if m>1 else 0)","(1536,1288)[i]")
    script=once(script,"stats['capture']=bool(i%2)","stats['capture']=False")
    script=once(script,'term=1152,quad=356,partial=108',
                'term=(356 if len(ff)==1536 else 108),quad=108,partial=108')
    return script


def check_graph(prior,job):
    for f in ('gates.py','vectors.py','stage.py','power.py','reuse.sv','reuse.tcl'):
        require(sha(HERE/f)==sha(prior/'source'/f),'changed comparison helper '+f)
    folder=Path(str(job)+'.reports/artifacts/reports')
    tech=read(folder/'technology.json')
    for mode,case in enumerate(CASES):
        d=folder/case
        config=read(d/'release.json')
        require(config['parameters']==dict(MODE=mode) and config['top']=='reuse','top parameter')
        counts=read(d/'logic.json')
        tree=read(d/'local8/buffers.json')
        require(tree['limit']==8 and not tree['modules']['reuse']['skipped_high_fanout'],'fanout')
        raw=gzip.decompress((d/'netlist.v.gz').read_bytes())
        net=gzip.decompress((d/'local8/netlist.v.gz').read_bytes())
        require(sha256(raw).hexdigest()==tree['source_sha256']==tree['collapsed_sha256'] and
                sha256(net).hexdigest()==tree['netlist_sha256'],'netlist digest')
        hist=Counter(c for c,*_ in cells(net.decode()))
        require(hist==Counter(counts['cell_counts'])+Counter({tree['buffer']:tree['buffers']}),
                'buffered census')
        require(math.isclose(sum(tech['area_um2'][c]*n for c,n in hist.items()),tree['area_um2']),
                'cell area')


def compare(prior,power,previous,actual):
    baseline=prior/OLD_POWER
    require(sha(prior/'audit-check.json')=='5356603048959785d97e7792b7faa44061a9e1e4eea9642e2bf91af5f3513651' and
            sha(baseline/'lock.json')=='f9db1fa49e378ca4e5dc6c29bb51010d6290368054a33141f48aa515d573a968',
            'original activity')
    require(all(sha(baseline/name)==h for name,h in read(baseline/'lock.json').items()),'base files')
    require(read(baseline/'samples.json')['pi']==read(power/'samples.json')['pi'],'input order')
    output={'logic':{},'cases':{}}
    combined={BASE:previous['map'][BASE],**actual['map']}
    for case,data in combined.items():
        require(data['m']==1 and not data['capture'] and not data['violations'],'one local K bank')
        t=data['slack_ps']
        output['logic'][case]=dict(area_um2=data['area_um2'],flops=data['flops'],
                                  global_max=t['global_max'],global_min=t['global_min'],
                                  response_slack_ps=t['response_max'],
                                  latest_q_ps=940.2545456621752+t['response_max'],
                                  union_arrival_ps=data['union_arrival_ps'])
    for profile in ('csa','dots3'):
        catalog=output['cases'][profile]={}
        base=BASE+'_'+profile
        anchor=previous['power'][base]
        for name in combined:
            label=name+'_'+profile
            sample=anchor if name==BASE else actual['power'][label]
            path=baseline if name==BASE else power
            if name!=BASE:
                count=sum(IN.values())
                a=unpack(path/(label+'.bin'))[:count]
                b=unpack(baseline/(base+'.bin'))[:count]
                require(len(a)==count and a==b,'identical primary histories')
            require(sample['sample']==anchor['sample'] and not sample['warnings'] and
                    sample['cycles']==CYCLES,'activity boundary')
            require(sample['outputs']==anchor['outputs'],'matched output toggles')
            require(all(sample['inputs'][k]['flips']==v['flips'] for k,v in anchor['inputs'].items()),
                    'input toggles')
            stats=sample['transitions_by_owner']
            for field in ('fp_context_ff','scale_bank_ff','key_bank_ff','scale_capture_ff','partial_ff'):
                require(stats[field]==anchor['transitions_by_owner'][field],'context or output state')
            norm=586/2048
            inp=sample['inputs']['response_i']
            cost=sample['per_live_without_q_driver_proxy_pj']
            gate=sample['per_live_d32_pj']
            clock=sample['external_clock_pj']*norm
            response=inp['pj']*norm
            catalog[name]=dict(gate=gate,no_q_proxy=cost,clock=clock,external_q=response,
                               input_ff=inp['ff'],max_input_ff=inp['max_ff'],
                               q_output_proxy=gate-cost,gate_plus_response=gate+response,
                               other_external=sum(d['pj']*norm for k,d in sample['inputs'].items()
                                                  if k!='response_i'),
                               internal=sample['gate_pj']['internal']*norm,
                               switching=sample['gate_pj']['switching']*norm,
                               leakage=sample['gate_pj']['leakage']*norm,
                               savings=anchor['per_live_without_q_driver_proxy_pj']-cost,
                               savings_with_q_load=(anchor['per_live_without_q_driver_proxy_pj']+
                                   anchor['inputs']['response_i']['pj']*norm-cost-response))
            print(profile,name,round(cost,6),round(response,6),flush=True)
    return output


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for item in ('e13','prior','job','power','out'):
        cli.add_argument(item,type=Path)
    opt=cli.parse_args()
    check_graph(opt.prior,opt.job)
    opt.out.mkdir()
    code=opt.out/'joint-check.py'
    code.write_text(derive())
    result=opt.out/'audit.json'
    subprocess.run([sys.executable,'-B',code.resolve(),opt.e13.resolve(),opt.job.resolve(),
                    opt.power.resolve(),result.resolve()],env={**os.environ,
                    'PYTHONPATH':str(HERE)},check=True)
    comparison=compare(opt.prior,opt.power,read(opt.prior/'audit-check.json'),read(result))
    save(opt.out/'comparison.json',comparison)
