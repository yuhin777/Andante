"""Post-hoc diagnostics only. Keep every original solo label and forecast unchanged."""
import argparse
import json
from pathlib import Path
from statistics import mean,median
from metrics import check,read,write,groups,strong


def exposure(paths,ports,dst):
    dst.mkdir(parents=True)
    other=json.loads(ports.read_text())
    out=[]
    for tag,path in zip(('pressure','hybrid','matched'),paths,strict=True):
        for r in read(path/'points.csv'):
            if r['variant']!='dual':continue
            l,k,a,d=(float(r[x]) for x in ('kl','kd','al','ad'))
            check(strong(l,k,a,d)==bool(int(r['strong'])),'original label')
            for capacity,lr,dr in [('registered',6241.524,1669.707),('alternate',other['L2'],other['DRAM'])]:
                for phase in ['solo','after']:
                    # Same solo bytes divided by the durations of each entire arm.
                    # After is a diagnostic and cannot be used to score the forecaster.
                    x,y=[1 if phase=='solo' else float(r[z+'_ref_ns'])/float(r[z+'_ns']) for z in ('i','a')]
                    kl,al,ad=l*x*6241.524/lr,a*y*6241.524/lr,d*y*1669.707/dr
                    out.append(dict(test=tag,scan=r['scan'],case=r['case'],mode=r['mode'],
                        registered=r['strong'],capacity=capacity,phase=phase,kl=kl,kd=k,al=al,
                        total=kl+al,ad=ad,qualifies=int(strong(kl,k,al,ad))))
    write(dst/'offers.csv',out)
    rows=[]
    for (test,part,c,p),v in groups(out,'test','scan','capacity','phase').items():
        s=[r for r in v if int(r['registered'])]
        joint=[r for r in s if r['mode']=='joint']
        rows.append(dict(test=test,scan=part,capacity=c,phase=p,n=len(v),strong=len(s),
            retained=sum(r['qualifies'] for r in s),new=sum(r['qualifies'] for r in v if not int(r['registered'])),
            joint=len(joint),joint_retained=sum(r['qualifies'] for r in joint)))
    write(dst/'membership.csv',rows)


def timing(before,repeat,dst):
    check((repeat/'exit').read_text().strip()=='0','diagnostic')
    cases=[]
    for folder in [before,repeat/'pre',repeat/'measured',repeat/'post']:
        check((folder/'cut.json').read_bytes()==(before/'cut.json').read_bytes(),'changed forecast')
        paths=sorted(folder.glob('profile-*.csv'))
        runs=[read(p) for p in paths]
        check(all(len(v)==64 for v in runs) and len(paths)==(2 if (folder/'counters.csv').exists() else 1),'runs')
        for idx,group in enumerate(zip(*runs,strict=True)):
            r=group[0]
            check(all(all(v[k]==r[k] for k in ('case','mode','rep','checksum')) for v in group),'replay')
            cases.append(dict(case=r['case'],mode=r['mode'],rep=r['rep'],index=idx,
                phase='first' if folder==before else folder.name,
                wall_ns=median(int(u['wall_ns']) for u in group)))
    write(dst/'perturbation.csv',cases)
    cmp=[]
    base=groups(read(before/'joint.csv')+read(before/'solo.csv'),'case','mode')
    for (case,mode,rep),v in groups(cases,'case','mode','rep').items():
        d={z['phase']:z['wall_ns'] for z in v}
        plain=median(int(z['wall_ns']) for z in base[case,mode])
        ref=mean([d['pre'],d['post']])
        cmp.append(dict(case=case,mode=mode,rep=rep,plain=plain,**d,original_pct=100*(d['first']/plain-1),
            repeat_pct=100*(d['measured']/ref-1),stability_pct=100*(d['post']/d['pre']-1)))
    write(dst/'timing.csv',cmp)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ['pressure','hybrid','matched','ports','before','repeat','out']:
        parser.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args()
    exposure([args.pressure,args.hybrid,args.matched],args.ports,args.out)
    timing(args.before,args.repeat,args.out)
