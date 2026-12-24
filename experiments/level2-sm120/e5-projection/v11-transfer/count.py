"""Read-only counter checks for pressure.cu. Run AFTER separate unprofiled scoring."""
import csv
import json
from pathlib import Path
from statistics import mean,median
import sys
from metrics import groups,read,write,check,strong,quantile
from run import COLS


def analyze(src,dst):
    dst.mkdir(parents=True)
    dev=json.loads((src/'device.json').read_text())
    check(dev['sms']==84 and (src/'exit').read_text().strip()=='0','expected 5080')
    plan={r['case']:r for r in read(src/'plan.csv')}
    ref={r['case']:r for r in read(src/'points.csv') if r['mode']=='joint' and r['variant']=='dual'}
    jobs=[line.split()[:3] for line in (src/'ranges.txt').read_text().splitlines()]
    log=(src/'profile.log').read_text().splitlines()
    stride=len(jobs)+1
    check(len(log)%stride==0,'partial replay')
    keys=[tuple(j) for j in jobs if int(j[1])>=0]
    with (src/'counters.csv').open() as h:
        head,units,*v=csv.reader(line for line in h if line.startswith('"'))
    check(len(keys)==len(v)==len(plan)*8,'range count')
    for x in head:
        if x.startswith(('dram__','lts__')) and x.endswith('.sum'):
            check(units[head.index(x)]==('byte' if x.startswith('dram') else 'sector'),'units')
    separate=groups(read(src/'solos.csv')+read(src/'pairs.csv'),'case','mode')
    passes=[]
    for start in range(0,len(log),stride):
        check(log[start].startswith('device,'),'replay header')
        lines=list(csv.DictReader(log[start+1:start+stride],fieldnames=COLS))
        check([[r[k] for k in COLS[:3]] for r in lines]==jobs,'replay order')
        for r in lines:
            if int(r['rep'])<0:continue
            name,op=r['case'],r['mode']
            base=separate[name,op]
            i,j,a,b=map(int,(r['ib'],r['ie'],r['ab'],r['ae']))
            span=max(j,b)-(min(i,a) if j and b else max(i,a))
            ov=max(0,min(int(r['iend']),int(r['aend']))-max(int(r['ifirst']),int(r['afirst'])))
            for arm in ('i','a'):
                check(all(r[arm+'check']==p[arm+'check'] for p in base),'reader checksum')
            passes.append(dict(case=name,mode=op,rep=r['rep'],pass_index=start//stride,
                wall_ns=span,overlap_ns=ov,unprofiled_ns=median(int(x['wall_ns']) for x in base),
                unprofiled_overlap_ns=median(int(x['overlap_ns']) for x in base)))
    write(dst/'replays.csv',passes)
    rows=[]
    for ix,((name,rep,op),line) in enumerate(zip(keys,v,strict=True)):
        r=dict(zip(head,line,strict=True))
        check(int(r['ID'])==ix and r['Kernel Name']=='range','ncu ID')
        p=plan[name]
        il,al=[int(p[k+'bytes']) if op!=m else 0 for k,m in [('i','A'),('a','I')]]
        lr=int(r['lts__t_sectors_op_read.sum'])
        dr=int(r['dram__bytes_op_read.sum'])
        rows.append(dict(index=ix,case=name,mode=op,rep=rep,kind=p['kind'],strong=ref[name]['strong'],
                 lr=32*lr,lr_expected=il+al,lw=32*int(r['lts__t_sectors_op_write.sum']),
                 dr=dr,dr_expected=il//int(p['fan'])+al*int(p['unique'])//16,
                 dw=int(r['dram__bytes_op_write.sum']),hit=int(r['lts__t_sectors_op_read_lookup_hit.sum'])/lr,
                 ratio=dr/(32*lr)))
    write(dst/'ranges.csv',rows)
    by=groups(rows,'case','mode')
    results=[]
    for name,p in plan.items():
        pred=ref[name]
        def obs(op,k):
            check(len(by[name,op])==2,'rep')
            return median(x[k] for x in by[name,op])
        kl=obs('I','lr')/float(pred['i_ref_ns'])/dev['l2']
        kd=obs('I','dr')/obs('I','lr')
        al=obs('A','lr')/float(pred['a_ref_ns'])/dev['l2']
        ad=obs('A','dr')/float(pred['a_ref_ns'])/dev['dram']
        results.append(dict(case=name,kind=p['kind'],strong=pred['strong'],kl=kl,kd=kd,al=al,ad=ad,
          counted_strong=int(strong(kl,kd,al,ad)),khit=obs('I','hit'),
          delta_lr=obs('joint','lr')-obs('IA','lr'),delta_dr=obs('joint','dr')-obs('IA','dr'),
          delta_pct=100*(obs('joint','dr')/obs('IA','dr')-1),
          **{x+'_target':p[x] for x in ('kl','kd','al','ad')}))
    write(dst/'physical.csv',results)
    metrics=[]
    for (kind,mode),part in groups(rows,'kind','mode').items():
        for k in ['lr','dr']:
            d=[v[k+'_expected']-v[k] for v in part]
            e=[100*delta/v[k] for delta,v in zip(d,part)]
            metrics.append(dict(kind=kind,mode=mode,metric=k,n=len(d),mape=mean(map(abs,e)),signed=mean(e),
                p95=quantile(list(map(abs,e)),.95),maximum=max(map(abs,e)),mae_bytes=mean(map(abs,d))))
    write(dst/'metrics.csv',metrics)


if __name__=='__main__':
    analyze(*(Path(x) for x in sys.argv[1:]))

