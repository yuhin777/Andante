"""Verify the hybrid binding, isolated placement, timing and optional 5080 ranges."""
import csv
import json
import sys
from statistics import mean,median
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v11-pressure'))
from metrics import digest,read,write,check,groups,strong,quantile
from run import DEVICES


def audit(src,dst):
    check((src/'exit').read_text().strip()=='0','run failed')
    dst.mkdir(parents=True)
    lock=json.loads((src/'cut.json').read_text())
    for path,h in lock['hashes'].items():check(digest(src/path)==h,'hash')
    sms=json.loads((src/'device.json').read_text())['sms']
    _,L,D,_=DEVICES[sms]
    by=groups(read(src/'solo.csv')+read(src/'joint.csv'),'case','mode')
    plan={r['case']:r for r in read(src/'plan.csv')}
    pred=groups(read(src/'predictions.csv'),'case','mode','variant')
    check(len(plan)==14 and len(by)==126 and len(pred)==252,'matrix')
    def ns(c,m,k):
        t=by[c,m]
        check(len(t)==21 and sorted(int(r['rep']) for r in t)==list(range(21)),'missing repeats')
        return median(float(v[k]) for v in t)
    ctl=[]
    for c,r in plan.items():
        for phase in ['solo','joint']:
            z=json.loads((src/(phase+'-'+c+'.json')).read_text())['zones']
            check(not set(z[0])&set(z[1]) and [len(s) for s in z]==[int(r[k])//4 for k in ('bi','ba')],'SM sets')
        for mode in ('IA','AI','control_I','control_joint','I','A','joint','plus25','minus25'):
            ov=ns(c,mode,'overlap_ns')
            if mode in ('IA','AI','I','A','control_I'):check(not ov,'serial overlap')
        ti,ta=ns(c,'I','i_ns'),ns(c,'A','a_ns')
        p,=pred[c,'joint','dual']
        check(float(p['i_ref_ns'])==ti and float(p['a_ref_ns'])==ta,'solo')
        ctl.append(dict(case=c,strong=p['strong'],idle_ratio=ns(c,'control_I','i_ns')/ti,
             idle_a=ns(c,'control_joint','a_ns')/ta,idle_i=ns(c,'control_joint','i_ns')/ns(c,'control_I','i_ns'),
             hot_a=ns(c,'joint','a_ns')/ta,hot_i=ns(c,'joint','i_ns')/ti,
             lag=ns(c,'joint','ab')-ns(c,'joint','ib'),sms=ns(c,'joint','sms'),
             min_overlap=min(int(v['overlap_ns']) for v in by[c,'joint']),
             paired_k_offered=float(r['ibytes'])/ns(c,'joint','i_ns')/L,
             paired_ad=float(r['adr'])/ns(c,'joint','a_ns')/D))
    write(dst/'controls.csv',ctl)
    if sms==170:
        check(not list(src.glob('profile*')) and not (src/'counters.csv').exists(),'target counters')
        return
    passes=[read(x) for x in sorted(src.glob('profile-*.csv'))]
    with open(src/'counters.csv') as f:
        head,units,*counters=csv.reader(l for l in f if l.startswith('"'))
    check(passes and all(len(p)==len(counters)==112 for p in passes),'ranges')
    rows=[]
    for i,v in enumerate(counters):
        h=dict(zip(head,v,strict=True))
        check(int(h['ID'])==i and h['Kernel Name']=='range','id')
        fst=passes[0][i]
        c,m=fst['case'],fst['mode']
        check(all(all(run[i][k]==fst[k] for k in ('case','mode','rep')) for run in passes),'pass order')
        r=plan[c]
        il=0 if m=='A' else int(r['ibytes'])
        lr=0 if m=='I' else float(r['lr'])
        dr=0 if m=='I' else float(r['dr'])
        lw=0 if m=='I' else float(r['lw'])
        dw=0 if m=='I' else float(r['dw'])
        row=dict(case=c,mode=m,rep=fst['rep'],idx=i,lr=int(h['lts__t_sectors_op_read.sum'])*32,
              lw=int(h['lts__t_sectors_op_write.sum'])*32,dr=int(h['dram__bytes_op_read.sum']),
              dw=int(h['dram__bytes_op_write.sum']),lr_pred=il+lr,dr_pred=il/88+dr,lw_pred=lw,dw_pred=dw,
              hit=int(h['lts__t_sectors_op_read_lookup_hit.sum'])/int(h['lts__t_sectors_op_read.sum']),
              wall_ns=ns(c,m,'wall_ns'),profile_wall_ns=median(int(p[i]['wall_ns']) for p in passes),
              min_overlap=min(int(p[i]['overlap_ns']) for p in passes),passes=len(passes))
        rows.append(row)
    write(dst/'ranges.csv',rows)
    observed=groups(rows,'case','mode')
    traffic=[]
    for c,r in plan.items():
        def value(mode,*ks):
            pair=observed[c,mode]
            check(len(pair)==2,'counter repeats')
            return median(sum(t[k] for k in ks) for t in pair)
        kl=value('I','lr')/float(r['ti'])/L
        kd=value('I','dr')/value('I','lr')
        al=value('A','lr','lw')/float(r['ta'])/L
        ad=value('A','dr','dw')/float(r['ta'])/D
        p,=pred[c,'joint','dual']
        traffic.append(dict(case=c,strong=p['strong'],counted_strong=int(strong(kl,kd,al,ad)),
            kl=kl,kd=kd,al=al,ad=ad,delta_dr=value('joint','dr')-value('IA','dr'),
            delta_pct=100*(value('joint','dr')/value('IA','dr')-1),p_ad=p['ad']))
    write(dst/'physical.csv',traffic)
    errors=[]
    for (m,),v in groups(rows,'mode').items():
        for k in ('lr','lw','dr','dw'):
            delta=[r[k+'_pred']-r[k] for r in v]
            e=[100*d/r[k] for d,r in zip(delta,v) if r[k]]
            a=list(map(abs,e))
            errors.append(dict(mode=m,metric=k,n=len(delta),n_nonzero=len(e),mae_bytes=mean(map(abs,delta)),
                mape=mean(a) if a else None,signed=mean(e) if a else None,p95=quantile(a,.95) if a else None,
                maximum=max(a) if a else None))
    write(dst/'metrics.csv',errors)

if __name__=='__main__':
    audit(*(Path(v) for v in sys.argv[1:]))

