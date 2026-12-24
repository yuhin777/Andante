"""Time-weighted service distributions, equivalent streams and source correspondence."""
from pathlib import Path
import argparse
import csv
import math
from collections import defaultdict
import tarfile
import io
from metrics import check,read,write,strong


def pct(obs,key,q):
    items=sorted(obs,key=lambda r:r[key])
    n=q*sum(r["both"] for r in items)
    for r in items:
        n-=r["both"]
        if n<=0:
            return r
    return items[-1]


def run(src,ref,out):
    out.mkdir(parents=True,exist_ok=False)
    keys=['kl','kd','al','ad','l2_total','dram_total','served_l2','served_dram','served_a','served_k']
    archive=src/'steps.tar.gz'
    data={(r["profile"],r["length"],r["offset"],r["scenario"]):r for r in read(src/'data.csv')}
    prior={(r["profile"],r["length"],r["offset"],r["scenario"]):r for r in read(ref)}
    check(len(data)==168,"incomplete trace")
    spans=[]; ledger=[]
    with tarfile.open(archive,'r|gz') as stream:
        for entry in stream:
            key=tuple(entry.name.removesuffix('.csv').split('-'))
            p,length,off,scenario=key
            row=data[key]
            check(row==prior[key],"model changed")
            records=csv.reader(io.StringIO(stream.extractfile(entry).read().decode()))
            head=next(records)
            check(head[2:7]==['both','request','active','kl','kd'],"invalid header")
            wall=mixed=full=kbytes=dbytes=total_d=total_l=served=0.
            for count,r in enumerate(records,1):
                start,t,both,req,active,kl,kd,q,w,al,ad,f,g,l2,dram=map(float,r)
                check(abs(wall-start)<.01 and t>0,"step order")
                wall+=t
                l=((kl+q)*f+al*g+w)/l2
                d=((kd+q)*f+ad*g+w)/dram
                check(l<=1.0000001 and d<=1.0000001,"overbooking")
                total_l+=t*l*l2
                total_d+=t*d*dram
                kbytes+=t*kl*f;dbytes+=t*kd*f
                if kl+q>0 and al>0:
                    mixed+=t
                if both>0:
                    check(active==170 and both<=t+1e-6 and q==0 and w==0 and kl>0 and al>0,"not full")
                    i,x,a,y=kl/l2,kd/kl,al/l2,ad/dram
                    s=strong(i,x,a,y)
                    achieved=strong(i*f,x,a*g,y*g)
                    full+=both;served+=both*achieved
                    spans.append(dict(profile=p,length=length,offset=off,scenario=scenario,
                        start=start,cycles=t,both=both,request=int(req),kl=i,kd=x,al=a,ad=y,
                        l2_total=i+a,dram_total=(kd+ad)/dram,served_l2=l,served_dram=d,
                        served_k=i*f,served_a=y*g,f=f,g=g,strong=int(s),served_strong=int(achieved)))
            for field,v in [('l2',total_l),('dram',total_d),('overlap_us',mixed/2730),
                            ('predicted_us',wall/2730+float(row['dispatch_us']))]:
                check(math.isclose(v,float(row[field]),rel_tol=1e-7,abs_tol=.001),(key,field,v,row[field]))
            ledger.append(dict(profile=p,length=length,offset=off,scenario=scenario,steps=count,
                 wall_us=wall/2730,dual_us=mixed/2730,both_us=full/2730,
                 strong_service_us=served/2730,key_fill=dbytes/kbytes,l2=total_l,dram=total_d))
    check(len(ledger)==168 and len(set(tuple(list(r.values())[:4]) for r in ledger))==168,"trace ledger")
    write(out/'ledger.csv',ledger)
    write(out/'spans.csv',spans)
    stats=[];experiments=[]
    for scenario in ("base","ports"):
        for p in ["all",*sorted(set(r["profile"] for r in spans))]:
            ss=[r for r in spans if r['scenario']==scenario and p in ('all',r["profile"])]
            el=[r for r in ledger if r['scenario']==scenario and p in ('all',r["profile"])]
            total=sum(r['both'] for r in ss)
            summary=dict(scenario=scenario,profile=p,steps=sum(r["steps"] for r in el),windows=len(ss),
                 wall_us=sum(r["wall_us"] for r in el),dual_us=sum(r["dual_us"] for r in el),
                 both_us=total/2730,strong_us=sum(r['both']*r['strong'] for r in ss)/2730,
                 strong_pct=100*sum(r['both']*r['strong'] for r in ss)/total,
                 strong_served_pct=100*sum(r['both']*r['served_strong'] for r in ss)/total)
            for field in keys:
                for q in (.05,.5,.95,1.):
                    summary[field+str(int(q*100))]=pct(ss,field,q)[field]
            stats.append(summary)
            if scenario!='ports' or p=='all':continue
            # Keep an actual (joint) vector at each weighted A-DRAM quantile.
            for q in (25,50,90):
                r=pct(ss,'ad',q/100)
                experiments.append(dict(case=f"{p}_{q}",profile=p,quantile=q,length=r['length'],
                    offset=r['offset'],start=r['start'],target=r['strong'],
                    kl=r['kl'],kd=r['kd'],al=r['al'],ad=r['ad']))
    write(out/'weighted.csv',stats)
    write(out/'targets.csv',experiments)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for a in ('input','reference','out'):
        ap.add_argument(a,type=Path)
    args=ap.parse_args()
    run(args.input,args.reference,args.out)
