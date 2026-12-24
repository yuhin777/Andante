"""Check stability of paired counter measurements across the 5080 app-range repeats."""
import csv
from pathlib import Path
from statistics import mean
import sys
from metrics import check,read,write,groups


def compare(path):
    with open(path/'counters.csv') as inp:
        head,units,*lines=csv.reader(row for row in inp if row.startswith('"'))
    passes=[read(x) for x in path.glob('profile-*.csv')]
    check(len(passes)==2 and len(lines)==64,'pass coverage')
    out={}
    for i,(p,q,line) in enumerate(zip(*passes,lines,strict=True)):
        r=dict(zip(head,line,strict=True))
        key=tuple(p[k] for k in ('case','mode','rep'))
        check(int(r['ID'])==i and r['Kernel Name']=='range' and key not in out,'range')
        check(tuple(q[k] for k in ('case','mode','rep'))==key,'order')
        out[key]={k:factor*int(r[metric]) for k,factor,metric in [
            ('dr',1,'dram__bytes_op_read.sum'),('dw',1,'dram__bytes_op_write.sum'),
            ('lr',32,'lts__t_sectors_op_read.sum'),('lw',32,'lts__t_sectors_op_write.sum')]}
    return out


def main(old,new,out):
    a,b=compare(old),compare(new/'measured')
    check(a.keys()==b.keys(),'pairing')
    out.mkdir(parents=True)
    rows=[]
    for k,z in a.items():
        for arm,n in z.items():
            v=b[k][arm]
            rows.append(dict(case=k[0],mode=k[1],rep=k[2],metric=arm,first_bytes=n,
                repeat_bytes=v,abs_bytes=abs(v-n),pct_repeat=100*abs(n-v)/v if v else None))
    write(out/'repeat.csv',rows)
    stats=[]
    for (mode,metric),v in groups(rows,'mode','metric').items():
        e=[r['pct_repeat'] for r in v if r['pct_repeat'] is not None]
        stats.append(dict(mode=mode,metric=metric,n=len(v),n_nonzero=len(e),
            mae=mean(r['abs_bytes'] for r in v),mean=mean(e) if e else None,maximum=max(e) if e else None))
    write(out/'stability.csv',stats)


if __name__=='__main__':
    main(*(Path(x) for x in sys.argv[1:]))
