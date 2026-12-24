"""Offline summaries. No measurements or subgroup labels enter any forecast."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean,median,geometric_mean
from metrics import groups,read,write,check,quantile


def panels(tag,dev,points):
    for (model,),rows in groups(points,'variant').items():
        subsets=[('pooled','all',rows)]
        if tag=='native':
            subsets.extend((k,'all',v) for (k,),v in groups(rows,'policy').items())
            subsets.extend(('pooled','fit4' if flag else 'unfit3',[r for r in rows if
                     (r['profile'] in ('mistral','kimi','ernie','dots_bf'))==flag]) for flag in (0,1))
        if tag=='pressure':
            subsets.extend(('pooled',k,v) for (k,),v in groups(rows,'scan').items())
        for placement,sub,sample in subsets:
            for label in ('all','strong','target','other'):
                part=[r for r in sample if label=='all' or
                      (int(r['strong'])==0 if label=='other' else int(r[label]))]
                for arm in ['i','a','wall']:
                    er=[];dif=[];si=[];sp=[];pp=[]
                    for r in part:
                        d,x,base=[float(r[arm+s]) for s in ('_pred_ns','_ns','_ref_ns')]
                        dif.append((d-x)/1000)
                        er.append(100*(d-x)/x)
                        si.append(x/base)
                        sp.append(d/base)
                        pp.append(100*abs(x-d)/base)
                    row=dict(device=dev,test=tag,placement=placement,subset=sub,panel=label,variant=model,
                             arm=arm,n=len(part),geometries=len({r['case'] for r in part}),
                             families=len({r['profile'] for r in part}))
                    a=list(map(abs,er))
                    yield dict(**row,**(dict(mape=mean(a),signed=mean(er),p95=quantile(a,.95),
                        maximum=max(a),mae_us=mean(map(abs,dif)),above15=sum(x>15 for x in a),
                        slow_obs=mean(si),slow_pred=mean(sp),mae_pp=mean(pp)) if a else
                        dict.fromkeys(('mape','signed','p95','maximum','mae_us','above15','slow_obs','slow_pred','mae_pp'))))


def impact(proj,ledger,dst):
    # Fixed intervals. No rescheduling. Strong-only exposure uses service
    # after grants, which has the same classification for these traces.
    key=['profile','length','offset','scenario']
    spans=groups(read(ledger),*key)
    trials=[r for r in read(proj) if r['scenario']=='ports']
    rows=[]
    for r in trials:
        segment,=spans[tuple(r[k] for k in key)]
        wall=float(r['predicted_us'])
        check(abs(float(segment['wall_us'])+float(r['dispatch_us'])-wall)<1e-5,'wall boundary')
        for coverage,amount in [('strong',float(segment['strong_service_us'])),
                                ('mixed',float(segment['dual_us'])),('whole',wall)]:
            for err in [0,10,15,25,40]:
                extended=wall+amount*(1/(1-err/100)-1)
                rows.append(dict(profile=r['profile'],length=r['length'],offset=r['offset'],
                    exposure=coverage,underestimate_pct=err,before_us=wall,affected_us=amount,after_us=extended,
                    **{k:float(r[k+'_us'])/extended if r[k+'_us'] else None
                       for k in ('native','best','v10','serial')}))
    write(dst/'fixed-path.csv',rows)
    result=[]
    for (scope,e),cells in groups(rows,'exposure','underestimate_pct').items():
        for baseline in ('native','best','v10','serial'):
            x=[median(r[baseline] for r in t) for t in groups(cells,'profile','length').values() if t[0][baseline]]
            check(len(x)==(21 if baseline=='best' else 28),'shape count')
            result.append(dict(exposure=scope,underestimate_pct=e,baseline=baseline,shapes=len(x),
                wins=sum(v>1 for v in x),speedup=geometric_mean(x),minimum=min(x)))
    write(dst/'fixed-summary.csv',result)


def main():
    ap=ArgumentParser(description=__doc__)
    for x in ['out','projection','ledger','pressure5080','pressure5090','native5080','native5090',
              'hybrid5080','hybrid5090','matched5080','matched5090']:
        ap.add_argument('--'+x,required=True,type=Path)
    a=ap.parse_args()
    a.out.mkdir(parents=True)
    result=[]
    for dev in ('5080','5090'):
        for tag in ('pressure','native','hybrid','matched'):
            src=getattr(a,tag+dev)
            pts=read(src/'points.csv')
            if tag=='native':
                pts=[r for r in pts if r['scan']=='real']
            if tag=='pressure':
                family={r['case']:r['profile'] for r in read(src/'plan.csv')}
                for r in pts:r['profile']=family[r['case']]
            check(len([r for r in pts if r['variant']=='dual'])==
                  {'pressure':87,'native':168,'hybrid':42,'matched':24}[tag],'design')
            result.extend(panels(tag,dev,pts))
    write(a.out/'scores.csv',result)
    impact(a.projection,a.ledger,a.out)


if __name__=='__main__':
    main()
