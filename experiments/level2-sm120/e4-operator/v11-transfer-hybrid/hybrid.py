"""Eager native attention plus high-reuse traffic. Separate solo, pair and range processes."""
import csv
import ctypes as ct
import gc
import hashlib
import io
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import time

from design import BUNDLE, CASES
from consumer import fixture
from metrics import read,write,groups,score,strong,check,digest
from service import predict
from run import DEVICES,UNIT
from real_predict import HEADER
import contexts as ctx

sys.path.insert(0,str(Path("bundle").resolve()))
import prepared
import torch
import capture
from batch import digest as tensor_hash
from reference import metadata

root=Path(sys.argv[1])
sms=int(sys.argv[2])
phase=sys.argv[3]
check(phase in ('solo','joint','profile') and (phase!='profile' or sms==84),'invalid phase')
if phase!='solo':
    lock=json.loads((root/'cut.json').read_text())
    for path,h in lock['hashes'].items():
        check(digest(root/path)==h,path)
check(prepared.suite.validate(Path("bundle"))==BUNDLE,'bundle')
capture.sources()
cuda=torch.cuda
torch.backends.cuda.matmul.allow_tf32=False
meta=metadata()
check(meta['sms']==sms and cuda.device_count()==1,'GPU')
if phase=='solo':
    (root/"device.json").write_text(json.dumps(meta,indent=2))
else:
    check(meta==json.loads((root/'device.json').read_text()),'device changed')
lib=ct.CDLL(str(root/'host.so'))
ctx.probe=ctx.green=lib
ctx.green_error=''
ctx.sms=sms
_,L,D,_=DEVICES[sms]
cuts={84:(16,24),170:(24,48)}[sms]
sources=json.loads(Path("sources.json").read_text())
rng=random.Random(dict(solo=378,joint=642,profile=311)[phase])
design=read(f'design-{sms}.csv')
cal={r['profile']:r for r in read('calibration.csv')}
events=[cuda.Event(enable_timing=True) for _ in range(5)]
for ev in events:
    ev.record()
gate=cuda.Stream()
flush=torch.empty(384<<20,dtype=torch.uint8,device='cuda').random_()
buf=torch.empty((2048,256),device='cuda',dtype=torch.int32)
cuda.synchronize()


def attention_bytes(key,ni,ta):
    r=next(r for r in design if r['key']==key and r['fan']=='128')
    aux=cal[r['profile']]
    fields=['only','M5',Path('maps')/sources[key]['file'],
            *[r[k] for k in 'length fan local ratio p'.split()],ni,sms-ni,0,r['history_stride'],
            r['k_bytes'],ta,ta,ta,L,D,ta,*[aux[k] for k in 'read write writeback cold_read'.split()],1]
    job=' '.join(map(str,fields))+'\nA 0\n'
    response=subprocess.check_output([root/'solo'],text=True,input=job)
    result,=csv.DictReader(io.StringIO(HEADER+'\n'+response))
    check(result['mode']=='A' and float(result['k_lr'])==0,'A only')
    return {k:float(result[k]) for k in ('lr','lw','dr','dw')}


def get_plan(key,case,ni,pilot):
    bi=ni*4
    period=round(bi*UNIT/(.316*L))
    steps=11*max(1,round(pilot/period/11))
    return dict(case=case,key=key,profile=key.split('/')[-1],bi=bi,ba=(sms-ni)*4,fan=88,pi=period,
                steps=steps,ibytes=steps*bi*UNIT,pilot=pilot)


def launch(mode,rep,task,lag=0,delay=0):
    ctl=mode.startswith('control_')
    op=mode.removeprefix('control_')
    start,ib,ie,ab,ae=events
    ctx.call(lib.flush,gate,flush,buf)
    gate.synchronize()
    record=phase=='profile' and rep>=0
    if record:check(lib.sampling(1)==0,'start')
    ctx.call(lib.delay,gate,800000)
    start.record(gate)
    x.wait_event(start)
    y.wait_event(start)

    def index():
        if lag<0:ctx.call(lib.delay,x,-lag)
        ib.record(x)
        ctx.call(lib.launch_k,x,int(task['bi']),int(task['steps']),int(task['pi']),delay if ctl else 0,k,stamps)
        ie.record(x)

    def attend():
        if lag>0:ctx.call(lib.delay,y,lag)
        ab.record(y)
        with cuda.stream(y):
            main.mapping()
            main.attention()
        ae.record(y)

    if op=='AI' or lag<0:
        attend()
        if op=='AI':x.wait_event(ae)
        index()
    else:
        if op!='A':index()
        if op=='IA':y.wait_event(ie)
        if op!='I':attend()
    x.synchronize()
    y.synchronize()
    if record:check(lib.sampling(0)==0,'stop')
    def ns(e):
        return round(start.elapsed_time(e)*1e6)
    i,j=(ns(ib),ns(ie)) if op!='A' else (0,0)
    a,b=(ns(ab),ns(ae)) if op!='I' else (0,0)
    check((op!='IA' or j<=a) and (op!='AI' or b<=i),'serial overlap')
    span=sm_count=0
    sha=''
    if j:
        z=stamps.cpu().tolist()
        ids={z0[3] for z0 in z}
        check(ids<=zones and all(v[1]>v[0] for v in z),'K placement')
        sm_count=len(ids)
        span=max(v[0] for v in z)-min(v[0] for v in z)
        if not ctl:
            sha=hashlib.sha256(str([v[4] for v in z]).encode()).hexdigest()
            check(sums.setdefault(case,sha)==sha,'K checksum')
    return dict(case=case,rep=rep,mode=mode,lag=lag,ib=i,ie=j,ab=a,ae=b,i_ns=j-i,a_ns=b-a,
                wall_ns=max(j,b)-(min(i,a) if j and b else max(i,a)),
                overlap_ns=max(0,min(j,b)-max(i,a)),sms=sm_count,spread_ns=span,checksum=sha)


def freeze():
    by=groups(samples,'case','mode')
    pred=[]
    for r in plan:
        name=r['case']
        ti=median(v['i_ns'] for v in by[name,'I'])
        ta=median(v['a_ns'] for v in by[name,'A'])
        m=attention_bytes(r['key'],r['bi']//4,ta)
        r.update(m,abytes=m['lr']+m['lw'],adr=m['dr']+m['dw'],ti=ti,ta=ta)
        kl,kd,al,ad=r['ibytes']/ti/L,1/88,r['abytes']/ta/L,r['adr']/ta/D
        for op,lag in [('joint',0),('plus25',int(ti*.25)),('minus25',-int(ta*.25))]:
            for v in ('independent','M5','dual','l2only','dramonly','strong'):
                i,a,w=predict(v,ti,ta,lag,r,L,D)
                pred.append(dict(case=name,mode=op,profile=r['profile'],policy='green',scan='hybrid',
                    lag=lag,target=int(r['profile'] in ('kimi','mistral')),variant=v,
                    strong=int(strong(kl,kd,al,ad)),kl=kl,kd=kd,al=al,ad=ad,i_ref_ns=ti,a_ref_ns=ta,
                    wall_ref_ns=max(ti+max(0,-lag),ta+max(0,lag)),i_pred_ns=i,a_pred_ns=a,wall_pred_ns=w))
    write(root/'plan.csv',plan)
    write(root/'predictions.csv',pred)
    names=['solo.csv','device.json','plan.csv','predictions.csv','host.so','solo']
    lock={'hashes':{k:digest(root/k) for k in names},'time_ns':time.time_ns()}
    (root/'cut.json').write_text(json.dumps(lock,indent=2))


def evaluate():
    by=groups(samples,'case','mode')
    pts=[]
    for r in preds:
        v=by[r['case'],r['mode']]
        check(len(v)==21 and all(int(r['lag'])==x['lag'] for x in v),'coverage')
        pts.append(dict(**r,**{k:median(x[k] for x in v) for k in
                               ('wall_ns','i_ns','a_ns','overlap_ns','spread_ns','sms')}))
    score(pts,root)


plan=[]
lags={}
sums={}
samples=[]
if phase!='solo':
    plan=read(root/'plan.csv')
    preds=read(root/'predictions.csv')
    lags={(r['case'],r['mode']):int(r['lag']) for r in preds}
    sums={r['case']:r['checksum'] for r in read(root/'solo.csv') if r['mode']=='I'}
for idx,(profile,length) in enumerate(CASES):
    key=f'200000/{length}/{profile}'
    main,identity=fixture(torch,profile,length,200000,sources[key])
    ident=root/(profile+'.json')
    if phase=='solo':
        ident.write_text(json.dumps(identity,indent=2))
    else:
        check(identity==json.loads(ident.read_text()),'fixture')
    for ni in (cuts if idx%2==0 else cuts[::-1]):
        case=f'{profile}-{ni}'
        pair,x,y=ctx.streams(ni)
        zones=ctx.coverage(x,y,[ni,sms-ni],root/f'{phase}-{case}.json')
        with cuda.stream(y):
            for _ in range(5):
                main.mapping()
                main.attention()
        y.synchronize()
        if phase=='solo':
            pilot=median(launch('A',rep,None)['a_ns'] for rep in range(-5,0))
            task=get_plan(key,case,ni,pilot)
            plan.append(task)
        else:
            task=next(r for r in plan if r['case']==case)
        k=torch.empty(int(task['ibytes'])//88,dtype=torch.uint8,device='cuda')
        k.random_(generator=torch.Generator(device='cuda').manual_seed(17328))
        stamps=torch.empty((4*ni,5),dtype=torch.int64,device='cuda')
        cuda.synchronize()
        delay=int(median(launch('I',rep,task)['i_ns'] for rep in range(-3,0))) if phase=='solo' else int(task['idle'])
        if phase=='solo':task['idle']=delay
        modes={'solo':['I','A','control_I'],'joint':['joint','plus25','minus25','IA','AI','control_joint'],
               'profile':['I','A','IA','joint']}[phase]
        for rep in range(2 if phase=='profile' else 21):
            rng.shuffle(modes)
            for mode in modes:
                samples.append(launch(mode,rep,task,lags.get((case,mode),0),delay))
        check(identity['results_sha256']==tensor_hash(*main.results) and
              identity['dense_sha256']==tensor_hash(*main.inputs),'changed tensors')
        del x,y,k,stamps
        check(lib.drop_pair(pair)==0,'drop')
        print(phase,case,len(samples),flush=True)
    del main
    gc.collect()
    cuda.empty_cache()
# NCU may launch a second process. Each pass keeps its own timing log.
name=phase if phase!='profile' else 'profile-'+str(time.time_ns())
write(root/(name+'.csv'),samples)
if phase=='solo':freeze()
if phase=='joint':evaluate()

