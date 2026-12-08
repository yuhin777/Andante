"""Derive the three B32 targets from independent calibrations and physical slot unions."""
import argparse
import sys
from pathlib import Path
import csv
import json
from math import ceil
from array import array

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("e3", type=Path, help="Independent microarchitecture calibration CSV")
p.add_argument("prefixes", type=Path, help="Independent E4 prefix measurements")
p.add_argument("calibration", type=Path, help="E4 directory with calibration.json and predictions/")
p.add_argument("fixtures", type=Path, help="Directory with h128, h256 and h512 slot captures")
p.add_argument("--omit-drain-admission", action="store_true",
               help="Sensitivity omitting the fixed submission allowance when all scans are absent")
args = p.parse_args()
if sys.byteorder != "little" or array("i").itemsize != 4 or not __debug__:
    raise RuntimeError("Use Python with assertions and little-endian int32")
CAL, FIX, E3 = args.calibration, args.fixtures, args.e3
P = json.loads(args.prefixes.read_text())
PREP = json.loads((CAL / "predictions/b32-h128k-q1024.json").read_text())["cycles"]["prepare"]
US = {c['key']:c['baseline']['native_us'] for c in P['checks']}
with E3.open() as f:
    bench = {r['probe']:float(r['median']) for r in csv.DictReader(f)}
service = json.loads((CAL / 'calibration.json').read_text())['cycles_per_unit']
CLOCK = 2_895_000  # SM cycles per ms
SM, N, L2 = 170, 32*1024, 96*1024**2
BF16, FP8 = 64*640*(512+64)//2048, 64*640*448//4096
ATT = max((BF16*32+FP8*16)//4,FP8*32//4)
DRAM = 16*32*13_801/4/2895
LINK = 128*32*2317/2895
COLD = (2*US['642807/84']-US['642807/86'])*2895
PASS = (US['642807/86']-US['642807/84'])*2895
MAP = (service['count_ids']+service['map_batch'])*SM*8
BASE = 5_501
ACCEPT = 1_336
FIRST = [64,512,128,448,192,384,256,320]
# Original preparation DAG in source order. Ignore tiny on-chip and metadata work.
stages=[]
def stage(name, count, read_bytes, written_bytes):
    peak = count/(256*SM)
    mem = (max(0,read_bytes-L2)+max(0,written_bytes-L2))/DRAM
    stages.append(dict(name=name,mac=count,math_cycles=peak,dram_cycles=mem,cycles=max(peak,mem)))
def mat(name,x,y,n=N,width=2):
    stage(name,n*x*y,2*(n*x+x*y),width*n*y)
def trans(name,x,y=None):
    stage(name,0,x,x if y is None else y)
mat('q_a',4096,1024)
trans('norm',N*1024*2)
mat('q_b',1024,64*512)
trans('q_rope',N*64*512*2)
mat('kv',4096,512)
trans('kv_rope',N*512*2)
mat('index_q',1024,64*128)
trans('index_rope',N*64*128*2)
mat('q_hadamard',128,128,N*64)
mat('head_weights',4096,64)
for width in (512,128):
    mat(f'compress_{width}',4096,4*width,width=4)
    trans(f'pool_{width}',(N-4*32)*2*width*4,N//4*width*2)
    trans(f'rotate_{width}',N//4*width*2)
mat('key_hadamard',128,128,N//4)
trans('pack_q',N*64*128*2,N*64*68)
trans('pack_k',N//4*128*2,N//4*68)
trans('append',N*5//4*512*2,N*5//4*584)
PREP0=sum(x['math_cycles'] for x in stages)
PREP1=sum(x['cycles'] for x in stages)
def flights(n,latency):
    # At most one issue per edge, with 204 credits. Reply frees credit next edge.
    return ((n-1)//204)*(latency+1)+(n-1)%204+latency
def scan(pos,j,estimated):
    v=[(pos+r+1)//4 for r in range(8)]
    g=(v[-1]+15)//16
    latency=525 if estimated else 260
    q=max(8*152+latency,flights(8*144,latency)+2)
    start=ACCEPT+1+q
    start+=(3*j-start)%512
    grant=start+(7 if estimated else 6)*512+512
    # Last regular merge of each row, then the eight final merges.
    regular=[a+((k-1-a)//512)*512 for k,a in zip(v,FIRST)]
    last=max((rg//16-1)*512+64*r+144+1664 for r,rg in enumerate(regular))
    close=max(g*512+80,last)
    export=3+flights(8*64,263 if estimated else 260)+1
    fence=grant+close+8*1664+export
    return grant,fence,g,sum(v),v[-1],close-g*512,export
def slots(h,name,w):
    cols=128 if name=='local' else 512
    seen=set()
    with (FIX/f'h{h}'/(name+'.bin')).open('rb') as fd:
        for idx in range(170*w,min(170*(w+1),4096)):
            first=(idx//2%32)*1024+idx//64*16+(idx%2)*8
            fd.seek(first*cols*4)
            buf=array('i')
            buf.fromfile(fd,cols*8)
            seen.update(buf)
    assert seen and min(seen) >= 0
    return len(seen)*576+len({x//4 for x in seen})*32
def result(full,sparse,b):
    return dict(full_ms=full/CLOCK,full_speedup=b['final_write']/full,
                sparse_ms=sparse/CLOCK,sparse_speedup=b['sparse_cycles']/sparse)
def run(h):
    p=json.loads((CAL/f'predictions/b32-h{h}k-q1024.json').read_text())
    b=p['estimated_edges']
    prep=p['cycles']['prepare']
    assert prep == PREP
    layers={}
    wave_kv=[0]+[slots(h,'local',w)+slots(h,'extra',w) for w in range(25)]
    for estimate in [False,True]:
        waves=[]
        total=BASE
        first=None
        groups=scores=0
        for w in range(26):
            scans=max(0,min(SM,4096-SM*w))
            prev=0 if not w else min(SM,4096-SM*(w-1))
            rows=8*prev
            key_by_req={}
            key_link=0
            scan_end=0
            for j in range(scans):
                pair=w*85+j//2
                pos=h*1024-1024+pair//32*16+j%2*8
                grant,fence,g,v,visible,tail,export=scan(pos,j,estimate)
                if w==0:
                    first=min(first if first is not None else 1<<60,BASE+grant)
                n=(2*visible+(visible+7)//8)*32
                key_by_req[pair%32]=max(n,key_by_req.get(pair%32,0))
                key_link+=n
                groups+=g
                scores+=v
                scan_end=max(scan_end,fence)
            scan_read=scans*8*4608
            key_distinct=sum(key_by_req.values())
            # Conservative lookup floor uses minimum footer and page-table traffic.
            lookup=key_link+scan_read+scans*8*2048+rows*(2*640*584+65536*2+256+2048+3*2560+256)
            unique=key_distinct+scan_read+wave_kv[w]+rows*65536
            dirty=scans*8*2048+rows*(65536+256+2560)
            cache=0 if w==0 else L2
            dram_min=max(0,unique-cache)+max(0,dirty-L2)
            dram_case=unique+dirty+rows*(2048+640*4+256)
            # Lookup, fill and drain use separate ports. Capacity bounds apply per wave.
            link_floor=ceil(lookup/LINK)
            dram_floor=ceil(dram_min/DRAM)
            mshr_floor=ceil(max(0,unique-cache)/32*254/(128*192))
            memory=max(link_floor,dram_floor,mshr_floor)
            if estimate:
                memory=max(memory,ceil(dram_case/(bench['dram_copy']/2.895)))
            consumer=0
            if prev:
                if estimate:
                    consumer=ceil(ACCEPT+1+16*PASS+MAP+(COLD if w==1 else 0))
                else:
                    # Both passes need at least the mandatory FP8 shared writes
                    # and two reads (QK and XV), plus rotary transpose traffic.
                    shared=ceil(2*640*(448*3+128*2)/128)
                    consumer=ACCEPT+1+8*max(ATT,shared)
            if not scans and args.omit_drain_admission:
                consumer -= ACCEPT + 1
            cost=max(scan_end,consumer,memory)
            waves.append(dict(wave=w+1,readers=scans,consumers=prev,scan=scan_end,consumer=consumer,
                              floor_l2=link_floor,floor_dram=dram_floor,floor_mshr=mshr_floor,
                              memory=memory,unique_kv_bytes=wave_kv[w],key_lookup_bytes=key_link,
                              distinct_key_bytes=key_distinct,cycles=cost))
            total+=cost+int(w<25)
        assert scores==p['work']['visible_scores']
        layers['achievable' if estimate else 'resource']=dict(
            **result(total+(prep if estimate else PREP1),total-first,b),
            fixed_prep=result(total+prep,total-first,b),first_qk_post_prep=first,
            before_prep_cycles=total,scan_sum_ms=sum(i['scan'] for i in waves)/CLOCK,
            consumer_sum_ms=sum(i['consumer'] for i in waves)/CLOCK,
            memory_bound_waves=sum(i['memory']==i['cycles'] for i in waves),
            waves=waves)
    scan_floor=scores*4/SM
    sparse=max(scan_floor,ATT*N/SM)
    assert groups*128-scores==270336
    return dict(baseline_edges=b,visible_scores=scores,groups=groups,scheduled_grants=groups*128,
                scan_useful_ms=scan_floor/CLOCK,scan_padded_ms=groups*512/SM/CLOCK,
                ideal=result(PREP0+sparse,sparse,b),ideal_fixed_prep=result(prep+sparse,sparse,b),**layers)
print(json.dumps(dict(
    metadata=dict(clock=CLOCK,prep_stages=stages,ideal_prep_ms=PREP0/CLOCK,resource_prep_ms=PREP1/CLOCK,
                  measured_prep_proxy_ms=PREP/CLOCK,attention_cycles_per_query=ATT,
                  attention_ideal_ms=ATT*N/SM/CLOCK,map_tile_cycles=MAP,pass_cycles=PASS,
                  first_pass_premium_cycles=COLD,benchmarks=bench),
    results={h:run(h) for h in (128,256,512)}),indent=2))
