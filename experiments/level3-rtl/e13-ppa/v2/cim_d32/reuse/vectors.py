"""Two-row scorer edge traces for context and held-response verification."""
from collections import Counter
import ctypes
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'workload'))
from corpus import Evidence, PROFILES, csa, dots, restore_dots, vector, digest, require
from interleave import raw, sweep, check_schedule

IN=dict(clear_i=1,load_i=1,leg_i=2,slot_i=2,payload_i=256,scale_i=32,
        issue_i=1,prefix_i=4,response_i=512,add_slot_i=2,lane_i=2,op_i=2,
        row_i=1,first_i=1,madd_i=32,wb_i=1,wb_row_i=1,wb_slot_i=2,
        destination_i=3,result_i=32)
OUT=dict(read_o=1,enable_o=128,kscale_o=32,partial_o=104,active_o=4,
         valid_o=1,lhs_o=32,rhs_o=32)
fma=ctypes.CDLL(None).fmaf
fma.argtypes=[ctypes.c_float]*3
fma.restype=ctypes.c_float
asfloat=lambda x:struct.unpack('<f',struct.pack('<I',x))[0]
bits=lambda f:struct.unpack('<I',struct.pack('<f',f))[0]
fp=lambda x:ctypes.c_float(x).value


def aligned(x,p):
    return (1 if x>=0 else -1)*(abs(x)<<(p+512) >>512)


def k64(sums,active,exp,base,c):
    field=(c>>23)&255
    require(field!=255,'nonfinite C')
    ce=max(1,field)-127
    e=max([ce]+[exp[s] for s in (base,base+1) if active>>s&1])
    cm=((field!=0)<<23)|(c&0x7fffff)
    total=aligned(-cm if c>>31 else cm,12+ce-e)
    for i in range(2*base,2*base+4):
        total+=aligned(sums[i],33+exp[i//2]-e)
    if not total:
        return 0
    sign=(total<0)<<31
    top=abs(total).bit_length()-1
    power=top+e-35
    require(power<=127,'nonfinite dot')
    mant=aligned(abs(total),23-top-max(0,-126-power))
    return sign|(max(0,power+127)<<23)|(mant&0x7fffff)


def arithmetic(q,k):
    terms=[a*b for a,b in zip(vector(q[:64]),vector(k[:64]))]
    sums=[sum(terms[i:i+16]) for i in range(0,128,16)]
    active=sum(int(any(terms[32*s:32*s+32]))<<s for s in range(4))
    exp=[q[s+64]+k[s+64]-254 for s in range(4)]
    require(255 not in q[64:68]+k[64:68],'live scale')
    lo=k64(sums,active,exp,0,0)
    hi=k64(sums,active,exp,2,lo)
    return sum((x&8191)<<(13*i) for i,x in enumerate(sums)),active,lo,hi


def encode(record,widths):
    value=0
    for key,w in widths.items():
        v=record.get(key,0)
        require(0<=v<1<<w,key)
        value=(value<<w)|v
    return value


def batch(q,k,limits,h,m,full):
    # Cycles are pre-edge snapshots. The synchronous memory driven on t
    # presents its response at t+1. D32 output is visible before edge t+4.
    n=len(k)
    require(n==4 and h in (32,64) and m in (1,2,4),'batch shape')
    sc=check_schedule(h,m)
    end=n*(4+2*h)+58
    edges=[{} for _ in range(end)]
    expected=[dict(valid_o=0,read_o=0,enable_o=0) for _ in range(end)]
    counts=Counter()
    rank=[]
    dots_seen={}
    values={}
    events=[]
    t=0
    for base in range(0,n,m):
        masks=[sum(int(any((raw(k[i])>>(4*j))&7 for i in range(base,min(base+m,lim))))<<j
                   for j in range(128)) for lim in limits]
        for j in range(m):
            key=k[base+j]
            for leg in range(3):
                stage=edges[t+leg+1]
                stage.update(load_i=1,slot_i=j,leg_i=leg)
                if leg==2:
                    stage['scale_i']=int.from_bytes(key[64:68],'little')
                else:
                    stage['payload_i']=int.from_bytes(key[leg*32:leg*32+32],'little')
            t+=4
        for row,head in sweep(h,m):
            a=q[row*64+head]
            for j in range(m):
                index=base+j
                b=k[index]
                active=min(m,max(0,limits[row]-base))
                edges[t].update(slot_i=j,issue_i=1,prefix_i=(1<<active)-1)
                if j<active:
                    if j==0:
                        mask=masks[row]
                        expected[t].update(read_o=1,enable_o=mask)
                        edges[t+1]['sample']=(raw(a),sum(((mask>>i)&1)*15<<(4*i) for i in range(128)))
                        counts['read']+=1
                        counts['lanes']+=mask.bit_count()
                    partial,flag,lo,hi=arithmetic(a,b)
                    dots_seen[index,row,head]=lo,hi
                    expected[t+4].update(valid_o=1,active_o=flag,partial_o=partial)
                    expected[t+1].update(kscale_o=int.from_bytes(b[64:68],'little'))
                    relu=0. if hi>>31 else asfloat(hi)
                    weight,=struct.unpack('<f',a[68:])
                    if head&1:
                        r=fp(relu*weight)
                        values[index,row,head]=t,r
                    else:
                        u,odd=values.pop((index,row,head+1))
                        require(t-u==8,'odd MUL to even FMA')
                        r=fma(relu,weight,odd)
                        events.append((t+28,index,row,0,(head//2)&3,head<8,r))
                    edges[t+28]['madd_i']=bits(r)
                    counts['live']+=1
                else:
                    counts['masked']+=1
                t+=1
        last=t-8+28
        final=sc['last_total_offset' if base+m==n else 'total_offset']
        for j in range(m):
            for row in range(2):
                if base+j<limits[row]:
                    for op,offset in enumerate((*sc['pair_offsets'],final),1):
                        events.append((last+offset+2*j+row,base+j,row,op,0,False,0.))
    require(t==end-58 and not values,'issue coverage')
    regs={}
    occupied=set()
    for t,index,row,op,lane,first,term in sorted(events):
        require(t not in occupied,'single ADD port')
        occupied.add(t)
        slot=index%m
        def read(d):
            cycle,owner,x=regs[slot,row,d]
            require(owner==index and cycle<t,'visible FP state')
            return x
        if op:
            lhs,rhs=read(2*op-2),read(2*op-1)
            dest=3+op
        else:
            lhs,rhs=(0. if first else read(lane)),term
            dest=lane
        edges[t].update(add_slot_i=slot,lane_i=lane,op_i=op,row_i=row,first_i=int(first))
        expected[t].update(lhs_o=bits(lhs),rhs_o=bits(rhs))
        res=fp(lhs+rhs)
        edges[t+8]['result_i']=bits(res)
        if op==3:
            rawscore=bits(res)
            rank.append((index,row,~rawscore&0xffffffff if res<0 else rawscore|0x80000000))
        else:
            regs[slot,row,dest]=t+8,index,res
            edges[t+8].update(wb_i=1,wb_slot_i=slot,wb_row_i=row,destination_i=dest)
        counts['adds']+=1
    require(rank==sorted(rank) and len(rank)==sum(limits),'rank order')
    require(counts['live']==sum(limits)*h and counts['adds']==sum(limits)*(h//2+3),'population')
    if full:
        require([v for _,_,v in rank]==list(full),'retained ranks')
    # Hold unmodified data ports when no new producer is modeled, including
    # selected raw Q nibbles for which the new K union is exactly zero.
    held=dict(payload_i=0,scale_i=0,response_i=0,madd_i=0,result_i=0)
    rows=[]
    previous=None
    for x,y in zip(edges,expected):
        if 'sample' in x:
            data,mask=x.pop('sample')
            held['response_i']=(held['response_i']&~mask)|(data&mask)
        held.update({key:x[key] for key in held if key in x})
        x.update(held)
        if previous is not None:
            counts['response_flips']+=(previous^held['response_i']).bit_count()
        previous=held['response_i']
        rows.append((x,y))
    return rows,counts,dots_seen,rank


def traces(e13):
    root=e13.parent.parent/'e12-kernel-performance/results'
    proof=json.loads((e13/'20261215-v2-cim-d32/workload/inputs.json').read_text())
    for name in PROFILES:
        ev=Evidence(root,name)
        image=restore_dots(ev) if name=='dots3' else None
        case=[csa(j,ev.keys) if image is None else dots(image,j,ev.keys) for j in (0,1)]
        packed=b''.join(struct.pack('<4I',*limits)+b''.join(q+k) for q,k,limits in case)
        require(digest(packed)==proof[name]['packed_sha256'],'input identity')
        ranks=[ev.raw('ranks'+str(i)+'.bin') for i in range(2)]
        streams=[]
        for j,(q,k,limits) in enumerate(case):
            for c in (0,1):
                base=4*j*sum(case[0][2][c*2:c*2+2])
                streams.append((q[c*128:c*128+128],k[:4],(4,4),64,struct.unpack_from('<8I',ranks[c],base)))
        yield name,streams


def record(x,y):
    mask={k:(1<<OUT[k])-1 for k in y}
    return f'{encode(x,IN):x} {encode(y,OUT):x} {encode(mask,OUT):x}\n'
