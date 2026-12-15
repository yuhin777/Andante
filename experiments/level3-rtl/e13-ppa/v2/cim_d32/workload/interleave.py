"""Constructive, fault-free interleave schedules. This file changes no RTL."""
from collections import Counter
from functools import lru_cache
from corpus import order, require


@lru_cache(None)
def sweep(heads,m):
    # Keep an eight-edge distance from every odd MUL to its even FMA.
    slots=order(heads)
    return [slots[block*16+8*even+part*(8//m)+lane]
            for block in range(heads//8) for part in range(m)
            for even in (0,1) for lane in range(8//m)]


def check_schedule(heads,m):
    """Check all occupied ADD edges, producer visibility, rank order and tail.

    Times are issue edges. LANE, PAIR and TOTAL use the same shifted time
    origin (+28 edges relative to the even dot issue) and write at +8.
    A register can feed a dependent ADD on the following edge.
    """
    adds=set()
    latest={}
    ranks=[]
    def add(t,src,dst):
        require(t not in adds,'single-port ADD')
        adds.add(t)
        for address,key,step in src:
            p,k,h=latest[address]
            require(p+8<t and k==key and h==step,'visible ADD operands')
        if dst:
            address,key,step=dst
            latest[address]=(t,key,step)
    # Pair offsets from the first even slot of the last interleaved wave.
    # The four-key wave finishes lanes 0/1 early enough to use a prior gap.
    pair_time={1:(16,18),2:(8,16),4:(-8,12)}[m]
    cursor=0
    operations=[]
    for base in range(0,16,m):
        cursor+=4*m
        producer={}
        for row,h in sweep(heads,m):
            for k in range(m):
                key=base+k
                address=k,row,(h>>1)&3
                if h&1:
                    producer[key,row,h]=cursor
                else:
                    require(producer.pop((key,row,h+1))==cursor-8,'MUL to FMA')
                    deps=[(address,key,h-8)] if h>=8 else []
                    operations.append((cursor,deps,(address,key,h)))
                cursor+=1
        require(not producer,'unmatched MUL')
        last=cursor-8
        final=32 if m==2 and base+m<16 else 30-2*m
        for k in range(m):
            for row in range(2):
                i=2*k+row
                key=base+k
                for j,offset in enumerate(pair_time):
                    deps=[((k,row,l),key,heads-8+2*l) for l in (2*j,2*j+1)]
                    operations.append((last+offset+i,deps,((k,row,4+j),key,j)))
                deps=[((k,row,4+j),key,j) for j in (0,1)]
                t=last+final+i
                operations.append((t,deps,None))
                ranks.append((t+28+8,key,row))
    for t,deps,dst in sorted(operations,key=lambda op:op[0]):
        add(t,deps,dst)
    require(len(adds)==32*(heads//2+3),'ADD population')
    require(ranks==sorted(ranks) and [r[1:] for r in ranks]==
            [(k,r) for k in range(16) for r in range(2)],'ordered selector')
    require(cursor==16*(4+2*heads) and ranks[-1][0]==cursor+57,'tail')
    require(max(adds)+36==ranks[-1][0],'drain')
    # Check per-key projection. Reordering across independent keys preserves
    # each row's order of updates to each lane and the MUL/FMA pairing.
    for row in range(2):
        for lane in range(4):
            def heads_in(stream):
                return [h for r,h in stream if r==row and (h//2)%4==lane]
            require(heads_in(sweep(heads,m))==heads_in(order(heads)),'FP32 sequence')
    require(sorted(sweep(heads,m))==sorted(order(heads)),'slots')
    return dict(launch_to_release=cursor-1,launch_to_done=ranks[-1][0],
                per_group_adds=len(adds),pair_offsets=pair_time,
                total_offset=32 if m==2 else 30-2*m,last_total_offset=30-2*m)


def raw(x):
    return int.from_bytes(x[:64],'little')


LOW=int('1'*128,16)


def mixed(q,k,bounds,heads,m):
    # A value is a raw D128 vector, with one presence bit per nibble.
    def nz(x):
        return (x | x>>1 | x>>2)&LOW
    counts=Counter()
    for core in (0,1):
        qr=[raw(x) for x in q[128*core:128*core+128]]
        prev_k=prev_q=None
        @lru_cache(None)
        def query_sweep(l0,l1):
            words=[qr[64*r+h] for r,h in sweep(heads,m) if (l0,l1)[r]]
            return (words[0],words[-1],sum((x^y).bit_count() for x,y in zip(words,words[1:])))
        for base in range(0,len(k),m):
            limits=[min(m,max(0,b-base)) for b in bounds[2*core:2*core+2]]
            if not max(limits):
                continue
            keys=[raw(x) for x in k[base:base+m]]
            first,last,toggles=query_sweep(*map(bool,limits))
            counts['q_flips']+=toggles+(0 if prev_q is None else (prev_q^first).bit_count())
            prev_q=last
            # Every active head starts at key zero in this batch. Add one
            # wrap to key zero per head, replacing the last wrap by the
            # actual transition into the next batch at its first live head.
            if prev_k is not None:
                counts['k_flips']+=(prev_k^keys[0]).bit_count()
            for n in limits:
                if n:
                    enabled=0
                    for j in range(n):
                        enabled|=nz(keys[j])
                    counts['union_lane_senses']+=heads*enabled.bit_count()
                    counts['q_word_reads']+=heads*4
                    counts['tokens']+=heads*n
                    counts['k_flips']+=heads*sum((keys[j]^keys[(j+1)%n]).bit_count()
                                                  for j in range(n))
                    prev_k=keys[n-1]
            counts['k_flips']-=(prev_k^keys[0]).bit_count()
    return counts


def verify_mix(inputs,heads,m):
    # A direct walk catches row/key order and mask errors independently of
    # the weighted sums. Include empty rows and partial first/last batches.
    q,k,_=inputs[0]
    k=k[:16]
    for bounds in ((0,1,16,0),(1,15,2,3),(15,13,16,14),(0,0,0,0)):
        c=Counter()
        for core in (0,1):
            before=None
            for base in range(0,16,m):
                for row,h in sweep(heads,m):
                    r=2*core+row
                    union=0
                    for j in range(base,min(base+m,bounds[r])):
                        a,b=raw(q[64*r+h]),raw(k[j])
                        if before:
                            c['q_flips']+=(before[0]^a).bit_count()
                            c['k_flips']+=(before[1]^b).bit_count()
                        before=a,b
                        c['tokens']+=1
                        if j==base:
                            c['q_word_reads']+=4
                        union|=b
                    c['union_lane_senses']+=sum(bool(union>>(i*4)&7) for i in range(128))
        require(c==mixed(q,k,bounds,heads,m),'direct mixed-key reference')


def interleave(inputs,heads,stats):
    out={}
    for m in (1,2,4):
        verify_mix(inputs,heads,m)
        c=Counter()
        for q,k,bounds in inputs:
            c.update(mixed(q,k,bounds,heads,m))
        e=stats['events']
        require(c['tokens']==e['live'],'interleave tokens')
        if m==1:
            require(c['k_flips']==e['k_flips'] and c['q_flips']==e['q_flips'],'baseline toggles')
            require(c['union_lane_senses']==128*e['live']-e['lane_bypasses'],'baseline union')
            require(c['q_word_reads']==4*e['live'],'baseline Q')
        c['q_bit_pairs']=128*c['q_word_reads']
        c['union_bit_pairs']=4*c['union_lane_senses']
        c['extra_context_bits_per_core']=(m-1)*(544+256+128)
        out[m]=dict(**c,**check_schedule(heads,m))
    return out
