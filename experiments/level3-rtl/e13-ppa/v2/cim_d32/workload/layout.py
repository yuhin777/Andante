"""Check group eligibility using independent transposed sets of active keys."""
from collections import Counter
from corpus import require, order


def planes(keys):
    live = [bytearray(len(keys)//8) for _ in range(128)]
    for i,k in enumerate(keys):
        for d in range(128):
            if k[d//2] >> (4*(d&1)) & 7:
                live[d][i//8] |= 1 << (i&7)
    return [int.from_bytes(bits,'little') for bits in live]


def group_counts(q,keys,bounds,heads):
    # Aggregate over all keys and queries without iterating issued tokens.
    # A bit represents one physical key. Q-only zeros count all its live keys.
    pk = planes(keys)
    qmask = []
    for r in range(4):
        for h in range(heads):
            raw = q[64*r+h]
            qmask.append([bool(raw[d//2] >> (4*(d&1)) & 7) for d in range(128)])
    count = {}
    for width in (1,2,4,8,16,32):
        for layout in ('contiguous','striped'):
            g = Counter()
            for s in range(4):
                cols = list(range(32*s,32*s+32))
                for i in range(32//width):
                    lane = (cols[i*width:(i+1)*width] if layout=='contiguous'
                            else cols[i::32//width])
                    require(len(lane)==width,'stripe extent')
                    km = 0
                    for d in lane:
                        km |= pk[d]
                    for r,n in enumerate(bounds):
                        valid = (1 << n)-1
                        g['all_k_zero'] += heads * (valid & ~km).bit_count()
                        g['groups'] += heads*n
                        for mask in qmask[r*heads:(r+1)*heads]:
                            p = 0
                            any_q = False
                            for d in lane:
                                if mask[d]:
                                    p |= pk[d]
                                    any_q = True
                            g['all_product_zero'] += (valid & ~p).bit_count()
                            if not any_q:
                                g['all_q_zero'] += n
            count[layout,width] = g
    return count


def addresses(bounds,heads):
    # Each row-mask run is constant over a range of keys. Compute exact
    # edge totals by replaying one sweep and its inter-key wrap.
    result = Counter()
    for c in (0,1):
        a,b = bounds[2*c:2*c+2]
        prev = None
        points = sorted({0,a,b})
        for start,stop in zip(points,points[1:]):
            repeats=stop-start
            sweep=[]
            for slot,(r,h) in enumerate(order(heads)):
                if start < (a,b)[r]:
                    sweep.append((64*r+h,slot,slot^(slot>>1)))
            def count(x,y,n):
                if not x:
                    return
                for key,a,b in zip(('physical','slot','gray_slot'),x,y):
                    result[key] += n*(a^b).bit_count()
                result['pairs'] += n
            count(prev,sweep[0],1)
            for x,y in zip(sweep,sweep[1:]):
                count(x,y,repeats)
            count(sweep[-1],sweep[0],repeats-1)
            prev=sweep[-1]
    return result


def layouts(inputs,heads,stats):
    groups = {x:{} for x in ('contiguous','striped')}
    addr=Counter()
    for q,k,bounds in inputs:
        addr.update(addresses(bounds,heads))
        for (org,width),g in group_counts(q,k,bounds,heads).items():
            groups[org].setdefault(width,Counter()).update(g)
    require(groups['contiguous']==stats['groups'],'transposed gate check')
    e=stats['events']
    require(addr['pairs']==e['live']-4 and addr['physical']==e['addr_flips']==
            addr['slot']==e['paired_addr_flips'],'independent address check')
    stats['striped']=groups['striped']
    stats['address']=addr
