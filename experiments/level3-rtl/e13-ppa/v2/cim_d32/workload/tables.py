"""Aggregate raw sign-and-code counts and check the scope of transitions."""
import csv
import gzip
from collections import Counter
from corpus import HALF,require


def rows(path):
    with path.open() as stream:
        for item in csv.DictReader(stream):
            yield {k:int(v) if k not in ('scope','event') else v for k,v in item.items()}


def tables(directory):
    stats = Counter()
    for line in rows(directory/'events.csv'):
        stats[line['event']] += line['count']
    live = stats['live']
    n = 32*live
    pairs = Counter()
    for item in rows(directory/'pairs.csv'):
        s,a,b = item['slice'],item['q'],item['k']
        require((item['q_half'],item['k_half'])==(HALF[a],HALF[b]),'half code')
        pairs[s,a,b] = item['count']
    by_k = Counter()
    for s in range(4):
        require(sum(pairs[s,a,b] for a in range(16) for b in range(16))==n,'slice lanes')
        for a in range(16):
            for b in range(16):
                m=pairs[s,a,b]
                by_k['q_zero']+=m*int(not a&7)
                by_k['k_zero']+=m*int(not b&7)
                by_k['product_zero']+=m*int(not a&7 or not b&7)
                by_k['q_negzero']+=m*int(a==8)
                by_k['k_negzero']+=m*int(b==8)
    require(stats['lane_bypasses']==by_k['k_zero'],'gated lanes')
    require(stats['negative_zero']==by_k['k_negzero'],'negative zero')
    with (directory/'magnitudes.csv').open('w') as f:
        print('slice,operand,code,half,count,sign_one,other_zero,product_nonzero',file=f)
        for s in range(4):
            for name in ('q','k'):
                for m in range(8):
                    count=negative=zero=0
                    for u in (m,m|8):
                        for v in range(16):
                            t=pairs[s,u,v] if name=='q' else pairs[s,v,u]
                            count+=t
                            if u&8: negative+=t
                            if not v&7: zero+=t
                    print(s,name,m,HALF[m],count,negative,zero,count-zero if m else 0,sep=',',file=f)
    # A descriptor starts each retained lane's history once, after loading
    # a fresh query. The next edge may be separated by masks or key setup.
    expected={'within':live-stats['keys_live'],'next':stats['keys_live']-stats['first']}
    counts, flips = Counter(), Counter()
    for t in rows(directory/'transitions.csv'):
        s,scope,m=t['slice'],t['scope'],t['count']
        a,b=t['prev_q'],t['prev_k']
        x,y=t['q'],t['k']
        require(scope in expected and (scope!='within' or b==y),'key continuity')
        counts[s,scope]+=m
        flips['q_flips']+=m*(a^x).bit_count()
        flips['k_flips']+=m*(b^y).bit_count()
        flips['term_flips']+=m*(((HALF[a]*HALF[b])^(HALF[x]*HALF[y]))&511).bit_count()
    for s in range(4):
        for name,delta in expected.items():
            require(counts[s,name]==32*delta,'transition population')
    require(all(stats[k]==v for k,v in flips.items()),'word transitions')
    path=directory/'transitions.csv'
    with gzip.GzipFile(str(path)+'.gz','wb',compresslevel=6,mtime=0) as f:
        f.write(path.read_bytes())
    groups = {1<<x:Counter() for x in range(6)}
    for line in rows(directory/'groups.csv'):
        groups[line['width']].update({k:v for k,v in line.items() if k not in ('slice','width')})
    for width,g in groups.items():
        require(g['groups']==128*live//width,'gating denominator')
        for key in ('q','k','product'):
            if width==1:
                require(g['all_'+key+'_zero']==by_k[key+'_zero'],'gate population')
            if width>1:
                field='all_'+key+'_zero'
                require(g[field]*2<=groups[width//2][field],'nonmonotone grouping')
    return dict(events=dict(stats),zero_counts=dict(by_k),groups=groups)
