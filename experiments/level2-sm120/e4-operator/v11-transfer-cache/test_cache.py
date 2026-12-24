"""CPU-only checks. No GPU runtime, profiler or external package needed."""
import random


def follow(groups, shuffled):
    order=list(range(groups))
    if shuffled:
        tail=order[1:]
        random.Random(43).shuffle(tail)
        order[1:]=tail
    nxt={g:order[(i+1)%groups] for i,g in enumerate(order)}
    all_seen=set()
    for c in range(32):
        i=34*c
        seen=[]
        for _ in range(34*groups):
            seen.append(i)
            g,k=divmod(i,34)
            if k==33:
                i=34*(nxt[g//32]*32+g%32)
            else:
                i=34*g+{15:32,32:16,31:33}.get(k,k+1)
        expected=[(rank*32+c)*34+s for rank in order
                  for s in [*range(16),32,*range(16,32),33]]
        assert seen==expected and i==34*c
        all_seen.update(seen)
    assert len(all_seen)==groups*32*34


def sizes(cap):
    for scale in (32,48,56,60,63,64,65,68,72,80,96,128):
        groups=(cap*scale+64*32*1088//2)//(64*32*1088)
        assert abs(groups*32*1088-cap*scale/64)<=32*1088//2
        assert groups*32*34<=cap//32*3
        assert 2*groups*10240*40//32 < 2**32


if __name__=="__main__":
    for n in (1,2,3,13,79):
        follow(n,False)
        follow(n,True)
    for cap in (16,64,96,128,256):
        sizes(cap<<20)
    print("CPU ring and capacity checks passed")
