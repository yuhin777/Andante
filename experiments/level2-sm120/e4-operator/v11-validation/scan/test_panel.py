"""CPU-only structural checks for the frozen input generation."""
from collections import Counter
from design import CAPACITY, FAN, GROUP, MIB, panel


def signature(entry):
    spec, sources=entry
    return (spec["natural"], tuple((s["base_byte"],s["key_bytes"],s["start_cycles"],s["half_period"])
                                  for s in sources))


def previous():
    for keys in (524288,1048576):
        for period in (128,256,512,1024):
            for q in (0,1,2,3,5):
                lag=keys//8*period*q//4
                yield (0,tuple((0,keys*68,int(i>=42)*lag,period) for i in range(84)))


def run():
    data=list(panel("test"))
    signatures={signature(row) for row in data}
    assert len(signatures)==len(data)==132
    assert not signatures.intersection(previous())
    assert not signatures.intersection(signature(r) for r in panel("smoke"))
    counts=Counter(c["family"] for c,_ in data)
    assert counts["capacity"]==len(CAPACITY)*4
    assert {c["fan"] for c,_ in data if c["family"]=="fixed_physical"}==set(FAN)
    assert {c["fan"] for c,_ in data if c["family"]=="fixed_logical"}==set(FAN)
    for c,src in data:
        assert sum(s["key_bytes"] for s in src)==c["logical_bytes"]
        if c["target_mib"]:
            assert abs(c["key_bytes"]-c["target_mib"]*MIB)<=GROUP//2
        if c["family"]=="fixed_logical":
            assert c["logical_bytes"]==714*MIB
        if c["family"]=="capacity":
            assert c["readers"]==32 and c["requests"]==1 and c["half_period"]==512
        copies=Counter(s["base_byte"] for s in src if s["kind"]=="key")
        assert all(v==c["fan"] for v in copies.values())
        intervals=sorted(set((s["base_byte"],s["key_bytes"]) for s in src))
        assert all(b%4096==0 and n%GROUP==0 for b,n in intervals)
        assert all(b+n<=j for (b,n),(j,_) in zip(intervals,intervals[1:]))
        assert sum(n for _,n in intervals)==c["unique_bytes"]
    print("Disjoint panels, correct capacities, history alignment and sharing counts",dict(counts))


if __name__=="__main__":
    run()
