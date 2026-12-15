"""Reconcile delayed and settled driver activity before independent STA pricing."""
from collections import Counter,defaultdict,deque
from pathlib import Path
import gzip
import json
import os
import re
import sys
import tarfile

from prepare import counts,saif
from run import MODES,MODELS,SHAPES,sha
from settle import N,PERIOD


def load(f):
    return json.loads(f.read_bytes())


def bundle(run):
    returns=run.with_suffix(".reports")
    job=load(returns/"run.json")
    assert job["state"]=="succeeded"
    assert job["environment"]["image_id"]=="sha256:e4e71714221bbabba09242c03d3c093af07f6231d4a76de17ecc6408061c6802"
    m=load(returns/"artifact-manifest.json")
    assert m["status"]=="verified"
    assert all(sha(returns/"artifacts"/k)==v["sha256"] for k,v in m["files"].items())
    folder=returns/"artifacts/reports"
    lock=load(run/"lock.json")
    assert load(folder/"lock.json")==lock
    assert all(sha(run/k)==v for k,v in lock.items())
    log=(returns/"logs/stdout.log").read_text()
    expected={f"{m}_{w}_{s}" for m in MODES for w in SHAPES for s in MODELS}
    digests=dict(re.findall(r"^(\w+) ([a-f0-9]{64})$",log,re.M))
    assert set(digests)==expected
    with tarfile.open(folder/"activity.tar") as archive:
        assert len(archive.getmembers())==len(expected)
        from hashlib import sha256
        for label in sorted(expected):
            data=gzip.decompress(archive.extractfile(label+".csv.gz").read())
            assert sha256(data).hexdigest()==digests[label]
            yield label,data.decode()


def levels(placed,mode):
    # Follow the Q cone, incrementing depth at each DFF. K and command-only
    # nodes never reached from response_i retain the "other" owner.
    rows=gzip.decompress((placed/(mode+".graph.gz")).read_bytes()).decode().splitlines()
    n,nf=map(int,rows[0].split())
    assert n==len(rows)-2
    adj=defaultdict(set)
    q=[]
    names=[]
    for i,line in enumerate(rows[2:]):
        f=line.split()
        names.append(f[0])
        if i<258:
            if f[0].startswith("response_i"):
                q.append(i)
            continue
        if i<258+nf:
            adj[int(f[1])].add((i,1))
        else:
            size=int(f[1])
            for j in range(size):
                adj[int(f[3+j*(3+2**size)])].add((i,0))
    assert len(q)==128
    queue=deque((i,0) for i in q)
    seen={}
    while queue:
        i,d=queue.popleft()
        if i in seen:
            assert seen[i]==d
            continue
        seen[i]=d
        for j,inc in adj[i]:
            queue.append((j,d+inc))
    assert max(seen.values())==3
    return {k:("d"+str(seen[i]) if i in seen else "other") for i,k in enumerate(names)}


def audit(lines,base,owner):
    observed={}
    stats=defaultdict(Counter)
    max_time=0
    peak=0
    for line in lines.splitlines():
        fields=line.split()
        pin=fields[0]
        stable,ones,total,duration,filtered,last,*bins=map(int,fields[1:])
        assert (ones*PERIOD,stable)==base[pin],pin
        assert total==stable+2*sum(bins)
        assert 0<=duration<=N*PERIOD*100
        if "/" not in pin or pin.endswith("/QN"):
            assert total==stable
        assert pin not in observed
        observed[pin]=(round(duration/100),total)
        max_time=max(last,max_time)
        peak=max(peak,total)
        st=dict(stable=stable,tc=total,rejected=filtered,drivers=1,
                with_pulses=int(total>stable),pulses=sum(bins))
        st.update(zip(("lt10","lt20","lt40","lt80","ge80"),bins))
        stats[owner[pin]].update(st)
        stats["total"].update(st)
    assert set(observed)==set(base)==set(owner)
    assert max_time<PERIOD*100
    return observed,dict(owner=dict(stats),latest_ps=max_time/100,
                         max_tc_per_clock=peak/N)


def main(root,job):
    base={}
    owner={}
    results={}
    for mode in MODES:
        owner[mode]=levels(root/"placed",mode)
        for shape in SHAPES:
            key=mode+"_"+shape
            base[key]=counts(root/"placed"/(key+".saif"))
    for label,lines in bundle(root/job):
        key,shape,model=label.rsplit("_",2)
        case=key+"_"+shape
        delayed,metrics=audit(lines,base[case],owner[key])
        (root/model).mkdir(exist_ok=True)
        out=root/model/(case+".saif")
        out.write_text(saif(delayed))
        assert counts(out)==delayed
        results[label]=dict(metrics,saif=sha(out))
    print(json.dumps(results,indent=2,sort_keys=True))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
