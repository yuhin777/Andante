"""Offline functional test against a frozen slice, workload tokens and an integer oracle."""
import argparse
from pathlib import Path
import random
import shutil
import subprocess

from screen import HERE, RTL, extract, require, sha, save


def oracle(q,k):
    # Decode E2M1 to signed integer half-units, including both signed zeros.
    table = (0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12)
    terms = [table[(q>>(4*i))&15]*table[(k>>(4*i))&15] for i in range(32)]
    return int(any(terms)),sum(terms[:16])&8191,sum(terms[16:])&8191


def vectors(tokens,out):
    rng = random.Random(4345)
    words = []
    for line in tokens.read_text().splitlines():
        q,k,qs,ks,live,active,lo,hi = [int(x,16) for x in line.split()]
        require(0<=q<2**128 and 0<=k<2**128 and 0<=qs<256 and 0<=ks<256 and
                live in (0,1) and (not live or oracle(q,k)==(active,lo,hi)), "Workload mismatch")
        words.append((q,k,qs,ks,live))
    records = len(words)
    require(records and any(not x[4] for x in words),"Need live and masked inputs")
    for i in range(256):
        q,k = int(f'{i>>4:x}'*32,16),int(f'{i&15:x}'*32,16)
        words.append((q,k,i,255-i,1))
    for q,k in (("f7","77"),("77","7f"),("80","ff"),("ff","ff"),("ff","77")):
        for qs,ks in ((0,0),(254,254),(255,0),(255,255),(0,255)):
            words.append((int(q*16,16),int(k*16,16),qs,ks,1))
    for _ in range(2048):
        words.append((rng.getrandbits(128),rng.getrandbits(128),rng.randrange(256),
                      rng.randrange(256),rng.randrange(8)!=0))
    live = faults = 0
    with (out/"vectors.hex").open("w") as f:
        def edge(*v):
            print(*(f'{int(x):x}' for x in v),file=f)
        for j in range(0,len(words),128):
            chunk = words[j:j+128]
            for i,(q,*_) in enumerate(chunk):
                edge(1,0,i,q,0,255,255,0,0,0)
            for i,(q,k,qs,ks,rd) in enumerate(chunk):
                act,lo,hi = oracle(q,k)
                fault = rd and 255 in (qs,ks)
                live += rd
                faults += fault
                edge(0,rd,i,0,k,qs,ks,(act<<26)|(hi<<13)|lo,(qs+ks-254)&1023,fault)
        for _ in range(4):
            edge(0,0,0,0,0,255,255,0,0,0)
    return dict(tokens=records,token_digest=sha(tokens),total=len(words),accepted=live,scale_faults=faults,
                vector_digest=sha(out/"vectors.hex"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkout','tokens','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir()
    extract(args.checkout/RTL,out)
    for src in ['tb.sv','d32.sv']:
        shutil.copyfile(HERE/src,out/src)
    report = vectors(args.tokens,out)
    rtl = ['d32.sv','reference.sv','tb.sv']
    commands = [['verilator','--lint-only','--timing','--top-module','tb',*rtl],
                ['iverilog','-g2012','-s','tb','-o','test.vvp',*rtl],
                ['vvp','test.vvp']]
    for cmd in commands:
        with (out/(cmd[0]+'.log')).open('w') as log:
            subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    report['rtl'] = {f:sha(out/f) for f in [*rtl,'production.svh']}
    report['commands'] = commands
    report['result'] = (out/'vvp.log').read_text().splitlines()[0]
    require('PASS 9 modes' in report['result'],'No completion marker')
    save(out/'verification.json',report)
    print(report['result'])


if __name__ == '__main__':
    main()
