"""Bind the fused local cases to the exact m1 vectors and adverse inputs."""
import argparse
from pathlib import Path
import struct
import subprocess
from integrated import CASES,once
from stage import HERE,require,read,save,sha
from vectors import batch,record


def corner():
    # One key cancels within each D16, one has arbitrary signed zero
    # multipliers and the last two exercise extrema and every nibble pair.
    def pack(a):
        return (bytes(x+16*y for x,y in zip(a[::2],a[1::2]))+
                bytes([127])*4+struct.pack('<f',1))
    q=[pack([code]*128) for code in range(16)]*8
    k=[pack([7,15]*64),pack([0,8]*64),pack([7]*128),pack(list(range(16))*8)]
    edges,stats,dots,_=batch(q,k,(4,4),64,1,None)
    require(len(dots)==512 and stats['live']==512,'corner shape')
    require(any(y.get('active_o')==15 and y.get('partial_o')==0 for _,y in edges),'cancellation')
    require(any(y.get('active_o')==0 for _,y in edges),'zeros')
    for value in (2304,-2304):
        require(any(y.get('partial_o',0)&8191==value&8191 for _,y in edges),'D16 extrema')
    return record(dict(clear_i=1),{})+''.join(record(x,y) for x,y in edges)


def verify(prior,job,out):
    out.mkdir()
    files=read(job/'job.json')
    require(files['modes']==CASES and files['original']==sha(HERE/'reuse.sv') and
            files['fused']==sha(HERE.parent/'fused/fused.sv'),'source')
    for f,h in files['files'].items():
        require(sha(job/f)==h,'job '+f)
    old=prior/'test-a/m1/edges.hex'
    require(sha(old)==read(old.with_name('summary.json'))['vectors']==
            '2f3587ce57920f1bfc42cc6d585a798ea7a61506e7a1ddc74736fe08b3f33c54','base vectors')
    (out/'edges.hex').write_text(old.read_text()+corner())
    (out/'tb.sv').write_text(once((HERE/'tb.sv').read_text(),'local and capture','fused 26 and 27'))
    args=[str(job/'design/d32.sv'),str(job/'design/reuse.sv'),'tb.sv']
    for cmd in (['verilator','--lint-only','--timing','--top-module','tb',*args],
                ['iverilog','-g2012','-s','tb','-o','test.vvp',*args],['vvp','test.vvp']):
        with (out/(cmd[0]+'.log')).open('w') as log:
            subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    message=(out/'vvp.log').read_text()
    require('PASS fused 26 and 27 m=1 clocks=2479' in message,'joint test')
    (out/'test.vvp').unlink()
    save(out/'summary.json',dict(modes=CASES,job=sha(job/'job.json'),prior=sha(old),
                                  bench=sha(out/'tb.sv'),vectors=sha(out/'edges.hex')))
    print(message)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('prior','job','out'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    verify(args.prior,args.job.resolve(),args.out)
