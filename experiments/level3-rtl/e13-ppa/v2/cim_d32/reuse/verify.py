"""Reconstruct, check, lint and run the isolated context RTL on local CPU."""
import argparse
from pathlib import Path
import shutil
import subprocess
from stage import HERE,require,sha,save,read
from vectors import batch,traces,record


def verify(e13,job,out):
    out.mkdir()
    reference={}
    files=read(job/'job.json')['files']
    for f in ('reuse.sv','d32.sv','production.svh'):
        require(sha(job/'design'/f)==files['design/'+f],f)
    require(sha(job/'design/reuse.sv')==sha(HERE/'reuse.sv'),'local RTL')
    case_inputs=dict(traces(e13))
    for m in (1,2,4):
        d=out/f'm{m}'
        d.mkdir()
        vectors=d/'edges.hex'
        summary={}
        with vectors.open('w') as f:
            for name,stream in case_inputs.items():
                # One retained full fragment of each shape and a separate
                # H32 projection with unequal live prefixes and empty tail.
                for h,idx,limits in ((64,0,(4,4)),(32,3,(1,3))):
                    q,k,_,_,oracle=stream[idx]
                    key=name+str(h)
                    rows,stats,dots,ranks=batch(q,k,limits,h,m,oracle if h==64 else None)
                    if m==1:
                        reference[key]=dots,ranks
                    require(reference[key]==(dots,ranks),'arithmetic equivalence')
                    summary[key]=stats
                    f.write(record(dict(clear_i=1),{}))
                    f.writelines(record(x,y) for x,y in rows)
                    # An active abort discards three inflight owners. No
                    # release or write is consumed while the scorer is reset.
                    f.write(record(dict(clear_i=1),{}))
                    f.writelines(record(x,y) for x,y in rows[:4*m+3])
                    f.write(record(dict(clear_i=1),{}))
                    f.writelines(record({},dict(valid_o=0,read_o=0,enable_o=0)) for _ in range(5))
        args=[str(job/'design/d32.sv'),str(job/'design/reuse.sv'),str(HERE/'tb.sv')]
        for cmd in (['verilator','--lint-only','--timing','--top-module','tb',f'-GBASE={2*(m.bit_length()-1)}',
                     '-I'+str(job/'design'),*args],
                    ['iverilog','-g2012','-s','tb',f'-Ptb.BASE={2*(m.bit_length()-1)}',
                     '-I'+str(job/'design'),'-o','test.vvp',*args],
                    ['vvp','test.vvp']):
            with (d/(cmd[0]+'.log')).open('w') as log:
                subprocess.run(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
        require('PASS' in (d/'vvp.log').read_text(),'simulation')
        (d/'test.vvp').unlink()
        save(d/'summary.json',dict(job=sha(job/'job.json'),vectors=sha(vectors),counts=summary))
        print((d/'vvp.log').read_text(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ('e13','job','out'):
        parser.add_argument(a,type=Path)
    opt=parser.parse_args()
    verify(opt.e13.resolve(),opt.job.resolve(),opt.out.resolve())
