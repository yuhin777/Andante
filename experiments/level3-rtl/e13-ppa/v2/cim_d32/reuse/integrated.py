"""Reuse the original 586-edge scorer control with fused three-way D32 cuts."""
import argparse
from pathlib import Path
import stage
from stage import HERE,read,save,sha,require

CASES=['m1_quad','m1_direct']


def once(text,a,b):
    require(text.count(a)==1,'source shape '+a)
    return text.replace(a,b)


def prepare(e13,out):
    stage.stage(e13,out)
    # Preserve the sealed original runner and all of its mapping settings.
    runner=out/'stage.py'
    old=runner.read_text()
    line=next(l for l in old.splitlines() if l.startswith('CASES='))
    runner.write_text(once(old,line,'CASES='+repr(CASES)))
    source=HERE.parent/'fused/fused.sv'
    datapath=once(source.read_text(),'clk, read_i, load_key_i,','clk, read_i,')
    datapath=once(datapath,'''  always_ff @(posedge clk) begin
    if (load_key_i) parent_q <= key_i;
  end''','  assign parent_q = key_i;')
    top=once((HERE/'reuse.sv').read_text(),'M = 1 << (MODE/2)','M = 1')
    top=once(top,'CAPTURE = MODE[0]',"CAPTURE = 1'b0")
    top=once(top,'d32 #(.MODE(6))','d32 #(.MODE(26+MODE))')
    top=once(top,top[:top.index('module reuse')],'''// Single local K bank, MODE 0 = fused 26 and MODE 1 = fused 27.
// The mask and hold interface is identical to the m1_local comparator.
''')
    (out/'design/d32.sv').write_text(datapath)
    (out/'design/reuse.sv').write_text(top)
    job=read(out/'job.json')
    job.update(schema='C12-D32-joint-v1',modes=CASES,fused=sha(source),original=sha(HERE/'reuse.sv'),
               files={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*'))
                      if f.is_file() and f.name!='job.json'})
    save(out/'job.json',job)
    print('Joint local single-key comparison',CASES,sha(out/'job.json'))


def power(e13,job,out):
    import gates
    require(read(job/'job.json')['modes']==CASES,'joint functions')
    # The original first two indices both use m=1, by construction.
    gates.CASES=CASES
    gates.stage(e13,job,out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    menu=p.add_subparsers(dest='step',required=True)
    for name,keys in (('stage',('e13','out')),('power',('e13','job','out'))):
        q=menu.add_parser(name)
        for key in keys:
            q.add_argument(key,type=Path)
    args=p.parse_args()
    if args.step=='stage':
        prepare(args.e13,args.out)
    else:
        power(args.e13,args.job,args.out)
