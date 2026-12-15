"""Bundle the D32 selector and FP context screen with the frozen C12 helpers."""
import argparse
import os
from pathlib import Path
import re
import shutil
import sys

HERE=Path(__file__).resolve().parent
if not (HERE/'screen.py').exists():
    sys.path.insert(0,str(HERE.parent/'digital'))
import screen
from screen import require,sha,save,read,PERIOD

CASES=[f'm{m}_{name}' for m in (1,2,4) for name in ('local','capture')]


def stage(results,out):
    screen.stage(results,out)
    for name in ('stage.py','reuse.tcl'):
        shutil.copyfile(HERE/name,out/name)
    shutil.copyfile(HERE/'reuse.sv',out/'design/reuse.sv')
    d32=out/'design/d32.sv'
    original=d32.read_text()
    prev='''  always_ff @(posedge clk) begin
    if (read_i) key_q <= key_i;
  end'''
    require(original.count(prev)==1,'Validate arithmetic key interface')
    d32.write_text(original.replace(prev,'  assign key_q = key_i;'))
    job=read(out/'job.json')
    job.update(schema='C12-D32-reuse-v1',modes=CASES,
               files={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*'))
                      if f.is_file() and f.name!='job.json'})
    save(out/'job.json',job)
    print('Updated for',CASES,sha(out/'job.json'))


def run_all():
    from flow import mapping,area_ledger,run
    from loads import build
    from technology import SLANG,YOSYS,STA,audit,same_technology
    import gzip
    job=read(Path('job.json'))
    require(job['modes']==CASES and job['period_ps']==PERIOD and
            all(sha(Path(f))==v for f,v in job['files'].items()),'Stage identity')
    reports=Path('reports')
    work=Path('work')
    reports.mkdir()
    work.mkdir()
    for name in ('job.json','reuse.tcl','stage.py'):
        shutil.copyfile(name,reports/name)
    tech=audit(reports,work)
    require(same_technology(tech,read(Path('reference.json'))),'Technology')
    result={}
    for mode,name in enumerate(CASES):
        out=reports/name
        out.mkdir()
        release=dict(top='reuse',parameters={'MODE':mode},sources=['d32.sv','reuse.sv'],
                     defines=['SYNTHESIS'],include_dirs=['.'],
                     git_sha='d204f07d7d0aede045bf13abbc8850b38e604d87',
                     scope='standalone experimental scorer components relative to parent',mode=mode)
        save(out/'release.json',release)
        # Flatten the four identical slices so that each cell is charged once
        # by the fanout tree accounting, which expects a single-use hierarchy.
        ys=out/'map.ys'
        recipe=mapping(release).replace('reports/',str(out)+'/')
        marker='hierarchy -check -top reuse\n'
        require(recipe.count(marker)==1,'C12 mapping')
        ys.write_text(recipe.replace(marker,marker+'flatten -noscopeinfo\nclean\n'))
        run([YOSYS,'-Q','-m',SLANG,'-s',ys],out/'map.log')
        net=work/'netlist.v'
        census=area_ledger(read(out/'area.json'),tech,'reuse')
        require(not any(n.startswith(('FAx','HAx')) for n in census['cell_counts']),'Arithmetic arcs')
        census.update(git_sha=release['git_sha'],netlist_sha256=sha(net))
        save(out/'logic.json',census)
        with gzip.open(out/'netlist.v.gz','wb') as f:
            f.write(net.read_bytes())
        net.unlink()
        trees=build(out,out/'local8',work,tech)
        require(sha(net)==trees['netlist_sha256'],'Buffer graph')
        script=out/'screen.tcl'
        script.write_text(Path('reuse.tcl').read_text().replace('@CQ@',str(job['query_cq_ps']))
                          .replace('@OUT@',str(out)).replace('@PERIOD@',str(PERIOD)))
        run([STA,'-no_init','-threads','1','-exit',script],out/'sta.log',dict(os.environ,TOP='reuse'))
        log=(out/'sta.log').read_text()
        require('REUSE_DONE' in log and 'Error' not in log and 'PORTS 512 108 64 129' in log,'STA ports')
        require(re.search(r'^core\s+3333\.00\s+0\.00\s+1666\.50\s*$',log,re.M),'Clock')
        require(not (out/'setup.rpt').read_text().strip(),'Unconstrained paths')
        slack={}
        for port in ('global','response','reg','partials','union','context'):
            for side in ('min','max'):
                key=f'{port}_{side}'
                text=(out/(key+'.rpt')).read_text()
                values=re.findall(r'^\s*([-\d.]+)\s+slack \((?:MET|VIOLATED)\)',text,re.M)
                require(values and (len(values)==1 or port=='global'),key)
                slack[key]=min(map(float,values))
        result[name]=dict(mode=mode,flops=census['flops'],raw_um2=census['area_um2'],
                          area_um2=trees['area_um2'],buffers=trees['buffers'],slack_ps=slack,
                          violations=(out/'electrical.rpt').read_text().count('VIOLATED'))
        save(reports/'results.json',result)
        print(name,result[name],flush=True)
        net.unlink()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    menu=cli.add_subparsers(dest='action',required=True)
    st=menu.add_parser('stage')
    st.add_argument('results',type=Path)
    st.add_argument('out',type=Path)
    menu.add_parser('run')
    args=cli.parse_args()
    if args.action=='stage':
        stage(args.results,args.out)
    else:
        run_all()
