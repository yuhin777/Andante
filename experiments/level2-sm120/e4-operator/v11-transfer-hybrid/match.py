"""Pair the existing strong-window identities to their exact native sparse inputs."""
import csv
from pathlib import Path
import sys
import json
from stage import stage

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'v11-transfer'))
import pack
import design


def prepare(archive,targets,out):
    with targets.open() as f:
        selected=[r for r in csv.DictReader(f) if int(r['target'])]
    design.check({r['case'] for r in selected}=={'kimi_50','kimi_90','mistral_50','mistral_90'}
                 and len(selected)==4,'strong trace windows')
    def rows(sms):
        for r in selected:
            name,n,o=r['profile'],int(r['length']),int(r['offset'])
            design.CASES=((name,n),)
            for row in design.rows(sms):
                row.update(key=f'{o}/{n}/{name}',case=row['case'].replace('-200000-',f'-{o}-'),offset=o)
                yield row
    pack.rows=rows
    pack.pack(archive,out)
    (out/'windows.json').write_text(json.dumps(selected,indent=2))


def adapt(source,model,pressure,out):
    stage(source,model,pressure,out)
    (out/'windows.json').write_bytes((source/'windows.json').read_bytes())
    (out/'matched.md').write_bytes((here/'matched.md').read_bytes())
    path=out/'hybrid.py'
    code=path.read_text()
    for x,y in [
            ('for idx,(profile,length) in enumerate(CASES):',
             "for idx,r0 in enumerate(json.loads(Path('windows.json').read_text())):\n"
             "    profile,length,offset,label=r0['profile'],int(r0['length']),int(r0['offset']),r0['case']"),
            ("key=f'200000/{length}/{profile}'","key=f'{offset}/{length}/{profile}'"),
            ('fixture(torch,profile,length,200000,','fixture(torch,profile,length,offset,'),
            ("ident=root/(profile+'.json')","ident=root/(label+'.json')"),
            ("case=f'{profile}-{ni}'","case=f'{label}-{ni}'"),
            ("scan='hybrid'","scan='matched'")]:
        design.check(code.count(x)==1,x)
        code=code.replace(x,y)
    path.write_text(code)


if __name__=='__main__':
    {'prepare':prepare,'stage':adapt}[sys.argv[1]](*(Path(p) for p in sys.argv[2:]))
