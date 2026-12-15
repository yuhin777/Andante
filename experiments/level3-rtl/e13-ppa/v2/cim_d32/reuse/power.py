"""Reconstruct settled-state SAIF from the staged count pairs or build locally."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import zlib

HERE=Path(__file__).resolve().parent
PERIOD=3333
CYCLES=586*4
PATTERN=r'^  (\w+_ASAP7_75t_R) (\w+) \(\n(.*?)\n  \);'


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')


def cells(text):
    for cell,inst,body in re.findall(PATTERN,text,re.M|re.S):
        ports=dict(re.findall(r'\.(\w+)\(([^)]+)\)',body))
        pin='QN' if 'QN' in ports else 'Y'
        net=ports.pop(pin)
        yield cell,inst,pin,net,ports


def saif(net,pi,counts):
    n=CYCLES
    lines=['(SAIFILE','(SAIFVERSION "2.0")','(DIRECTION "backward")','(DESIGN )',
           '(DIVIDER /)','(TIMESCALE 1 ps)',f'(DURATION {n*PERIOD})','(INSTANCE dut','(NET']
    sub=[]
    names=list(pi)+[inst+'/'+pin for _,inst,pin,_,_ in cells(net)]
    require(len(counts)==len(names),'SAIF dimension')
    for name,(ones,flips) in zip(names,counts):
        require(0<=ones<=n and 0<=flips<=n-4,'SAIF counts')
        val=f'(T0 {(n-ones)*PERIOD})(T1 {ones*PERIOD})(TX 0)(TC {flips})(IG 0)'
        if '/' in name:
            inst,p=name.split('/')
            sub.append(f'(INSTANCE {inst} (NET ({p} {val})))')
        else:
            lines.append(f'({name} {val})')
    return '\n'.join(lines+[')']+sub+['))',''])


def compact(hist):
    return zlib.compress(b''.join(struct.pack('<HH',*item) for item in hist),9)


def unpack(path):
    return list(struct.iter_unpack('<HH',zlib.decompress(path.read_bytes())))


def run():
    from technology import audit,same_technology,STA
    lock=read(Path('lock.json'))
    require(all(digest(Path(name))==h for name,h in lock.items()),'Power bundle changed')
    out,work=Path('reports'),Path('work')
    out.mkdir()
    work.mkdir()
    shutil.copyfile('lock.json',out/'lock.json')
    require(same_technology(audit(out,work),read(Path('reference.json'))),'TT')
    spec=read(Path('samples.json'))
    for mode,job in spec['cases'].items():
        net=gzip.decompress(Path(mode+'.v.gz').read_bytes()).decode()
        Path('work/netlist.v').write_text(net)
        for label,item in job.items():
            folder=out/label
            folder.mkdir()
            activity=saif(net,spec['pi'],unpack(Path(label+'.bin')))
            require(sha256(activity.encode()).hexdigest()==item['sha256'],'SAIF reconstruction')
            Path('work/signals.saif').write_text(activity)
            with (folder/'sta.log').open('w') as log:
                subprocess.run([STA,'-no_init','-threads','1','-exit',label+'.tcl'],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            print(label,(folder/'power.rpt').read_text(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='flow',required=True)
    generate=sub.add_parser('stage')
    for key in ('e13','job','out'):
        generate.add_argument(key,type=Path)
    sub.add_parser('run')
    opts=parser.parse_args()
    if opts.flow=='stage':
        from gates import stage
        stage(opts.e13,opts.job,opts.out)
    else:
        run()
