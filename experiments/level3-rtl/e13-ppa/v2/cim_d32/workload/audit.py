#!/usr/bin/env python3
"""Reproduce D32 tables and validate against retained mixed Indexer evidence."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from corpus import (Evidence, PROFILES, csa, digest, dots, hashes,
                    require, restore_dots, traces)
from interleave import interleave
from layout import layouts
from tables import tables

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')


def run_native(tmp):
    compiler=os.environ.get('CXX','c++')
    flags=['-O3','-std=c++17','-Wall','-Wextra','-Werror','-ffp-contract=off','-I'+str(ROOT)]
    for prog in ('profile','domain'):
        subprocess.run([compiler,*flags,HERE/(prog+'.cpp'),'-o',tmp/prog],check=True)
    return subprocess.check_output([tmp/'domain'])


def input_evidence(ev,name):
    source=hashes(ev.read('source.sha256'))
    for role in ('fetch','score','ctrl'):
        path='rtl/openbpu4/folded/openbpu4_fold_'+role+'.sv'
        require(digest((ROOT/path).read_bytes())==source[path],path)
    if name=='dots3':
        oracle='test/openbpu4_andante/score/arithmetic.h'
        require(digest((ROOT/oracle).read_bytes())==source[oracle],'reference precision')
    image=restore_dots(ev) if name=='dots3' else None
    return [csa(req,ev.keys) if name=='csa' else dots(image,req,ev.keys) for req in (0,1)]


def mask_and_score(ev,name,path,inputs):
    # All causal and padded scores are regenerated. Only live entries produce
    # a rank on Folded. The comparison to the all-key oracle is separate.
    score=(path/'scores.bin').read_bytes()
    n=ev.keys
    top=512 if name=='csa' else 2048
    require(len(score)==8*n*4,'all row scores')
    ids=bytearray()
    for j,(_,_,bounds) in enumerate(inputs):
        req=score[j*16*n:(j+1)*16*n]
        if name=='csa':
            require(digest(req)==ev.inputs[f'scores{j}.bin'],'frozen CSA scores')
        part=bytearray()
        for r,limit in enumerate(bounds):
            values=struct.unpack_from('<'+str(n)+'f',req,4*r*n)
            winners=sorted(range(limit),key=lambda i:(values[i],i),reverse=True)[:top]
            part+=struct.pack('<'+str(top)+'I',*sorted(winners))
        ids+=part
        if name=='csa':
            require(digest(part)==ev.inputs[f'expected_ids{j}.bin'],'frozen CSA IDs')
            require(part==gzip.decompress(ev.read(f'mixed/ddr_ids{j}.bin.gz')),'CSA RTL IDs')
    if name=='dots3':
        oracle=hashes(ev.read('dots3-inputs.sha256'))
        require(digest(score)==oracle['expected/scores.bin'],'frozen dots3 scores')
        require(digest(ids)==oracle['expected/ids.bin'],'frozen dots3 IDs')
        out=ev.raw('output.bin')
        for req in range(2):
            pos=req*0x2000000+0x160000
            require(ids[req*16*top:(req+1)*16*top]==out[pos:pos+16*top],'dots3 RTL IDs')
    return digest(ids)


def compare_64(ev,name,path,inputs):
    for c in (0,1):
        for role in ('dots','ranks'):
            key=role+str(c)+'.bin'
            actual=(path/key).read_bytes()
            require(digest(actual)==ev.samples[key],key+' full hash')
            if name=='dots3' or role=='ranks':
                require(ev.raw(key)==actual,key+' frozen stream')
            else:
                blocks=json.loads(ev.read('mixed/blocks.json'))[key]
                step=1<<20
                require(len(actual)==blocks['bytes'] and
                        [digest(actual[j:j+step]) for j in range(0,len(actual),step)]==
                        blocks['sha256_per_mib'],'CSA blocks')
                require(actual[:4096]+actual[-4096:]==gzip.decompress(
                    ev.read('mixed/'+key+'.ends.gz')),'CSA boundaries')
    return mask_and_score(ev,name,path,inputs)


def compare_32(inputs,path,ref):
    # H32 is a domain stress case, derived from the low 32 heads. Select
    # exactly the corresponding eight-byte low/high records in H64 order.
    for c in (0,1):
        key=f'dots{c}.bin'
        full=(ref/key).read_bytes()
        got=(path/key).read_bytes()
        i=j=0
        for _,k,bounds in inputs:
            for t in range(len(k)):
                take=8*32*sum(t<n for n in bounds[2*c:2*c+2])
                require(full[i:i+take]==got[j:j+take],'H32 subset')
                i+=take*2
                j+=take
        require(i==len(full) and j==len(got),'H32 extent')


def counters(ev,inputs,stats):
    log=ev.read('mixed.log').decode()
    env=dict(x.split('=') for x in ev.read('environment').decode().splitlines()[-1].split())
    require(int(env['AXI_SLOT_PS'])==5000,'service')
    ticks,=re.findall(r'(?m)^TOTAL mixed (\d+) ',log)
    banks=[]
    events={}
    for line in log.splitlines():
        if not line.startswith('ACTIVITY '):
            continue
        f=dict(x.split('=') for x in line.split()[1:])
        if f['type']=='event':
            events[int(f['core']),f['name']]=int(f['count'])
        if f['type']=='bank' and f['role'] in ('fold_q','fold_k','fold_meta'):
            banks.append(f)
    live=0
    for c in (0,1):
        rows=sum(sum(b[2*c:2*c+2]) for _,_,b in inputs)
        groups=ev.keys*2//16
        expected=dict(start=2,k_fill=groups,k_release=groups,q_lines=288,q_scale=256,
                      q_weight=256,score_issue=ev.keys*2*128,score_live=rows*64,rank=rows,
                      mul=rows*32,fma=rows*32,add=rows*35)
        for k,v in expected.items():
            require(events[c,'fold_'+k]==v,k)
        for role,count,reads,writes in (('fold_q',4,rows*64,256),('fold_meta',1,rows*64,512),
                                       ('fold_k',2,groups*24,groups*17//2)):
            entry=[x for x in banks if int(x['core'])==c and x['role']==role]
            require(len(entry)==count and all(int(x['read'])==reads and int(x['write'])==writes
                    for x in entry),role+' physical activity')
        live+=rows*64
    require(live==stats['events']['live'],'live population')
    return dict(ticks=int(ticks),core_ps=int(env['OB4_CORE_PS']),slot_ps=5000)


def inventory(stats,heads):
    e=stats['events']
    words=e['live']*4
    n=e['keys']
    pairs=e['pair_reads']
    require(e['live']==pairs+e['consecutive_row_pairs'],'paired addresses')
    require(e['live']==e['served_ranks']*heads and e['slots']==2*heads*n,
            'scheduled and live')
    # Four descriptors, both rows populated. Alternative widths are
    # conditional counts. They require appropriate recovery and wiring.
    return dict(q_words_programmed=4*2*heads*4,q_metadata_writes=4*2*heads*2,
                q_lines=4*2*(heads//16)*18,k_lines=n//16*17,k_slot_reads=n*3,
                k_latch_potential_reads=n//16*17,q_read_words=words,
                q_read_bit_pairs=words*128,q_read_bit_pairs_k_nonzero=4*(words*32-e['lane_bypasses']),
                q_two_row_wide_reads=pairs*4,q_two_row_wide_bits=pairs*4*256,
                k_slice_captures=words,k_once_per_live_key=4*e['keys_live'],
                k_payload_lines_common_across_two_cores=n//32*17,
                d32_egress_bits=words*27, schedule_ticks_per_group=16*(4+2*heads)+58)


def analyze(name,root,out,tmp):
    ev=Evidence(root,name)
    inputs=input_evidence(ev,name)
    packed=tmp/(name+'.bin')
    with packed.open('wb') as f:
        for q,k,bounds in inputs:
            f.write(struct.pack('<4I',*bounds))
            f.write(b''.join(q))
            f.write(b''.join(k))
    for h in (64,32):
        key=name if h==64 else name+'-h32'
        stage=tmp/key
        stage.mkdir()
        subprocess.run([tmp/'profile',str(h),str(ev.keys),packed],cwd=stage,check=True)
        stats=tables(stage)
        layouts(inputs,h,stats)
        stats['interleave']=interleave(inputs,h,stats)
        stats['opportunities']=inventory(stats,h)
        stats['stream_hashes']={p.name:digest(p.read_bytes()) for p in sorted(stage.glob('*.bin'))}
        if h==64:
            stats['ids_sha256']=compare_64(ev,name,stage,inputs)
            stats['reference']=counters(ev,inputs,stats)
        else:
            compare_32(inputs,stage,tmp/name)
        d=out/key
        d.mkdir(exist_ok=True)
        for f in ('pairs.csv','groups.csv','events.csv','transitions.csv.gz','magnitudes.csv'):
            shutil.copyfile(stage/f,d/f)
        dump(d/'profile.json',stats)
        print('PASS',key,stats['events']['live'],'D128 tokens',flush=True)
    return dict(path=ev.base.name,files=ev.used,packed_sha256=digest(packed.read_bytes()),
                bounds=[b for _,_,b in inputs])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('e12',type=Path,help='main E12 results directory')
    parser.add_argument('out',type=Path,help='new local measurement directory')
    args=parser.parse_args()
    require(sys.byteorder=='little','little-endian host required')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as work:
        tmp=Path(work)
        domain=run_native(tmp)
        (out/'domain.log').write_bytes(domain)
        print(domain.decode(),end='')
        results={case:analyze(case,args.e12,out,tmp) for case in PROFILES}
        traces(args.e12,out)
        results['tokens_sha256']=digest((out/'tokens.hex').read_bytes())
        dump(out/'inputs.json',results)


if __name__=='__main__':
    main()
