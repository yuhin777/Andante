"""Bind the unchanged prepared fixture and exact selected ID inputs. Use a new staging directory."""
from pathlib import Path
import json, csv, shutil, sys, hashlib

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def stage(root, out):
    source=root/'e07-design-space/results/20261221-model-audit'
    cal=source/'calibration'
    bundle=cal/'stage/bundle'
    requests=root/'e05-operator/results/20261221-prepared-batch/gpu/artifacts/confirmed'
    out.mkdir()
    shutil.copytree(bundle,out/'bundle')
    for src in [cal/'stage/reference.json',cal/'pack.py',cal/'stage/solo_counters.py']:
        shutil.copy2(src,out/src.name)
    tiles=source/'study/tiles.csv'
    assert sha(tiles)=='0811e068eef00a9f4cf210d39ae74534202749def6172b4b178090b2d9bc9ffa'
    data={}
    for r in csv.DictReader(tiles.open()):
        p,n,o=r['workload'],r['context'],r['offset']
        seq=data.setdefault('/'.join([o,n,p]),[])
        assert int(r['tile'])==len(seq)
        seq.append([int(r[f]) for f in ['body','retirement','read_bytes']])
    refs=json.loads((out/'reference.json').read_text())
    keys={'pilot':['200000/131072/ax'],'train':[], 'test':[]}
    for key,item in sorted(refs.items()):
        o,n,p=key.split('/')
        if o=='200000' and n in ('131072','262144') and p not in ('mistral','dots_bf'):
            keys['train'].append(key)
        elif ((o=='400000' and n in ('131072','1048576')) or
              (o=='200000' and n=='524288' and p in ('csa','dots_bf','ax'))):
            keys['test'].append(key)
        else: continue
        assert sha(requests/key/'first.i32')==item['request']['ids_sha256']
        assert sha(requests/key/'run.json')==item['raw_sha256']
        assert len(data[key])==128 and sha(bundle/'manifest.json')==item['bundle']
    assert len(keys['train'])==10 and len(keys['test'])==17
    (out/'design.json').write_text(json.dumps(keys,indent=2)+'\n')
    (out/'tiles.json').write_text(json.dumps({k:data[k] for k in keys['train']+keys['test']})+'\n')
    print('\n'.join(k+'/first.i32' for k in keys['train']+keys['test']))

if __name__=='__main__': stage(*map(Path,sys.argv[1:]))
