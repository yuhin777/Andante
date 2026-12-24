"""Materialize historical address fixtures. No historical timing data are packaged."""

import argparse
import json
from pathlib import Path
from shutil import copyfile, copytree

from design import REF, MAPS, BUNDLE, check, rows, sha, write


def pack(archive,out):
    out.mkdir(parents=True)
    sources = archive / "e07-design-space/results"
    prior = sources / "20261221-model-audit/calibration/stage/reference.json"
    manifest = sources / "20261224-v11/maps/SHA256SUMS"
    check(sha(prior)==REF and sha(manifest)==MAPS,"Historical input ledger")
    refs=json.loads(prior.read_bytes())
    hashes={v.split()[1]:v.split()[0] for v in manifest.read_text().splitlines()}
    table={}
    (out/"maps").mkdir()
    for sms in (84,170):
        write(out/f"design-{sms}.csv",list(rows(sms)))
    for r in rows(84):
        key=r["key"]
        if key in table:
            continue
        name=f"{r['profile']}-{r['length']}-{r['offset']}.bin"
        raw=archive/"e05-operator/results/20261221-prepared-batch/gpu/artifacts/confirmed"/key
        ref=refs[key]
        check(ref["bundle"]==BUNDLE and sha(raw/"run.json")==ref["raw_sha256"]
              and sha(raw/"first.i32")==ref["request"]["ids_sha256"]
              and sha(manifest.with_name(name))==hashes[name], f"Changed fixture {key}")
        table[key]=dict(request=ref["request"],file=name,map_sha256=hashes[name],
                        bundle=ref["bundle"],raw_sha256=ref["raw_sha256"])
        copyfile(manifest.with_name(name),out/"maps"/name)
    (out/"sources.json").write_text(json.dumps(table,indent=2)+"\n")
    copytree(archive/"e05-operator/results/20261224-v11-validation/real/t1-source/bundle",out/"bundle")
    for f in Path(__file__).resolve().parent.iterdir():
        if f.name in {"consumer.py","design.py","driver.py","freeze.py","measure.py",
                       "reduce.py","launch.sh","managed.sh","reader.cu","green.cu"}:
            copyfile(f,out/f.name)
    files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out/"manifest.json").write_text(json.dumps(files,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    pack(**vars(parser.parse_args()))
