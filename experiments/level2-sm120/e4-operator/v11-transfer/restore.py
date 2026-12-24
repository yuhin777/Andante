"""Restore the pinned FlashInfer source from local tarballs without contacting a GPU."""

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError,version
import os
from pathlib import Path
import subprocess
import sys
import tarfile


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def unpack(source,name,dest):
    with tarfile.open(source,"r:gz") as t:
        for member in t:
            if member.name.split("/")[0]!=name or ".." in Path(member.name).parts:
                raise ValueError(f"Unexpected source path {member.name}")
            t.extract(member,dest,filter="data")
    return dest/name


def environment(src):
    wanted={r.split("==")[0]:r.split("==")[1] for r in (src/"requirements.lock").read_text().splitlines()
            if r and not r.startswith("#")}
    bad=[]
    for k,v in wanted.items():
        try:
            installed=version(k)
        except PackageNotFoundError:
            installed="missing"
        if installed!=v:
            bad.append(f"{k} {installed}, expected {v}")
    if not bad:
        import torch
        if torch.__version__!="2.11.0+cu130":
            bad.append(f"torch runtime {torch.__version__}, expected 2.11.0+cu130")
    if bad:
        raise RuntimeError("Base runtime differs from the recorded lock\n"+"\n".join(bad))


def restore(source,dest,install):
    for line in (source/"SHA256SUMS").read_text().splitlines():
        sha,name=line.split("  ")
        if digest(source/name)!=sha:
            raise ValueError(f"Changed dependency {name}")
    dest.mkdir(parents=True)
    pin=(source/"revision.txt").read_text().strip()
    tree=unpack(source/"flashinfer.tar.gz",f"flashinfer-{pin}",dest)
    for row in (source/"submodules.txt").read_text().splitlines():
        h,path,*_=row.split()
        name=Path(path).name
        target=tree/path
        mod=unpack(source/f"{name}.tar.gz",f"{name}-{h}",dest)
        if target.exists():
            target.rmdir()
        mod.rename(target)
    print(tree)
    if install:
        if sys.version_info[:2]!=(3,12) or sys.prefix==sys.base_prefix:
            raise RuntimeError("The editable install targets a Python 3.12 virtual environment")
        environment(source)
        env=dict(os.environ,BUILD_NVEP="0",FLASHINFER_BUILD_NO_PIP="1",
                 PIP_NO_INDEX="1",PIP_DISABLE_PIP_VERSION_CHECK="1")
        subprocess.run([sys.executable,"-m","pip","install","--no-build-isolation",
                        "--no-deps","--no-index","-e",tree],env=env,check=True)
        subprocess.run([sys.executable,"-m","pip","check"],env=env,check=True)
        if version("flashinfer-python")!="0.7.6":
            raise ValueError("Unexpected FlashInfer package version")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--install",action="store_true")
    restore(**vars(p.parse_args()))
