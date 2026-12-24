"""Construct the diagnostic without mutating either registered package."""
import argparse
from pathlib import Path
import shutil

here=Path(__file__).resolve().parent


def stage(native,model,press,dest):
    dest.mkdir(exist_ok=True)
    for path in [native/n for n in ('design.py','freeze.py','consumer.py','sources.json','manifest.json',
                                     'bundle','design-84.csv','design-170.csv')]+[
            model/n for n in ('sm120','real_predict.py','coincidence.hpp','calibration.csv')]+[
            press/n for n in ('run.py','metrics.py','green.cu','pressure.cu')]+[
            here/n for n in ('host.cu','hybrid.py','run.sh','protocol.md')]:
        target=dest/path.name
        if path.is_dir():
            shutil.copytree(path,target)
        else:
            shutil.copyfile(path,target)
    (dest/"hot.cuh").write_text((press/"pressure.cu").read_text().split("struct Gpu {")[0])
    # Reuse the frozen replay for A-only bytes at each exact partition size.
    # The original guard only allowed the two native grid sizes. The caller
    # emits a single A-only job and does not request any K replay.
    raw=(model/'proxy.cpp').read_text()
    guard='(ni==8||ni==64)'
    assert raw.count(guard)==1
    (dest/'solo.cpp').write_text(raw.replace(guard,'(ni==16||ni==24||ni==32||ni==48)'))
    # Carry full-precision M5 A bytes into the pressure rule. The registered
    # A surrogate uses multiples of 1/16 instead.
    p=(press/'run.py').read_text()
    term='al*int(r["unique"])/16'
    block=p[p.index('def hard('):p.index('def frozen(')]
    assert block.count(term)==1
    (dest/'service.py').write_text(block.replace(term,'float(r["adr"])'))
    m=(native/'measure.py').read_text()
    # Use exactly the native preflight, stream creation and placement checks.
    (dest/'contexts.py').write_text('import ctypes as ct\nimport json\nimport torch\nfrom design import check\n'
           'cuda=torch.cuda\n'+m[m.index('def call('):m.index('availability={}')])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['native','model','press','dest']:
        ap.add_argument(k,type=Path)
    stage(**vars(ap.parse_args()))
