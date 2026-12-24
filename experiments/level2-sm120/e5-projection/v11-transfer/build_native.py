"""Export the original paired engine plus device-specific capacities into a fresh kit."""
import shutil
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'v11-contention'
sys.path.insert(0,str(PREV))
from proxy import stage
from stage import once


def export(dst,priors):
    stage(dst)
    cpp=dst/'proxy.cpp'
    c=cpp.read_text().replace('../../../../sm120/', 'sm120/')
    for before,after in [('c.mib=64;', 'c.mib=TRANSFER_MIB;'),
                         ('na==84||na+ni==84','na==TRANSFER_SMS||na+ni==TRANSFER_SMS'),
                         ('na==84 && variant','na==TRANSFER_SMS && variant'),
                         ('shares?84-ni','shares?TRANSFER_SMS-ni'),
                         ('84-ni SMs','device SMs minus ni')]:
        c=once(c,before,after)
    cpp.write_text(c)
    for folder in ['runtime','v11']:
        subtree=Path('sm120/model')/folder
        dst_sub=dst/subtree
        dst_sub.mkdir(parents=True)
        for h in (HERE.parents[3]/subtree).glob('*.hpp'):
            shutil.copyfile(h,dst_sub/h.name)
    for item in ['calibration.csv','solo-kernels.json']:
        shutil.copyfile(priors/item,dst/item)
    src=(PREV/'proxy.py').read_text()
    src=src[:src.index('def stage(')]+src[src.index('def releases('):src.index('if __name__')]
    src=src[:src.index('from stage import')] + 'from real_predict import rows, require, get_times, HEADER\n'+src[src.index('VARIANTS='):]
    src=src[:src.index('    ports=rows(')]+'    rates=args.rates\n'+src[src.index('    prior={'):]
    src=once(src,'len(layout)==84','28<=len(layout)<=56')
    src=once(src,'reduced=partition[r["key"],r["n_i"],r["fan"]]',
             '''reduced=partition.get((r["key"],r["n_i"],r["fan"]),
                              case["A"]*args.sms/(args.sms-int(r["n_i"])))''')
    (dst/'forecast.py').write_text(src.rstrip()+'\n')
    support=(PREV.parent/'v11-validation/real_predict.py').read_text().split('def main(')[0]
    (dst/'real_predict.py').write_text(support.rstrip()+'\n')
    for name in ['native.py','metrics.py']:
        shutil.copyfile(HERE/name,dst/name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("priors",type=Path)
    opt=parser.parse_args()
    export(opt.dest,opt.priors)
