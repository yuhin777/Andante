"""Count the D32 read and PP interface events. No per-line price or discharge probability."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from screen import require, sha, save


def events(q,k):
    qh,ql = int(bool(q&6)),q&1
    kh,kl = int(bool(k&6)),k&1
    live = kh | kl
    pp = (qh*kh,qh*kl,ql*kh,ql*kl)
    sig = ((pp[2]+pp[1]) << 1) + pp[3] + (pp[0]<<2)
    require(sig == (qh*2+ql)*(kh*2+kl), "PP reconstruction")
    return dict(lanes=1,raw_q_bits=4,masked_q_bits=4*live,masked_q_ones=live*q.bit_count(),
                q_ones=q.bit_count(),k_ones=k.bit_count(),k_zero=1-live,k_negative_zero=int(k==8),
                k_high=kh,k_low=kl,k_both=kh*kl,pp_unconditional=4,pp_enabled=2*(kh+kl),
                pp_ones=sum(pp),pp_hh=pp[0],pp_hl=pp[1],pp_lh=pp[2],pp_ll=pp[3],
                pp_dual_q_exp=int((q&6)==6)*(kh+kl),sideband_unconditional=3,
                sideband_enabled=3*live,sideband_ones=live*(q>>1).bit_count(),
                logical_mask_enable=live,logical_steer_enable=kh+kl,
                product_nonzero=int(bool(sig)),hidden_one=qh)


def profile(folder):
    paths = [folder/f for f in ('pairs.csv','groups.csv','profile.json')]
    ref = json.loads(paths[2].read_bytes())['events']
    sums = [Counter() for _ in range(4)]
    seen = set()
    with paths[0].open() as f:
        for r in csv.DictReader(f):
            s,q,k,n = (int(r[x]) for x in ('slice','q','k','count'))
            require(0<=s<4 and 0<=q<16 and 0<=k<16 and n>=0 and (s,q,k) not in seen,
                    "Unexpected profile")
            seen.add((s,q,k))
            sums[s].update({key:v*n for key,v in events(q,k).items()})
    require(len(seen)==1024,"Missing pair bins")
    with paths[1].open() as f:
        groups = [r for r in csv.DictReader(f) if r['width']=='1']
    require(sorted(int(g['slice']) for g in groups)==list(range(4)),"Lane grouping")
    for r in groups:
        row = sums[int(r['slice'])]
        require(row['lanes']==int(r['groups'])==ref['live']*32 and
                row['k_zero']==int(r['all_k_zero']) and
                row['lanes']-row['product_nonzero']==int(r['all_product_zero']),"Lane totals")
    total = Counter()
    for row in sums:
        total.update(row)
    for key,name in [('k_zero','lane_bypasses'), ('k_negative_zero','negative_zero'),
                     ('q_ones','q_ones'), ('k_ones','k_ones')]:
        require(total[key]==ref[name],key)
    active = total['pp_enabled']+total['sideband_enabled']
    return dict(inputs={f.name:sha(f) for f in paths},per_slice=sums,total=total,
                live=ref['live'],masked_slots=ref['masked_slots'],
                lane_skip_fraction=total['k_zero']/total['lanes'],
                conditional_lines_per_read=active/(4*ref['live']),
                conditional_pp_lines_per_read=total['pp_enabled']/(4*ref['live']),
                asserted_pp_per_read=total['pp_ones']/(4*ref['live']),
                asserted_dual_exp_per_read=total['pp_dual_q_exp']/(4*ref['live']),
                masked_q_lines_per_read=total['masked_q_bits']/(4*ref['live']))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    require(not args.out.exists(),"Fresh output required")
    data = {name:profile(args.workload/name) for name in ("csa","dots3","csa-h32","dots3-h32")}
    save(args.out,data)
    for name,r in data.items():
        print(name,{k:round(v,5) for k,v in r.items() if isinstance(v,float)})
