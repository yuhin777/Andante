"""Verify the earlier sign-only screen from the complete D32 lane tables."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from corpus import PROFILES,require,digest


def screen(path,ref):
    d=json.loads((path/'profile.json').read_text())
    e=d['events']
    check=Counter(dict(key_updates=e['keys'],key_sign_transitions_ex_first=e['k_sign_changes'],
                       zero_enable_transitions_ex_first=e['nonzero_changes'],d128=e['live'],
                       zero_products_from_key=e['lane_bypasses'],negative_zero_products_from_key=e['negative_zero'],
                       first_of_key_products=e['keys_live']*128,ticks=d['reference']['ticks'],
                       period_ps=d['reference']['core_ps'],q_writes=d['opportunities']['q_words_programmed'],
                       products=128*e['live']))
    with gzip.open(path/'transitions.csv.gz','rt') as f:
        for t in csv.DictReader(f):
            if t['scope']!='within':
                continue
            old,q,k,n=map(int,(t['prev_q'],t['q'],t['k'],t['count']))
            if (old^q)&8:
                a=1-(k>>3)
                y=(q>>3)^a
                check[f'g0_A{a}_Y{y}']+=n
                if k&7:
                    check[f'g1_A{a}_Y{y}']+=n
    for field,value in check.items():
        require(ref[field]==value,field)
    print('PASS',path.name,len(check),'prior counters, within-key sign toggles',
          *(sum(v for k,v in check.items() if k.startswith(g)) for g in ('g0','g1')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    cli.add_argument('prior',type=Path)
    args=cli.parse_args()
    source=args.prior.read_bytes()
    print('activity.json',digest(source))
    for p in PROFILES:
        screen(args.directory/p,json.loads(source)[p])
