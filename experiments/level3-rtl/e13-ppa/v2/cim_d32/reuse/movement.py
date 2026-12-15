"""Analytical wire and read sensitivity. No inferred physical capacitance."""
import argparse
from collections import Counter
from pathlib import Path
from power import read,save,require
from vectors import traces,raw

# Full swing. pJ for one transition into one fF at 0.70 V.
EVENT=0.5*0.7**2*1.e-3


def switches(streams,m):
    totals=Counter()
    for q,keys,limits,h,oracle in streams:
        require(h==64 and limits==(4,4) and len(oracle)==8,'full prefix')
        old=sel=ks=0
        latches=[0]*m
        for base in range(0,4,m):
            for j in range(m):
                word=raw(keys[base+j])
                totals['bank_flips']+=(latches[j]^word).bit_count()
                latches[j]=word
            for _ in range(2*h):
                for j in range(m):
                    x=latches[j]
                    s=int.from_bytes(keys[base+j][64:68],'little')
                    y=(1<<j) if m>1 else 0
                    totals['select_flips']+=(sel^y).bit_count()
                    totals['selected_k_flips']+=(old^x).bit_count()
                    totals['scale_flips']+=(ks^s).bit_count()
                    totals['tokens']+=1
                    old,sel,ks=x,y,s
    return totals


def ledger(e13,report,out):
    base=e13/'20261215-v2-cim-d32/workload'
    mapping,power=report['map'],report['power']
    summary={}
    for profile,streams in traces(e13):
        whole=read(base/profile/'profile.json')['interleave']
        sample={m:switches(streams,m) for m in (1,2,4)}
        tables={}
        for mode,sta in mapping.items():
            m=sta['m']
            data=power[mode+'_'+profile]
            s=data['sample']
            a=sample[m]
            require(a['tokens']==s['live']==2048,'volume')
            require(a['scale_flips']==data['outputs']['kscale_o']['flips'],'scales')
            observed=data['transitions_by_owner']
            require(observed['key_bank_ff']==a['bank_flips'],'raw loaded K transitions')
            if sta['capture']:
                require(observed['key_capture_ff']==a['selected_k_flips'],'selected K switches')
            point=whole[str(m)]
            # A full or suppressed read includes all four slices at one
            # address. Normalize by the number of useful D32 multiplies.
            ratio=s['read']/s['live']
            union=s['lanes']/(128*s['live'])
            norm=586/2048
            full=point['q_word_reads']/(4*point['tokens'])
            full_union=point['union_bit_pairs']/(512*point['tokens'])
            costs=Counter()
            for key,v in data['owners_pj'].items():
                if key in ('key_bank_ff','key_bank_logic'):
                    role='K_storage'
                elif key.startswith('key_'):
                    role='K_select'
                elif key.startswith('scale_'):
                    role='K_scale'
                elif key.startswith('fp_context'):
                    role='FP_context'
                elif key.startswith('steering'):
                    role=key
                elif key.startswith(('term','quad','partial','product')):
                    role='arithmetic'
                else:
                    role='control_or_shared'
                costs[role]+=norm*v['total']
            costs['ideal_clock']=norm*data['external_clock_pj']
            require(abs(sum(costs.values())-data['per_live_d32_pj'])<1.e-4,'attribution')
            gate=data['per_live_without_q_driver_proxy_pj']
            storage=sum(data['owners_pj'][bank+'_ff']['internal']*norm
                        for bank in ('key_bank','scale_bank','fp_context'))
            # Optimistic sensitivity. Eliminate every incremental bank's
            # internal FF energy and source clock load, with zero ICG cost.
            storage+=costs['ideal_clock']*(928*m/sta['flops'])
            tables[mode]=dict(gate_no_q_proxy=gate,gate=data['per_live_d32_pj'],costs=costs,
                              bank_internal_plus_clock=storage,
                              response_external=norm*data['inputs']['response_i']['pj'],
                              non_response_external=norm*sum(d['pj'] for k,d in data['inputs'].items() if k!='response_i'),
                              switches=a,read=ratio,union=union,history_read=full,history_union=full_union,
                              raw_k_pj_per_extra_ff=EVENT*a['selected_k_flips']/(4*a['tokens']),
                              history_k_pj_per_extra_ff=EVENT*point['k_flips']/(4*point['tokens']))
        # The fixed read event and per-lane activation are distinct terms.
        # The isolated test windows carry the complete 58-cycle group tail.
        for style in ('local','capture'):
            for m,prior in ((2,1),(4,1),(4,2)):
                v=tables[f'm{m}_{style}']
                p=tables[f'm{prior}_{style}']
                diff=v['gate_no_q_proxy']-p['gate_no_q_proxy']
                gate_plus=v['gate']-p['gate']
                gated=diff-v['bank_internal_plus_clock']+p['bank_internal_plus_clock']
                frontier=dict(extra_no_q_proxy=diff,extra_ideal_bank_relief=gated,
                              extra_with_proxy=gate_plus,
                              extra_all_inputs=diff+v['non_response_external']+v['response_external']-
                                               p['non_response_external']-p['response_external'],
                              extra_long_k_pj_per_ff=v['raw_k_pj_per_extra_ff']-p['raw_k_pj_per_extra_ff'])
                for key in ('read','union','history_read','history_union'):
                    reduction=p[key]-v[key]
                    require(reduction>0,'read reduction')
                    frontier['saved_'+key]=reduction
                    frontier['threshold_'+key]=diff/reduction
                    frontier['threshold_ideal_bank_relief_'+key]=gated/reduction
                    frontier['threshold_with_proxy_'+key]=gate_plus/reduction
                v['vs_m'+str(prior)]=frontier
        summary[profile]=tables
    require(not out.exists(),'fresh output')
    save(out,summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('e13','audit','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    ledger(args.e13,read(args.audit),args.out)
