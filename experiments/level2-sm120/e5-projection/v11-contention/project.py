"""Re-run the 170+170 prepared B8 architecture at every historical paired offset."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v11"))
sys.path.insert(0,str(HERE.parents[3]))
from traffic import check, coefficients, historical, read, select, template
from projection import cs, close, tiles

CASES="base ports l2_only dram_only strong loss10 loss15 loss30 i15 a15 traffic adverse".split()


def project(args):
    src=args.inputs
    old,_,_,counters,_=cs.inputs(src/"input")
    historical(args.maps,src/"input/counters.csv")
    fit=coefficients(src/"calibration.csv")
    costs={select(r):r for r in read(src/"historical.csv")}
    source=[r for r in read(src/"nominal.csv") if int(r["batch"])==8]
    ref=[r for r in source if r["arm"]=="async"]
    serial={select(r):float(r["v11_us"]) for r in source if r["arm"]=="serial"}
    check(len(ref)==len(serial)==84,"7 x 4 x 3 reference")
    options=["base"]+[v for v in args.scenarios if v!="base"]

    def replay(r):
        key=select(r)
        name,length,offset=key
        one=old[(*key,1)]
        board,delivery,_,_,_=cs.service(one,counters[key],cs.Scenario("nominal"),True)
        profile=cs.CONTINUOUS_PROFILES[name]
        aux=fit[name]
        main=int(costs[key]["kv_rounded"])+int(costs[key]["id_bytes"])+sum(aux[:2])
        records,grid=tiles(profile,length,board,main)
        opt=tuple(map(str,(template(args.maps,key),*aux,",".join(options))))
        y=cs.simulate(args.engine,board,profile,records,float(one["main_floor_us"]),
                      batch=8,overlap=True,warm=0,epochs=1,delivery=delivery,grid=grid,
                      batch_barrier=True,engine_args=opt)
        dispatch=float(r["dispatch_us"])
        close(y["base_cycles"]/board.mhz+dispatch,float(r["v11_us"]),key)
        close(y["full"],float(r["full"]),key)
        rows=[]
        for tag in options:
            def val(s): return y[tag+"_"+s]
            rows.append(dict(profile=name,length=length,offset=offset,scenario=tag,batch=8,
                native_us=r["native_us"],best_us=r["best_native_us"],serial_us=serial[key],
                v10_us=r["v10_us"],nominal_us=r["v11_us"],dispatch_us=dispatch,
                predicted_us=val("cycles")/board.mhz+dispatch,overlap_us=val("mixed")/board.mhz,
                i_delay_us=val("di")/board.mhz,a_delay_us=val("da")/board.mhz,
                dram=val("dram"),l2=val("l2"),residual=val("iterate")))
        return rows
    with args.out.open("x") as f,ThreadPoolExecutor(args.workers) as work:
        writer=None
        for rows in work.map(replay,ref[:args.limit]):
            if not writer:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            f.flush()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("engine","maps","inputs","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--scenarios",choices=CASES,nargs="+",default=CASES)
    parser.add_argument("--limit",type=int,default=84)
    parser.add_argument("--workers",type=int,default=6)
    project(parser.parse_args())
