"""Isolated reread forecast. No concurrent counters or timings are inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from real_predict import get_times, require, rows


def run(args):
    design=defaultdict(list)
    for r in rows(args.design/"design.csv"):
        design[r["case"]].append(r)
    files=json.loads((args.design/"sources.json").read_text())
    calib={r["profile"]:r for r in rows(args.calibration)}
    times=get_times(args.solos,design)
    def one(r):
        record=files[r["key"]]
        path=args.maps/record["file"]
        require(hashlib.sha256(path.read_bytes()).hexdigest()==record["map_sha256"],path)
        prior=calib[r["profile"]]
        time=times[r["case"]]
        inputs=[r["case"],path,*[r[k] for k in
            "length fan local ratio p n_i n_a history_stride k_bytes".split()],
            time["I"],time["A"],*[prior[k] for k in "read write writeback cold_read".split()]]
        proc=subprocess.run([args.engine.resolve()],input=" ".join(map(str,inputs))+"\n",
                            capture_output=True,text=True,check=True)
        require(len(proc.stdout.splitlines())==4,"missing result")
        return proc.stdout
    first=[v[0] for v in design.values() if v[0]["deep"]=="1" and v[0]["state"]=="cold"]
    with args.out.open("x") as f,ThreadPoolExecutor(args.workers) as pool:
        print("case,arm,other,cold,dr",file=f)
        for result in pool.map(one,first):
            f.write(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("design","maps","calibration","solos","engine","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=5)
    run(parser.parse_args())
