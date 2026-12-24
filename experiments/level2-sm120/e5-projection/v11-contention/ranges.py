"""Stage post-test NCU application ranges using the same native eager launches."""
from pathlib import Path
import argparse
import shutil
from stage import once


def ranges(src, dest, shared=False):
    shutil.copytree(src, dest)
    fn = dest/"measure.py"
    body = fn.read_text()
    # Application replay reruns the whole process. Keep every pass, with a
    # deterministic release order and the first pass's solo control target.
    body = once(body, 'out.mkdir()', '''pass_id=0
while out.exists():
    pass_id+=1
    out=Path("out")/f"pass-{pass_id}"
out.mkdir()''')
    body = once(body, '            pi,pa = pilots[name]', '''            if pass_id:
                pilots[name]=json.loads(Path("out/pilots-0.json").read_text())[name]
            pi,pa = pilots[name]''')
    body = once(body,'Path("out/pilots.json")','Path(f"out/pilots-{pass_id}.json")')
    body = once(body, '    cases[r["key"]][r["case"]].append(r)',
                '    if r["policy"]=="'+('shared' if shared else 'green')+(
                    '" and r["mode"] in ("I","A","IA","AI","joint","control_joint"):\n'
                    '        cases[r["key"]][r["case"]].append(r)'))
    body = once(body, "        call(lib.mark, primary, self.epoch)",
                "        if rep>=0:\n            cuda.cudart().cudaProfilerStart()\n"
                "        call(lib.mark, primary, self.epoch)")
    body = once(body, "        primary.synchronize()\n\n        def ns",
                "        primary.synchronize()\n        if rep>=0:\n"
                "            cuda.cudart().cudaProfilerStop()\n\n        def ns")
    body = once(body, "range(2 if panel==\"smoke\" else 13)", "range(2)")
    left = body.index("            with torch.profiler.profile(")
    right = body.index('            if p["policy"]=="green":', left)
    fn.write_text(body[:left]+body[right:])
    sh=dest/"launch.sh"
    text=sh.read_text().split('nvidia-smi --query-gpu')[0]
    sh.write_text(text+'''ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
"$ncu" --version > out/ncu.txt
metrics=lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_sectors_op_read_lookup_hit.sum
"$ncu" --replay-mode app-range --cache-control none --clock-control none \\
    --metrics "$metrics" --csv --page raw --log-file out/counters.csv \\
    "$(command -v python)" -B -u measure.py test
gzip -n out/counters.csv
nvidia-smi > out/after.txt
''')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--shared",action="store_true")
    a = p.parse_args()
    ranges(a.src,a.dest,a.shared)
