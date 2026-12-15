"""Generate a local scorer sandbox from the immutable C12 source."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"digital"))
import held
from screen import extract, require, save, sha, RTL, SCORE

FPU = "d361da140e43d13ab5a58ab79be93aa14f89909684ef1b3c143a046b3d206cb8"


def trial(source):
    # Change only the first module. Keep both production K64 instances,
    # tags, timing, exception priority, FP logic and ranking identical.
    require(sha(source)==SCORE,"Frozen score")
    top = source.read_text().split("endmodule",1)[0]+"endmodule\n"
    top = held.once(top,"module openbpu4_fold_score (","""module trial #(
  parameter int MODE=26, TOPOLOGY=0,
  parameter bit HOLD_ZERO=1'b0
) (""")
    top = held.once(top,"  logic [511:0] key_bits_q;\n","")
    top = held.once(top,"""        8'd1: key_bits_q[255:0] <= key_data_i[256*key_q[0]+:256];
        8'd2: key_bits_q[511:256] <= key_data_i[256*key_q[0]+:256];
""","")
    before, tail = top.split("    openbpu4_fold_score_slice slice (")
    _, after = tail.split("    );",1)
    return before+"""    wire load = !start_i && running_q && step_q == (s>=2 ? 8'd2 : 8'd1);
    wire [127:0] returning = key_data_i[128*{key_q[0],1'(s)}+:128];
    wire owned;
    d32_macro #(.MODE(MODE),.TOPOLOGY(TOPOLOGY),.HOLD_ZERO(HOLD_ZERO)) slice (
      .clk, .clear_i(clear), .write_i(q_wr_i && q_slice_i == 2'(s)),
      .read_i(live_o), .addr_i(live_o ? issue_addr : q_addr_i),
      .data_i(q_data_i), .load_key_i(load), .key_i(returning),
      .valid_o(owned), .active_o(active[s]), .partial_o(partial[s])
    );
    always @(posedge clk)
      if (!clear && owned !== owner_q[D-1].live)
        $fatal(1,"Slice and score lost alignment");"""+after


def stage(checkout,e13,dest):
    dest.mkdir()
    score = checkout/RTL
    extract(score,dest)
    (dest/"trial.sv").write_text(trial(score))
    (dest/"baseline.sv").write_text(held.once(held.rtl(),"module d32","module baseline"))
    shutil.copyfile(HERE.parent/"fused/fused.sv",dest/"fused.sv")
    shutil.copyfile(score,dest/"score.sv")
    for file in ("macro.sv","score_tb.sv","slice_tb.sv"):
        shutil.copyfile(HERE/file,dest/file)
    fpu = e13/"20261214-v2-c12-integration/cluster-c12/design/VortexFPU.sv"
    require(sha(fpu)==FPU,"Pinned Vortex FPU")
    save(dest/"stage.json",dict(vortex=FPU,files={p.name:sha(p) for p in dest.iterdir()}))


def execute(e13,dest):
    job = json.loads((dest/"stage.json").read_text())
    for file,h in job["files"].items():
        require(sha(dest/file)==h,file)
    fpu = e13/"20261214-v2-c12-integration/cluster-c12/design/VortexFPU.sv"
    require(sha(fpu)==job["vortex"]==FPU,"FPU")
    files = ["baseline.sv","fused.sv","macro.sv"]
    return [
        ("lint",["verilator","--lint-only","--timing","--top-module","slice_tb",
                 *files,"slice_tb.sv"]),
        ("compile_slice",["iverilog","-g2012","-s","slice_tb","-o","test.vvp",*files,"slice_tb.sv"]),
        ("slice",["vvp","test.vvp"]),
        ("compile_score",["verilator","--binary","--timing","--assert","-j","2",
          "--top-module","score_tb",str(fpu),*files,"score.sv","trial.sv","score_tb.sv"]),
        ("score",["./obj_dir/Vscore_tb"])
    ]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["stage","run"])
    for name in ("checkout","e13","dest"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    if args.action=="stage":
        stage(args.checkout,args.e13,args.dest)
    else:
        expected=json.loads((args.dest/"stimulus.json").read_text())
        for case in ("slice","score"):
            require(sha(args.dest/(case+".hex"))==expected[case]["sha256"],case+" stimuli")
        commands=execute(args.e13,args.dest)
        save(args.dest/"commands.json",commands)
        for name,cmd in commands:
            with (args.dest/(name+".log")).open("w") as f:
                subprocess.run(cmd,cwd=args.dest,stdout=f,stderr=subprocess.STDOUT,check=True)
            if name in ("slice","score"):
                log=(args.dest/(name+".log")).read_text()
                require("PASS" in log and f'cycles={expected[name]["cycles"]}\n' in log,name)
                print(log.splitlines()[0],flush=True)
        for conflict,row in [("write","0 1 1 00 0 0 0 0 0 0"),("key","0 0 1 00 0 1 0 0 0 0")]:
            work=args.dest/("negative-"+conflict)
            work.mkdir()
            (work/"slice.hex").write_text("1 0 0 00 0 0 0 0 0 0\n"+row+"\n")
            with (work/"observed.log").open("w") as f:
                result=subprocess.run(["vvp","../test.vvp"],cwd=work,stdout=f,stderr=subprocess.STDOUT)
            require(result.returncode!=0 and "One read conflicts" in (work/"observed.log").read_text(),
                    "missing conflict check "+conflict)
            print("PASS rejected read plus "+conflict)
