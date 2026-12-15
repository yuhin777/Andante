"""Exercise every reduction with the real retained-key controller and C12 reference."""
import argparse
from pathlib import Path
import shutil
import subprocess

from experiment import HERE,DIGITAL,held,save,sha,require


def bench():
    s=(DIGITAL/"held_tb.sv").read_text()
    s=s.replace("[0:19]","[0:27]").replace("m<20","m<28").replace("i<20","i<28")
    s=s.replace("PASS held modes=20","PASS fused modes=28")
    s=held.once(s,"S = m==18","S = (m==24 || m==25) ? 4 : m>=20 ? 6 : m==18")
    s=held.once(s,"d32 #(.MODE(m)) dut (","""if (m<20) begin : control_design
    baseline #(.MODE(m)) dut (
      .clk, .read_i(rd), .load_key_i(load), .key_i(next_key), .response_i(q),
      .steer_o(control), .active_o(actual[m][26]), .partial_o(actual[m][25:0])
    );
    end else d32 #(.MODE(m)) dut (""")
    s=held.once(s,"check[10].dut.parent_q","check[10].control_design.dut.parent_q")
    return held.once(s,'$fatal(1,"K steering");','''$fatal(1,"K steering");
        for (int i=20; i<28; i++)
          if (steer[i] !== ((i==24 || i==25) ? steer[13] : steer[15]))
            $fatal(1,"Steering mismatch %0d",i);''')


def verify(checkout,out):
    out.mkdir()
    held.screen.extract(checkout/held.RTL,out)
    (out/"controller.sv").write_text(held.controller(checkout/held.RTL))
    (out/"baseline.sv").write_text(held.once(held.rtl(),"module d32","module baseline"))
    (out/"held_tb.sv").write_text(bench())
    shutil.copyfile(HERE/"fused.sv",out/"fused.sv")
    files=["baseline.sv","fused.sv","reference.sv","controller.sv","held_tb.sv"]
    for cmd in (["verilator","--lint-only","--timing","--top-module","held_tb",*files],
                ["iverilog","-g2012","-s","held_tb","-o","test.vvp",*files],["vvp","test.vvp"]):
        with (out/(cmd[0]+".log")).open("w") as log:
            subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    require("PASS fused" in (out/"vvp.log").read_text(),"Controller test")
    save(out/"verified.json",{name:sha(out/name) for name in files+["production.svh","vvp.log"]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    verify(args.checkout,args.out)
