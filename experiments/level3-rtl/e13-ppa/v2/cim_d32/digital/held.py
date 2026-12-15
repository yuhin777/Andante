"""Add the common parent key word and compare retained versus captured operands."""
import argparse
from pathlib import Path
import shutil
import subprocess

import screen
from screen import HERE, RTL, SCORE, read, require, save, sha

CASES = {0:"capture_c12",1:"capture_factored",2:"capture_three",4:"capture_pp",6:"capture_mask",
         9:"held_c12",10:"held_factored",11:"held_three",12:"held_defer",13:"held_pp",
         15:"held_mask",18:"held_3k",19:"held_mask_3k"}


def once(s,key,replacement):
    require(s.count(key)==1,key)
    return s.replace(key,replacement)


def rtl():
    text = (HERE/"d32.sv").read_text()
    text = text.replace("MODE","STYLE")
    text = once(text,"parameter integer STYLE = 0,", """parameter integer MODE = 0,
  localparam integer STYLE = MODE == 18 ? 2 : MODE == 19 ? 7 : MODE >= 9 ? MODE-9 : MODE,""")
    text = once(text,"input logic clk, read_i,","input logic clk, read_i, load_key_i,")
    text = once(text,"  logic [127:0] key_q;", """  logic [127:0] parent_q, key_q;
  always_ff @(posedge clk) begin
    if (load_key_i) parent_q <= key_i;
  end""")
    text = once(text,"""  always_ff @(posedge clk) begin
    if (read_i) key_q <= key_i;
  end""","""  if (MODE < 9) begin : captured
    always_ff @(posedge clk) begin
      if (read_i) key_q <= parent_q;
    end
  end else assign key_q = parent_q;""")
    text = once(text,"incoming = key_i","incoming = parent_q")
    return once(text,"if (STYLE == 2 || STYLE == 7) assign mag = three(a,b);","""if (MODE == 18 || MODE == 19) begin : predecoded
        wire [3:0] raw_k = key_i[4*i+:4];
        wire hi_k = |raw_k[2:1];
        wire lo_k = raw_k[0];
        logic [2:0] triple_q;
        always_ff @(posedge clk) begin
          if (load_key_i) triple_q <= {hi_k & lo_k, hi_k & ~lo_k, hi_k ^ lo_k};
        end
        assign mag = (&a) ? {triple_q,b[0]} :
                     a[1] ? {1'b0,b,1'b0} : a[0] ? {2'b00,b} : 4'd0;
      end else if (STYLE == 2 || STYLE == 7) assign mag = three(a,b);""")


def controller(source):
    require(sha(source)==SCORE,"Controller source")
    body = source.read_text().split("  function automatic logic live(")[1].split("  // Dot owner")[0]
    return """module controller (
  input logic clk,rst_n,clear_i,start_i,h64_i,
  input logic [14:0] group_i,
  input logic [1:0][19:0] bounds_i,
  input logic [511:0] key_data_i,
  output logic key_rd_o,release_o,issue_o,live_o,
  output logic [4:0] key_line_o
);
  function automatic logic live(""" + body + "endmodule\n"


def runner():
    # Generate a distinct executable. Preserve the sealed initial nine-mode recipe.
    s = (HERE/"screen.py").read_text()
    s = once(s,"MODES = "+s.split("MODES = ")[1].splitlines()[0],"MODES = "+repr(tuple(CASES.values())))
    s = once(s,"enumerate(MODES):","zip("+repr(tuple(CASES))+",MODES):")
    s = once(s,"{key_i* read_i}","{key_i* read_i load_key_i}")
    s = once(s,"(224,129,27,64) if mode in (4,5) else (128,129,27,32 if mode>=6 else 1)",
             "(224,130,27,64) if mode in (4,13) else (128,130,27,32 if mode in (6,15,19) else 1)")
    return s


def stage(results,out):
    screen.stage(results,out)
    (out/"design/d32.sv").write_text(rtl())
    (out/"held_run.py").write_text(runner())
    shutil.copyfile(HERE/"held.py",out/"held.py")
    job = read(out/"job.json")
    job.update(schema="C12-D32-parent-v1",modes=list(CASES.values()),cases=list(CASES),
               files={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob("*"))
                      if f.is_file() and f.name!="job.json"})
    save(out/"job.json",job)
    print("Updated for held and matched cases",CASES)


def verify(checkout,out):
    out.mkdir()
    screen.extract(checkout/RTL,out)
    (out/"controller.sv").write_text(controller(checkout/RTL))
    (out/"d32.sv").write_text(rtl())
    shutil.copyfile(HERE/"held_tb.sv",out/"held_tb.sv")
    files = ["d32.sv","reference.sv","controller.sv","held_tb.sv"]
    for cmd in (["verilator","--lint-only","--timing","--top-module","held_tb",*files],
                ["iverilog","-g2012","-s","held_tb","-o","test.vvp",*files],["vvp","test.vvp"]):
        with (out/(cmd[0]+".log")).open("w") as log:
            subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    require("PASS held" in (out/"vvp.log").read_text(),"Controller test")
    save(out/"verified.json",{name:sha(out/name) for name in files+["production.svh","vvp.log"]})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["stage","verify"])
    parser.add_argument("source",type=Path,help="Main E13 results to stage, checkout to verify")
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    (stage if args.action=="stage" else verify)(args.source,args.out)
