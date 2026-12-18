"""Exercise the restricted structural reader and the receiver census."""

from pathlib import Path
import csv, os, subprocess, tempfile
from check_event import DIMS as dims

here = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")
example = r"""
/* Two instantiations of the same forward-referenced module. */
module top(clk,e,d,y,k);
  input clk;
  input e;
  input [0:3] d;
  output [4:0] y;
  output k;
  wire ck;
  \stage.v1  left (.x({ d[0], d[2] }), .q(y[1:0]), .en(e), .clk(ck));
  \stage.v1  right (.x(d[2:3]), .q(y[3:2]), .en(e), .clk(ck));
  assign y[4] = 1'b0;
  assign k = d[1];
  assign ck = clk;
endmodule

module \stage.v1 (clk, x, en, q, unused);
  input clk;
  input [1:0] x;
  input en;
  output [1:0] q;
  output unused;
  wire [1:0] q;
  wire w;
  wire \z[2] ;
  wire [2:0] z;
  // Escaped and regular identifiers with superficially similar names.
  assign unused = 1'bx;
  assign z[2] = \z[2] ;
  AND fin (.B(en), .Y(q[1]), .A(q[0]));
  DFF fd (.D(w), .QN(q[0]), .CLK(clk));
  XOR mix (.Y(w),.A(x[1]),.B(z[2]));
  INV inv (.A(x[0]),.Y(\z[2] ));
endmodule
"""
lib = "AND Y 8 2 A B\nXOR Y 6 2 A B\nINV Y 1 1 A\nDFF QN DFF 2 D CLK\n"
unit_pins = "i e 1\ni d 4\no y 5\no k 1\n"


def main():
    def run(src, spec=unit_pins, library=lib, err=None):
        nonlocal runs
        runs += 1
        (tmp / "net.v").write_text(src)
        (tmp / "lib").write_text(library)
        (tmp / "pins").write_text(spec)
        p = subprocess.run(
            [exe, "net.v", "lib", "pins", banks, "top", "data"],
            cwd=tmp,
            text=True,
            capture_output=True,
        )
        if err:
            assert p.returncode != 0 and err in p.stderr, (err, p.stderr, p.stdout)
            return
        assert p.returncode == 0, p.stderr
        count = {
            k: int(v)
            for k, v in map(str.split, (tmp / "data.counts").read_text().splitlines())
        }
        return (tmp / "data").read_text().splitlines(), count

    runs = 0
    with tempfile.TemporaryDirectory(prefix="graph-test-") as wd:
        tmp = Path(wd)
        exe = tmp / "graph"
        sinks = tmp / "sinks"
        for program in (exe, sinks):
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O2",
                    here / (program.name + ".cpp"),
                    "-o",
                    program,
                ],
                check=True,
            )
        banks = tmp / "banks"
        banks.write_text("".join(f"{k} {d} {w}\n" for k, (d, w) in dims.items()))
        for order in ["D CLK", "CLK D"]:
            lines, count = run(example, library=lib.replace("D CLK", order))
            assert count == {"AND": 2, "XOR": 2, "DFF": 2, "INV": 2}
            assert lines == [
                "16 5 6 2 6 0",
                "4 5 6 7 3",
                "6 9 8 13 12 0",
                "10 9",
                "14 13",
                "8 8 2 9 3",
                "11 1 1 5",
                "10 6 2 7 11",
                "12 8 2 13 3",
                "15 1 1 4",
                "14 6 2 5 15",
            ], lines
        # Count receiving pins once, even when a top output aliases a drive bit.
        (tmp / "tc").write_text("".join(f"0 {int(i==1)*12}\n" for i in range(16)))
        args = [sinks, "net.v", "lib", "pins", banks, "top", "repeat", "tc", "12"]
        result = subprocess.run(
            args, cwd=tmp, check=True, capture_output=True, text=True
        )
        assert (tmp / "repeat").read_bytes() == (tmp / "data").read_bytes()
        tally = list(csv.DictReader(result.stdout.splitlines(), delimiter="\t"))

        def pins(kind, source):
            return sum(
                int(t["pins"])
                for t in tally
                if t["kind"] == kind and t["source"] == source
            )

        assert (
            pins("OUT", "PI") == 1
            and pins("OUT", "tie") == 1
            and pins("OUT", "digital") == 4
        )
        assert pins("STD", "CLK") == 2
        assert sum(int(t["tc"]) for t in tally) == 48
        (tmp / "tc").write_text("0 0\n")
        assert subprocess.run(args, cwd=tmp, capture_output=True).returncode != 0
        print(
            "nested names, two dynamic instances, pin order, reverse declarations, forward aliases, omitted outputs and topological order PASS"
        )
        # Include all three independent ra/wa forms.
        for role, (depth, width) in dims.items():
            aw = (depth - 1).bit_length()
            nmask = 4 if role == "l2tag" else (width + 7) // 8
            dual = role in ["smem", "tmem", "masks"]
            addr = ".ra(a),.wa(b)" if dual else ".addr(a)"
            src = f"""module top(clk,a,b,d,mask,q);
            input clk;
            input [{aw-1}:0] a;
            input [{aw-1}:0] b;
            input [{width-1}:0] d;
            input [{nmask-1}:0] mask;
            output [{width-1}:0] q;
            OB4RAM_{role} mem (.clk(clk),.we(1'b0),.re(1'b1),{addr},.mask(mask),.wd(d),.rd(q));
            endmodule"""
            spec = f"i a {aw}\ni b {aw}\ni d {width}\ni mask {nmask}\no q {width}\n"
            lines, count = run(src, spec)
            assert count == {"OB4RAM_" + role: 1}
            fields = lines[3].split()
            assert fields[0] == role
            a = list(range(3, 3 + aw))
            b = list(range(3 + aw, 3 + aw * 2))
            d = list(range(3 + aw * 2, 3 + aw * 2 + width))
            mask = list(range(d[-1] + 1, d[-1] + 1 + nmask))
            q = list(range(mask[-1] + 1, mask[-1] + 1 + width))
            assert (
                list(map(int, fields[1:]))
                == [depth, width, aw, 1, 0] + a + (b if dual else a) + mask + d + q
            )
            assert list(map(int, lines[1].split())) == mask + d + b + a
            assert list(map(int, lines[2].split())) == q
            # The two addresses encoded for 1RW must contribute one set
            # of receiver pins. Include all masks and exclude data outputs.
            nn = int(lines[0].split()[0])
            (tmp / "tc").write_text("0 0\n0 12\n" + "0 0\n" * (nn - 2))
            result = subprocess.run(
                args, cwd=tmp, check=True, capture_output=True, text=True
            )
            assert (tmp / "repeat").read_bytes() == (tmp / "data").read_bytes()
            rows = csv.DictReader(result.stdout.splitlines(), delimiter="\t")
            observed = {t["pin"]: int(t["pins"]) for t in rows if t["kind"] == "RAM"}
            address = {"ra": aw, "wa": aw} if dual else {"addr": aw}
            assert observed == dict(clk=1, re=1, we=1, mask=nmask, wd=width, **address)
            if role == "l2tag":
                run(
                    src.replace(".mask(mask)", ".mask(25'b" + "1" * 25 + ")"),
                    spec,
                    err="bad SRAM port mask",
                )
                run(
                    src.replace(".addr(a)", ".ra(a),.wa(b)"),
                    spec,
                    err="unexpected bank interface",
                )
                model = banks.read_text()
                banks.write_text(model.replace("l2tag 512 196", "l2tag 511 196"))
                run(src, spec, err="bad l2tag geometry")
                banks.write_text(model)
            run(src.replace(".clk(clk)", ".clk(1'b0)"), spec, err="unexpected clock")
            run(
                src.replace(".mask(mask)", ".mask(1'b0)"),
                spec,
                err="bad SRAM port mask",
            )
            run(
                src.replace(".rd(q)", f".rd({width}'b" + "0" * width + ")"),
                spec,
                err="invalid destination",
            )
        print("all SRAM shapes, receiver counts and rejection of malformed SRAMs PASS")
        cases = [
            ("AND fin", "BAD fin", "unsupported module"),
            ("AND fin", "AND mix", "duplicate instance"),
            (".B(en)", ".C(en)", "unknown pin"),
            (".B(en)", ".A(en)", "duplicate standard cell pin"),
            (".B(en), ", "", "incomplete standard cell"),
            (".B(en)", ".B(x)", "pin must be scalar"),
            (".B(en)", ".B(zz)", "unknown wire"),
            (".B(en)", ".B(clk)", "unexpected clock"),
            (".B(en)", ".B(z[0])", "orphan source"),
            (".B(en)", ".B(1'bX)", "X/Z source"),
            (".B(en)", ".B(1'bz)", "X/Z source"),
            (".B(en)", ".B(q[1])", "combinational cycle"),
            (".CLK(clk)", ".CLK(en)", "unexpected clock"),
            ("assign k = d[1];", "assign k = 1'bx;", "X/Z source"),
            (
                "assign k = d[1];",
                "assign k = 1'b0; assign k = d[1];",
                "multiple drivers",
            ),
            ("assign k = d[1];", "assign k = 1'd0;", "sized binary literal"),
            ("assign k = d[1];", "assign k = 2'b0;", "truncated binary literal"),
            ("assign k = d[1];", "assign k = d;", "assign width mismatch"),
            ("assign k = d[1];", "assign k = k;", "cyclic alias"),
            ("assign k = d[1];", "", "orphan source"),
            ("assign k = d[1];", "assign k = d[4];", "out of range"),
            (".x(d[2:3])", ".x(d[3:2])", "reversed part select"),
            (".x(d[2:3])", ".x(d[3])", "width mismatch"),
            (".x(d[2:3])", ".bogus(d[2:3])", "unknown child port"),
            (".x(d[2:3]), ", "", "missing child input"),
            ("input e;", "input e; input e;", "bad module port declaration"),
        ]
        for old, new, err in cases:
            assert old in example
            run(example.replace(old, new, 1), err=err)
        run(example, spec=unit_pins.replace("i e 1", "o e 1"), err="top pin mismatch")
        run(example, library=lib.replace("Y 8 2", "Y 16 2"), err="LUT overflow")
        run(example, library=lib.replace("DFF QN", "DFF Q"), err="DFF must expose")
        positive = 2 + len(dims)
        print(
            f"synthetic fixtures {runs} positive {positive} negative {runs-positive} PASS"
        )


if __name__ == "__main__":
    main()
