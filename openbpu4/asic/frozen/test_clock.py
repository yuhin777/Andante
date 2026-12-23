"""Structural regression tests for the common-clock cluster conversion."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clock
from clock import c2
from c2 import ks


SCOPE = ("openbpu4_cluster_top.gen_core[0].core.u_async_subsystem_top."
         "gen_fold.engine.scorer")
MODULE = "openbpu4_cim_d32$"+SCOPE+".g_lane[1].unit.g_slice[0].slice"
SCORER = "openbpu4_fold_score$"+SCOPE
NATIVE = b"// header\nmodule openbpu4_cluster_top (clk);\nendmodule\n"


def cell(kind, name, **pins):
    body = ",\n".join(f"    .{k}({v})" for k, v in pins.items())
    return f"  {kind} {name} (\n{body}\n  );\n"


def scorer(isolated):
    text = f"module \\{SCORER} (clk);\n"
    text += cell(ks.LOAD, "high", A="s", B="a", C="b", Y="x" if isolated else "hi")
    if isolated:
        text += cell("BUFx6f_ASAP7_75t_R", "__ob4_root_iso_0", A="x", Y="hi")
    text += cell(ks.BUF, "scale", A="hi", Y="scale_en")
    text += cell("child", "u0", load_key_i="lo")+cell("child", "u1", load_key_i="hi")
    return text+"endmodule\n"


def d32():
    return "".join((f"module \\{MODULE} (clk, key_sel_i, load_key_i);\n",
                    "  wire __ob4_fanout_n0;\n",
                    cell(ks.BUF, "__ob4_fanout_b0", A="key_sel_i", Y="__ob4_fanout_n0"),
                    cell(ks.BUF, "__ob4_fanout_b1", A="__ob4_fanout_n0", Y="selector"),
                    cell(ks.BUF, "__ob4_fanout_b2", A="load_key_i", Y="load"),
                    cell("DFFHQNx1_ASAP7_75t_R", "ff", D="d", CLK="clk", QN="q"),
                    "endmodule\n"))


def cluster():
    text = ""
    for core in range(2):
        block = scorer(bool(core))
        for lane in range(2):
            for index in range(2):
                block += d32().replace("lane[1]", f"lane[{lane}]").replace(
                    "slice[0]", f"slice[{index}]")
        text += block.replace("core[0]", f"core[{core}]")
    return NATIVE + text.encode()


class ClockConversion(unittest.TestCase):
    def test_common_load_and_isolation(self):
        for isolated in (True, False):
            text = scorer(isolated)
            tuned, edits = c2.select(text, SCORER)
            self.assertEqual(edits, [(SCORER, "high", ks.LOAD, ks.DRIVER)])
            self.assertEqual(c2.resize(tuned, edits, reverse=True), text)

    def test_private_branch(self):
        raw = d32()
        tuned, edits = c2.select(raw, MODULE)
        self.assertEqual([e[-1] for e in edits], [ks.ROOT, ks.LEAF])
        self.assertIn(ks.BUF+" __ob4_fanout_b2", tuned)
        self.assertEqual(c2.resize(tuned, edits, reverse=True), raw)
        with self.assertRaises(ValueError):
            c2.select(raw.replace(".D(d)", ".D(__ob4_fanout_n0)"), MODULE)

    def test_both_arms(self):
        for paired, raw in ((True, cluster()), (False, NATIVE)):
            sink = BytesIO()
            record = clock.convert(BytesIO(raw), paired, sink=sink)
            mapped = sink.getvalue()
            edits = record["changes"]
            self.assertEqual(record["parent_sha256"], sha256(raw).hexdigest())
            self.assertEqual(record["replay_sha256"], sha256(mapped).hexdigest())
            self.assertEqual(clock.convert(BytesIO(mapped), paired, reverse=edits), record)
            self.assertEqual(mapped.count(b".CLK(clk)"), raw.count(b".CLK(clk)"))
            self.assertNotIn(b"ICG", mapped)
            if paired:
                self.assertEqual(Counter(e[-1] for e in edits),
                                 {ks.ROOT:8, ks.LEAF:8, ks.DRIVER:2})
            else:
                self.assertEqual(edits, [])
                self.assertEqual(mapped, raw)

    def test_missing_duplicate_or_wrong_arm(self):
        raw = cluster()
        for data, paired in ((NATIVE, True), (raw, False), (raw+d32().encode(), True),
                             (raw.replace(d32().encode(), b"", 1), True)):
            with self.assertRaises(ValueError):
                clock.convert(BytesIO(data), paired, sink=BytesIO())

    def test_changed_clock_or_log(self):
        sink = BytesIO()
        record = clock.convert(BytesIO(cluster()), True, sink=sink)
        damaged = sink.getvalue().replace(b".CLK(clk)", b".CLK(other)", 1)
        ref = {"netlist_sha256":record["parent_sha256"]}
        for data, log in ((damaged, record), (sink.getvalue(), dict(record, changes=[]))):
            with patch.object(clock, "design", return_value=(ref, {}, True)), \
                    patch.object(clock, "read", return_value=log), \
                    patch.object(clock.gzip, "open", return_value=BytesIO(data)):
                with self.assertRaises(ValueError):
                    clock.check(Path("."), Path("."))

    def test_module_boundaries(self):
        raw = b"// header\n"+b"x"*((4 << 20)-12)+b"\nendmodule\n"+cluster()+b"\n"
        self.assertEqual(b"".join(clock.fragments(BytesIO(raw))), raw)

    def test_actb_counts(self):
        areas = {ks.LOAD:2, ks.DRIVER:3, ks.BUF:4, ks.ROOT:1, ks.LEAF:1}
        top = dict(own_um2=0, subtree_um2=4)
        block = dict(own_um2=4, subtree_um2=4)
        parent = dict(buffers=3, buffers_um2=12, bank_um2=0, repair_cells={}, combined_um2=16,
                      logic=dict(area_um2=4, cell_counts={ks.LOAD:2},
                                 hierarchy={c2.TOP:top, SCORER:block}))
        edits = [(SCORER, "drive", ks.LOAD, ks.DRIVER), (MODULE, "s0", ks.BUF, ks.ROOT),
                 (MODULE, "s1", ks.BUF, ks.LEAF)]
        result = c2.bill(parent, {"area_um2":areas}, edits, "test")
        counts = Counter(result["logic"]["cell_counts"])
        counts[ks.BUF] += result["buffers"]
        counts.update(result["repair_cells"])
        self.assertEqual(counts, {kind:1 for kind in areas})
        self.assertEqual(result["combined_um2"], 11)
        self.assertEqual(result["logic"]["hierarchy"][c2.TOP]["subtree_um2"], 5)
        self.assertEqual(parent["logic"]["cell_counts"], {ks.LOAD:2})


if __name__ == "__main__":
    unittest.main()
