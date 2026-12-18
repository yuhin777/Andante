"""Host-side contract checks. No external tools, pricing results or graph files required."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import flow
import graph
import memory
import receivers
from technology import digest


class Flow(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_source_export(self):
        root = self.folder / "export"
        dest = self.folder / "job"
        shutil.copytree(flow.ROOT / "openbpu4/rtl", root / "openbpu4/rtl")
        tools = root / "openbpu4/tools"
        tools.mkdir()
        for name in ("prepare-fpu.sh", "vortex-fpu.patch"):
            shutil.copyfile(flow.ROOT / "openbpu4/tools" / name, tools / name)
        fpu = self.folder / "prepared.sv"
        fpu.write_text("// Prebuilt FPU fixture for staging only.\n")
        with patch("subprocess.run", side_effect=AssertionError("unexpected tool invocation")):
            flow.stage(dest, "barrier", "shared", fpu, None, "nominal", 3333, True, digest(fpu), root)
        build = json.loads((dest / "build.json").read_text())
        inputs = json.loads((dest / "inputs.json").read_text())
        self.assertIsNone(build["head"])
        manifest = root / "openbpu4/rtl/files.f"
        self.assertEqual(build["filelist_sha256"], digest(manifest))
        for name in manifest.read_text().splitlines():
            src = root / name
            if src.stem in flow.SOURCES:
                record = build["overlays"][src.stem]
                self.assertEqual(record["original"], digest(src))
                self.assertEqual(record["bound"], inputs["bound/" + src.name])
            else:
                self.assertEqual(inputs[name], digest(src))

    def test_git_unavailable(self):
        (self.folder / ".git").mkdir()
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            self.assertIsNone(flow.source_head(self.folder))

    def test_profiles(self):
        native, folded = [flow.profile("cluster", a) for a in flow.ARMS]
        self.assertEqual(sum(native["banks"].values()), 111)
        self.assertEqual(sum(folded["banks"].values()), 143)
        for build in (native, folded):
            self.assertEqual(build["banks"]["l2tag"], 1)
            self.assertEqual(build["banks"]["l2"], 4)
        self.assertEqual(dict(native["parameters"], ENABLE_FOLD=1), folded["parameters"])
        self.assertEqual(set(folded["banks"]), set(memory.specs()))
        for d in native, folded:
            script = flow.mapping(dict(d, sources=["top.sv"]))
            self.assertIn("-G ATTENTION_ONLY=1", script)
            self.assertIn("abc -fast", script)
        for arm in flow.ARMS:
            params = flow.profile("l2", arm)["parameters"]
            self.assertEqual(params["NUM_CORES"], 2)
            self.assertEqual(params["SHARE_LOOKUPS"], 1)
            self.assertEqual(params["ENABLE_FOLD"], flow.ARMS[arm])
        with self.assertRaises(ValueError):
            flow.profile("slice", "native")

    def test_constraints(self):
        lines = (flow.HERE / "constraints.tcl").read_text().splitlines()
        commands = [x for x in lines if x.startswith(("create_clock ", "set_"))]
        self.assertEqual(commands, [
            "create_clock -name core -period $::env(PERIOD_PS) $clock_pin",
            "set_clock_transition 20 [get_clocks core]",
            "set_input_delay -max 100 -clock core $incoming",
            "set_input_delay -min 0 -clock core $incoming",
            "set_input_transition 20 $incoming",
            "set_output_delay -max 100 -clock core $outgoing",
            "set_output_delay -min 0 -clock core $outgoing",
            "set_load 3.898 $outgoing",
            "set_clock_uncertainty -setup 50 [get_clocks core]",
        ])
        self.assertIn("set incoming [all_inputs -no_clock]", lines)
        self.assertIn("set outgoing [all_outputs]", lines)
        self.assertIn("source constraints.tcl", (flow.HERE / "read.tcl").read_text())
        for stage in ("timing", "physical", "power"):
            self.assertIn("source read.tcl", (flow.HERE / f"{stage}.tcl").read_text())

    def test_ddr_coverage(self):
        report = self.folder / "ddr.rpt"
        paths = [f"Startpoint: ddr_bytes_i[{i}] (input port clocked by core)\n"
                 f"Endpoint: gen_core[{core}].core/reg{i}\n  0.0 slack (MET)\n"
                 for i in range(64) for core in range(2)]
        report.write_text("".join(paths))
        self.assertEqual(len(flow.ddr_coverage(report)), 128)
        for broken in (paths[1:], paths[2:], paths + paths[:1], paths[:-1] + ["Startpoint: ddr_bytes_i[63] "]):
            report.write_text("".join(broken))
            with self.assertRaisesRegex(ValueError, "Incomplete DDR"):
                flow.ddr_coverage(report)

    def test_binding(self):
        folder = flow.ROOT / "openbpu4/rtl"
        changes = {}
        for name in (folder / "files.f").read_text().splitlines():
            path = flow.ROOT / name
            if path.stem in flow.SOURCES:
                changes[path.stem] = flow.overlay(path)
        self.assertEqual(set(changes), set(flow.SOURCES))
        score = changes["openbpu4_fold_score"]
        self.assertIn("if (load_key_i) key_q <= key_i;", score)
        self.assertIn("quad_q[i] <=", score)
        self.assertIn(".re(!write_i && read_i)", score)
        self.assertNotIn("rows[addr_i]", score)
        for level in ("l1d", "l2"):
            bank = changes[f"openbpu4_{level}_cache"]
            self.assertIn(".ra(data_addr)", bank)
            self.assertIn(".wa(data_addr)", bank)
        original = folder / "folded/openbpu4_fold_score.sv"
        modified = self.folder / original.name
        modified.write_text(original.read_text().replace("if (write_i) rows", "if (!write_i) rows"))
        with self.assertRaisesRegex(ValueError, "SRAM contract"):
            flow.overlay(modified)

    def test_liberty(self):
        flow.declarations(self.folder)
        names = memory.specs()
        view = "\n".join(flow.view(dict.fromkeys(names, 123), 50, 1, 20))
        self.assertEqual(view.count("cell (OB4RAM_"), len(names))
        self.assertEqual(view.count("timing_type : rising_edge"), len(names))
        self.assertIn('time_unit : "1ps"', view)
        self.assertIn('capacitive_load_unit (1, ff)', view)
        for role in names:
            self.assertIn("OB4RAM_" + role, (self.folder / "macros.v").read_text())
        self.assertEqual(view.count("hold_rising"), view.count("setup_rising"))

    def test_bank_energy(self):
        accesses = dict(reads=1, writes=1, concurrent_rw=0, written_bits=32, same_row_rw=0,
                        max_reads_per_tick=1, max_writes_per_tick=1)
        price = dict(role="metadata", read_pj=4, write_fixed_pj=1, write_per_bit_pj=0.25,
                     leakage_uw=5)
        m = memory.specs()["metadata"]
        self.assertEqual(memory.energy_pj(m, price, accesses, 2, 2000),
                         dict(read=4, write=9, standby=0.02))
        with self.assertRaises(ValueError):
            memory.energy_pj(m, price, accesses, 1, 2000)
        with self.assertRaises(ValueError):
            memory.energy_pj(m, price, dict(accesses, written_bits=64), 2, 2000)

    def test_tag_mask(self):
        spec = memory.specs()["l2tag"]
        self.assertEqual((spec["words"], spec["width"], spec["mask_bits"], spec["ports"]),
                         (512, 196, 49, "1RW"))
        price = dict(role="l2tag", read_pj=2, write_fixed_pj=1, write_per_bit_pj=0.25, leakage_uw=5)
        events = dict(reads=1, writes=1, concurrent_rw=0, written_bits=49, same_row_rw=0,
                      max_reads_per_tick=1, max_writes_per_tick=1)
        self.assertEqual(memory.energy_pj(spec, price, events, 2, 2000), dict(read=2, write=13.25, standby=0.02))
        for bad in (0, 48, 98, 196):
            with self.assertRaises(ValueError):
                memory.energy_pj(spec, price, dict(events, written_bits=bad), 2, 2000)

    def test_catalog_compatibility(self):
        specs = memory.specs()
        cases = ("low", "nominal", "high")
        prices = {}
        for name, s in specs.items():
            rows = s["mat_rows"]
            installed = (s["words"] + rows - 1) // rows * rows * s["width"]
            prices[name] = {case: dict(installed_bits=installed, read_ps=2, write_ps=3, read_pj=1,
                                       write_pj=1, area_um2=1, leakage_uw=1) for case in cases}
        model = dict(mode="bank-model", commit=memory.MODEL, adapter=memory.ADAPTER,
                     specs=specs, costs=prices, cases=cases)
        memory.validate(model)
        del prices["l2tag"]
        with self.assertRaises(ValueError):
            memory.validate(model, allow_legacy=True)
        del specs["l2tag"]
        with self.assertRaises(ValueError):
            memory.validate(model)
        memory.validate(model, allow_legacy=True)
        del prices["l2"], specs["l2"]
        with self.assertRaises(ValueError):
            memory.validate(model, allow_legacy=True)

    def test_buffer_recovery(self):
        cell = graph.CELL.decode()
        roles = {graph.CELL: {b"A": b"input", b"Y": b"output"}}
        raw, local, final = (self.folder / name for name in ("src.v", "local.v", "final.v"))
        raw.write_text("module top(a, z);\n  input a;\n  input z;\n"
                       "  OB4RAM_fake ram (\n    .addr(z)\n  );\n" +
                       "".join(f"  {cell} {n}{i} (\n    .A({n}),\n    .Y()\n  );\n"
                               for n in ("a", "z") for i in range(17)) + "endmodule\n")
        first = graph.insert(raw, local, roles, 1.0, {}, 8, graph.CELL, b"Y")
        second = receivers.extend(local, final, roles, digest(local), 1.0)
        self.assertEqual(first["collapsed_sha256"], digest(raw))
        self.assertEqual(second["collapsed_sha256"], digest(local))
        self.assertEqual((first["buffers"], second["buffers"]), (3, 3))
        self.assertIn(".addr(z)", final.read_text())
        json.dumps([first, second], allow_nan=False)


if __name__ == "__main__":
    unittest.main()
