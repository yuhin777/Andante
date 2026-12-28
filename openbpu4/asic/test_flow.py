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
        self.assertEqual((dest / "files.f").read_text().splitlines(), ["+incdir+bound", *build["sources"]])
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
        self.assertEqual(sum(folded["banks"].values()), 129)
        for build in (native, folded):
            self.assertEqual(build["banks"]["l2tag"], 1)
            self.assertEqual(build["banks"]["l2"], 4)
        self.assertEqual(dict(native["parameters"], ENABLE_FOLD=1), folded["parameters"])
        self.assertEqual(set(folded["banks"]), set(memory.specs()))
        self.assertEqual(folded["banks"], {role: n if role in native["banks"] else 2*n
                                           for role, n, *_ in flow.shapes()})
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
        with self.assertRaises(ValueError):
            flow.profile("tensor", "shared")
        for arm, share in flow.ARMS.items():
            profile = flow.profile("tensor", arm)
            self.assertEqual(profile["parameters"]["SHARE_FP4"], share)
            self.assertEqual(profile["banks"], {"tmem": 16})
        for target, name, count in (("slice", "cim_d32", 1), ("k64", "cim_k64", 2)):
            profile = flow.profile(target, "andante")
            self.assertEqual(profile["top"], "openbpu4_" + name)
            self.assertEqual(profile["banks"], {"query": count})

    def test_private_banks(self):
        banks = flow.profile("engine", "andante")["banks"]
        specs = memory.specs()
        self.assertEqual(sum(banks.values()), 9)
        self.assertEqual(banks["heap"], 2)
        spec = specs["heap"]
        self.assertEqual((spec["words"], spec["width"], spec["ports"], spec["mask_bits"]),
                         (1024, 104, "1RW", 52))
        self.assertEqual((spec["mat_rows"], spec["mat_cols"]), (256, 104))
        bits = sum(n * specs[k]["words"] * specs[k]["width"] for k, n in banks.items())
        self.assertEqual(bits, 38016 * 8)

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
        self.assertIn(".re(!meta_wr && meta_rd)", score)
        self.assertIn("if (live_o) ks_q <= key_scale_q[issue_key[0]];", score)
        self.assertIn("high_qs_q <= {high_qs_q[3:0],meta_q[31:16]};", score)
        self.assertIn("high_ks_q <= {key_scale_q[1][31:16],key_scale_q[0][31:16]};", score)
        self.assertNotIn("metadata[", score)
        cim = changes["openbpu4_cim_d32"]
        self.assertIn(".WORDS(128), .WIDTH(128)) query_ram", cim)
        self.assertIn("if (load_key_i) key_q <= key_i;", cim)
        self.assertIn("if (load_key_i) key_odd_q <= key_odd_i;", cim)
        self.assertIn("quad_q[i] <=", cim)
        self.assertIn(".re(!write_i && read_i)", cim)
        self.assertNotIn("rows[addr_i]", cim)
        fetch = changes["openbpu4_stream_fetch"]
        self.assertIn("wire wr = k_commit && k_slot == s;", fetch)
        self.assertIn(".re(!wr && key_rd_i && group_i[0] == s), .ra(key_line_i), .rd(read_q[s])", fetch)
        self.assertIn(".we(wr), .wa(k_line), .wd(rsp_i.data)", fetch)
        self.assertNotIn("lines[", fetch)
        heap = changes["openbpu4_heap"]
        self.assertIn(".WORDS(1024), .WIDTH(104)) ram", heap)
        self.assertIn(".re(read), .ra(addr), .rd(data_o[b])", heap)
        self.assertIn(".we(|write), .wa(addr), .wd({2{data}}), .mask(write)", heap)
        self.assertNotIn("mem[", heap)
        for level in ("l1d", "l2"):
            bank = changes[f"openbpu4_{level}_cache"]
            self.assertIn(".ra(data_addr)", bank)
            self.assertIn(".wa(data_addr)", bank)
        l2 = changes["openbpu4_l2_cache"]
        self.assertIn(".WORDS(Sets), .WIDTH(196)) tags", l2)
        self.assertIn(".re(tag_re), .we(tag_we_any), .ra(tag_addr), .wa(tag_addr)", l2)
        self.assertIn(".wd(tag_wdata), .mask(tag_mask), .rd(tag_data_q)", l2)
        self.assertNotIn("tag_mem[", l2)
        original = folder / "core/openbpu4_l2_cache.sv"
        modified = self.folder / original.name
        modified.write_text(original.read_text().replace("if (tag_mask[w])", "if (!tag_mask[w])"))
        with self.assertRaisesRegex(ValueError, "Changed synchronous Tag contract"):
            flow.overlay(modified)
        for name, before, after in (("folded/openbpu4_cim_d32", "if (write_i) rows", "if (!write_i) rows"),
                                    ("streaming/openbpu4_stream_fetch", "lines[k_line]", "lines[line_q]"),
                                    ("streaming/openbpu4_heap", "if (write[0])", "if (write[1])")):
            original = folder / f"{name}.sv"
            modified = self.folder / original.name
            modified.write_text(original.read_text().replace(before, after))
            with self.assertRaisesRegex(ValueError, "SRAM contract"):
                flow.overlay(modified)

    def test_cluster_macro_paths_and_prices(self):
        # Mimic read_slang's unique per-instance hierarchy for the three bank types.
        # Other banks only need a unique name for the inventory check.
        def location(role, i):
            if role == "l2tag":
                return "u_l2_cache", "tags"
            if role in ("heap", "query"):
                core = i // (2 if role == "heap" else 4)
                engine = (f"gen_core[{core}].core", "u_async_subsystem_top", "gen_fold.engine")
                if role == "heap":
                    return (*engine, "selector", "heap", f"g_bank[{i%2}].ram")
                return (*engine, "scorer", f"g_lane[{i//2%2}].unit", f"g_slice[{i%2}].slice", "query_ram")
            return (f"{role}_{i}",)

        model = self.catalog()
        for role, weight in (("l2tag", 2), ("query", 3), ("heap", 5)):
            model["costs"][role]["nominal"]["area_um2"] = weight
        for arm, bits in (("native", 4032512), ("andante", 4640768)):
            profile = dict(flow.profile("cluster", arm), case="nominal", period_ps=3333)
            counts = dict(iram=2, smem=64, tmem=32, l1d=8, l2=4, l2tag=1)
            if arm == "andante":
                counts.update(query=8, metadata=2, key=4, heap=4)
            top = profile["top"]
            modules = {top: dict(area=1, num_cells_by_type={"DFF": 1})}
            leaves = {"DFF": 1}
            expected = []
            for role, count in counts.items():
                leaf = "OB4RAM_" + role
                leaves[leaf] = count
                for i in range(count):
                    parts = location(role, i)
                    parent = path = top
                    for j, part in enumerate(parts):
                        path += "." + part
                        kind = "ob4_logical_bank" if j == len(parts)-1 else "scope"
                        child = kind + "$" + path
                        modules[parent]["num_cells_by_type"][child] = 1
                        modules.setdefault(child, dict(num_cells_by_type={}))
                        parent = child
                    modules[parent]["num_cells_by_type"][leaf] = 1
                    expected.append("{" + "/".join(parts) + "/g_" + role + ".u_mem}")
            design = dict(area=1, num_cells=sum(leaves.values()), num_cells_by_type=leaves)
            with patch.object(flow, "OUT", self.folder), patch("flow.shutil.copyfile"), \
                    patch.object(Path, "read_text", return_value=json.dumps(model)):
                result = flow.summarize(dict(design=design, modules=modules), {"area_um2": {"DFF": 1}}, profile)
            self.assertEqual(result["banks"], counts)
            self.assertEqual(result["logical_bits"], bits)
            self.assertEqual(result["bank_um2"], 110 + 2 + (8*3 + 4*5 + 6 if arm == "andante" else 0))
            self.assertEqual(result["bank_leakage_uw"], sum(counts.values()))
            paths = (self.folder / "banks.tcl").read_text()
            self.assertEqual(paths.count(".u_mem}"), len(expected))
            for path in expected:
                self.assertIn(path, paths)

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
        ports = (self.folder / "ports.svh").read_text()
        self.assertIn("WORDS == 512 && WIDTH == 196) begin : g_l2tag", ports)
        self.assertEqual(dict(flow.ports(512, 196, False)),
                         dict(clk=1, re=1, we=1, addr=9, wd=196, mask=4, rd=196))
        self.assertIn("WORDS == 128 && WIDTH == 128) begin : g_query", ports)
        self.assertIn("WORDS == 1024 && WIDTH == 104) begin : g_heap", ports)
        self.assertEqual(dict(flow.ports(1024, 104, False)),
                         dict(clk=1, re=1, we=1, addr=10, wd=104, mask=2, rd=104))
        self.assertEqual(view.count("hold_rising"), view.count("setup_rising"))

    def test_bank_energy(self):
        accesses = dict(reads=1, writes=1, concurrent_rw=0, written_bits=32, same_row_rw=0,
                        max_reads_per_tick=1, max_writes_per_tick=1)
        price = dict(self.catalog()["costs"]["metadata"]["nominal"],
                     read_pj=4, write_fixed_pj=1, write_per_bit_pj=0.25, leakage_uw=5)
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
        price = dict(self.catalog()["costs"]["l2tag"]["nominal"],
                     read_pj=2, write_fixed_pj=1, write_per_bit_pj=0.25, leakage_uw=5)
        events = dict(reads=1, writes=1, concurrent_rw=0, written_bits=49, same_row_rw=0,
                      max_reads_per_tick=1, max_writes_per_tick=1)
        self.assertEqual(memory.energy_pj(spec, price, events, 2, 2000), dict(read=2, write=13.25, standby=0.02))
        for bad in (0, 48, 98, 196):
            with self.assertRaises(ValueError):
                memory.energy_pj(spec, price, dict(events, written_bits=bad), 2, 2000)

    @staticmethod
    def catalog():
        specs = memory.specs()
        cases = ("low", "nominal", "high")
        prices = {}
        for name, s in specs.items():
            rows = s["mat_rows"]
            installed = (s["words"] + rows - 1) // rows * rows * s["width"]
            prices[name] = {case: dict(words=s["words"], width=s["width"], installed_bits=installed,
                                       mask_grain=s["mask_bits"], dual=s["ports"] == "1R1W",
                                       read_ps=2, write_ps=3, read_pj=1,
                                       write_pj=1, area_um2=1, leakage_uw=1) for case in cases}
        return dict(mode="bank-model", commit=memory.MODEL, adapter=memory.ADAPTER,
                    specs=specs, costs=prices, cases=cases)

    def test_catalog_geometry(self):
        model = self.catalog()
        memory.validate(model)
        with self.assertRaisesRegex(ValueError, "Regenerate"):
            memory.validate(dict(model, adapter={}))
        for role in ("l2tag", "heap"):
            broken = self.catalog()
            del broken["specs"][role], broken["costs"][role]
            with self.assertRaisesRegex(ValueError, "Regenerate"):
                memory.validate(broken)
        model["costs"]["heap"]["nominal"]["mask_grain"] = 8
        with self.assertRaisesRegex(ValueError, "Price geometry"):
            memory.validate(model)

    def test_heap_energy(self):
        events = dict(reads=1, writes=2, concurrent_rw=0, written_bits=156, same_row_rw=0,
                      max_reads_per_tick=1, max_writes_per_tick=1)
        price = dict(self.catalog()["costs"]["heap"]["nominal"],
                     read_pj=2, write_fixed_pj=1, write_per_bit_pj=0.25, leakage_uw=5)
        spec = memory.specs()["heap"]
        self.assertEqual(memory.energy_pj(spec, price, events, 3, 2000),
                         dict(read=2, write=41, standby=0.03))
        with self.assertRaisesRegex(ValueError, "Price geometry"):
            memory.energy_pj(spec, dict(price, width=102), events, 3, 2000)
        for bits in (52, 128, 155, 260):
            with self.assertRaises(ValueError):
                memory.energy_pj(spec, price, dict(events, written_bits=bits), 3, 2000)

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
