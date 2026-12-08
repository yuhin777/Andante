"""Source-level work checks. No target timing inputs or device required."""
from dataclasses import replace
import gzip
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import extract_grids as eg

from hardware import default
from schema import Unsupported, Workload
import software as sw


def amount(graph, field):
    return sum(n.stats.get(field, 0) for n in graph)


def traffic(graph, tag, write=False):
    return sum(t.size for n in graph for t in n.traffic if t.tag == tag and t.write == write)


class SoftwareTests(unittest.TestCase):
    def setUp(self):
        self.hw = default()
        self.w = Workload(1, 128, 128*1024, design="B0")

    def graph(self, **kw):
        return sw.build(replace(self.w, **kw), self.hw)

    def test_angle_transactions(self):
        graph = self.graph(batch=2)
        for name, width, heads in (("q_rope", 512, 64), ("index_rope",128,64), ("kv_rope",512,1)):
            node = next(n for n in graph if n.name == name)
            # Enumerate distinct scalar angle words per dynamic warp load.
            vec = width//128
            total = 0
            for warp in range(4):
                for j in range(0, vec, 2):
                    sectors = {((lane*vec + j) % 64)//2//8 for lane in range(warp*32, warp*32+32)}
                    total += 2*32*len(sectors)
            self.assertEqual(traffic([node], "angles_128"), 256*heads*total)

    def test_projection_and_update(self):
        g = self.graph(batch=2)
        n = 256
        macs = n*(4096*(1024 + 512 + 64 + 4*(128+512)) +
                  1024*64*(512+128) + 64*128*128) + n//4*128*128
        self.assertEqual(amount(g, "gemm_macs"), macs)
        self.assertEqual(amount(g, "padded_macs"), sum(
            x.work.get("bf16", 0)*2048 for x in g if x.stage == "prepare"))
        for tag, size in (("local_cache", n*584), ("compressed_cache", n//4*584),
                          ("qs", n*64*4), ("q_index", n*64*64), ("ks", n), ("k", n*16)):
            self.assertEqual(traffic(g, tag, True), size)
        self.assertEqual(traffic(g, "kv_previous"), 2*4*512*2*4)
        self.assertEqual(traffic(g, "key_previous"), 2*4*128*2*4)
        for prev, node in zip(g, g[1:]):
            self.assertEqual(node.deps, (prev.name,))
        for node in g:
            self.assertGreater(node.ctas, 0)
            self.assertLessEqual(node.threads*node.regs, self.hw["registers"])
            self.assertLessEqual(node.smem, self.hw["smem_block"])
            for t in node.traffic:
                self.assertTrue(0 < t.unique <= t.size, (node.name, t))

    def test_causal_pairs_alignment_and_class_masks(self):
        for length in (4096, 65536, 65540, 131072, 196608, 196612, 262148):
            g = self.graph(batch=3, length=length)
            useful = sum((length-128+j+1)//4 for j in range(128))*3
            lanes = sum(256*(((b*(length//4))%128 + (length-128+j+2)//4 + 127)//128)
                        for b in range(3) for j in range(0, 128, 2))
            self.assertEqual(amount(g, "visible_scores"), useful)
            self.assertEqual(amount(g, "resident_lanes")+amount(g, "scan_lanes"), lanes)
            self.assertEqual(amount(g, "k64_mma"), lanes+amount(g, "sample_lanes"))
            self.assertEqual(amount(g, "resident_rows")+amount(g, "scan_rows"), 384)
            self.assertEqual(traffic(g, "ids", True), 384*2048)
            self.assertEqual(traffic(g, "classes") > 0, length > 65536)
        g = self.graph(length=196612)
        self.assertEqual(amount(g, "scan_rows"), 2)  # only one row exceeds the cap
        self.assertEqual(amount(g, "resident_rows"), 126)
        self.assertEqual(amount(g, "sample_lanes"), 32*256)
        self.assertFalse(next(x for x in g if x.name == "resident_1").qk)
        self.assertTrue(next(x for x in g if x.name == "resident_3").qk)

    def test_sample_scatter_and_partial_chunk(self):
        g = self.graph(batch=2, rows=2112, length=524288)
        grids = {x.name: x for x in g}
        self.assertEqual(grids["tau_0"].ctas, 4097)
        self.assertTrue(grids["finalize_0"].launch)
        self.assertFalse(grids["tau_1"].launch)
        self.assertFalse(grids["finalize_1"].launch)
        self.assertTrue(grids["exact_1"].launch)
        self.assertEqual(amount(g, "fallback_rows"), 0)
        self.assertFalse(any("phase_" in x.name for x in g))
        self.assertEqual(traffic(g, "sample"), amount(g, "sample_lanes")*4)
        self.assertEqual(traffic(g, "sample", True), traffic(g, "sample"))
        # Independent enumeration of the evenly spaced 16-key sample.
        offsets = tuple(j*16 for j in range(0, 512*8, 16))
        self.assertEqual(sw._sample_offsets(512, 32), offsets)
        valid = sum(19 <= i+j < 65490 for i in offsets for j in range(16))
        self.assertEqual(sw._sample_valid(512, 32, 19, 65490), valid)

    def test_four_and_seven_pass_exact(self):
        g = self.graph(length=262144, fallback={0: 4, 1: 7}, candidates={0: 1, 1: 8200})
        self.assertEqual(amount(g, "fallback_rows"), 2)
        self.assertEqual(amount(g, "exact_lanes"), 11*65536)
        self.assertEqual(amount(g, "exact_valid"), 11*((262144-128)//4))
        # Three score digits for each row, plus three ID digits for the tie.
        self.assertEqual(amount(g, "exact_prefix_owners"), 9)
        self.assertEqual(amount(g, "exact_prefix_unique_sectors"), 9*256)
        self.assertEqual(amount(g, "exact_prefix_references"), 9*2048)
        self.assertEqual(traffic(g, "hist"), 9*8192)
        self.assertEqual(traffic(g, "ids", True), 128*2048)
        self.assertEqual(sum(x.name.startswith("exact") and x.launch for x in g), 1)
        self.assertEqual([x.stats["exact_lanes"]//65536 for x in g if "phase_" in x.name],
                         [2, 2, 2, 1, 1, 1, 2])
        self.assertEqual(amount(g, "k64_mma"), sum(x.work.get("fp4", 0) for x in g))
        self.assertEqual(amount(g, "scan_candidates"), 126*1024 + 8201)
        self.assertEqual(sw._splits(128, 65536, 170), 63)
        for count in (512, 8192):
            self.assertEqual(amount(self.graph(length=262144, candidates={0: count}),
                                    "fallback_rows"), 0)

    def test_prefix_owner_credits(self):
        from selection import exact_prefix
        sectors, issued = set(), 0
        for warp in range(8):
            for digit in range(8):
                step = {(2047 - 8*(32*warp+lane) - digit)//8 for lane in range(32)}
                sectors.update(step)
                issued += len(step)
        for mlp in (32,126,256,512):
            h = dict(self.hw,mlp=mlp)
            count, references, first, second = exact_prefix(h)
            self.assertEqual((count,references),(len(sectors),issued))
            self.assertEqual(first,h["l2_latency"]*max(1,256/mlp))
            self.assertEqual(second,h["l2_latency"]*max(1,2048/mlp))
        g = self.graph(length=262144, fallback={0:4}, candidates={0:0})
        active = [x for x in g if x.stats.get("exact_prefix_owners")]
        self.assertEqual([x.name for x in active], ["exact_0_phase_"+str(i) for i in range(3)])

    def test_spill_selection(self):
        w = replace(self.w, design="P1", length=262144, fallback={0: 4})
        g = sw.select_spill(w, self.hw, ("published",))
        self.assertEqual(g[0].deps, ("published",))
        self.assertFalse(any(x.qk or x.work.get("fp4") for x in g))
        self.assertEqual(traffic(g, "spill"), 4*sum(amount(g, k+"_valid")
                                                   for k in ("scan", "sample", "exact")))
        self.assertEqual(traffic(g, "ids", True), 128*2048)

    def test_fusion_and_attention(self):
        b0, b1 = self.graph(), self.graph(design="B1")
        self.assertEqual(traffic(b0, "ids"), 2*traffic(b1, "ids"))
        self.assertEqual(traffic(b0, "count", True), traffic(b1, "count", True))
        self.assertEqual(len(b1), len(b0)-1)
        self.assertEqual(b0[-1].work, b1[-1].work)
        a = b0[-1]
        self.assertEqual((a.ctas, a.threads, a.smem), (256, 384, 97936))
        self.assertEqual(a.stats["attention_panels"], 2*128*(2+8))
        self.assertEqual(a.work["bf16"]*2048, 128*64*640*(512+64))
        self.assertEqual(a.work["fp8"]*4096, 128*64*640*448)
        self.assertEqual(traffic([a], "compressed_cache"), 2*128*512*(584+128))
        self.assertEqual(traffic([a], "lse", True), 128*64*4)
        self.assertEqual(traffic([a], "out", True), 128*64*512*2)

    def test_short_lists_and_locality(self):
        g = self.graph(length=132)
        self.assertEqual(amount(g, "compressed_entries"), sum(i//4 for i in range(5, 133)))
        self.assertEqual(amount(g, "local_entries"), sum(min(i, 128) for i in range(5, 133)))
        self.assertEqual(amount(g, "attention_panels"), 2*(60*2 + 68*3))
        self.assertEqual(amount(g, "resident_sweep_keys"), 0)
        self.assertGreater(amount(self.graph(), "unique_compressed"),
                           amount(self.graph(locality="linear"), "unique_compressed"))
        same = (tuple(range(512)),)*128
        self.assertEqual(amount(self.graph(addresses=same), "unique_compressed"), 512)
        both = same[:64] + (tuple(range(512, 1024)),)*64
        self.assertEqual(amount(self.graph(addresses=both), "unique_compressed"), 1024)

    def test_remap_and_persistent(self):
        w = replace(self.w, design="P3", panels=1)
        args = (w, self.hw, 0, 4, ("ready",), "slice.")
        ix = (0, 1, 120, 121)
        g = sw.consume(*args, "persistent", indices=ix, ctas=2)
        self.assertTrue(all(n.ctas == 2 and not n.launch and n.smem == 67584 for n in g))
        self.assertEqual(traffic(g, "compressed_cache"), 4*2*512*584)
        self.assertEqual(sum(t.unique for t in g[-1].traffic if t.tag == "local_cache"), 249*584)
        w2 = replace(w, panels=2)
        h = sw.consume(w2, *args[1:], "remap", indices=ix)
        self.assertEqual(h[0].name, "slice.row_order")
        self.assertEqual(h[-1].work["bf16"], g[-1].work["bf16"])
        self.assertEqual([t.offset for t in h[-1].traffic if t.tag == "out"], [0, 120*65536])
        with self.assertRaises(Unsupported):
            sw.consume(w2, *args[1:], "native", indices=ix)

    def test_launch_metadata_without_temporal_columns(self):
        # Synthetic CUTLASS kernels with a two-way parallel reduction of q_a
        # and a serial split for kv. The schema has no time columns.
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"meta.sqlite"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                  shortName, demangledName, gridX, gridY, gridZ, blockX, blockY, blockZ,
                  registersPerThread, staticSharedMemory, dynamicSharedMemory, localMemoryPerThread);
            """)

            def emit(kernel, symbol, x, z=1):
                ids = [db.execute("INSERT INTO StringIds(value) VALUES(?)", (value,)).lastrowid
                       for value in (kernel, symbol)]
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                           (*ids, x, 1, z, 128, 1, 1, 64, 0, 2048, 0))

            for name in eg.ORDER:
                if name in eg.VECTOR:
                    emit(eg.VECTOR[name], "", 128)
                    continue
                m, _, d = sw.gemm_shapes(128)[name]
                layout = "nn" if name.endswith("hadamard") else "tn"
                emit("Kernel2", f"cutlass_80_tensorop_s16816gemm_bf16_32x32_32x2_{layout}_align8",
                     (m//32)*(d//32), 2 if name in ("q_a", "kv") else 1)
                if name == "q_a":
                    emit("splitKreduce_kernel", "cublasLt::splitKreduce_kernel", 64)
            db.commit()
            db.close()
            packed = path.with_suffix(".sqlite.gz")
            packed.write_bytes(gzip.compress(path.read_bytes()))
            a = eg.extract(packed)
            self.assertEqual(a, eg.extract(path))
        g = self.graph(gemm=a)
        self.assertEqual(amount(g, "gemm_macs"), amount(self.graph(), "gemm_macs"))
        self.assertEqual((amount(g, "split_gemms"), amount(g, "captured_gemms")), (2, 9))
        self.assertEqual([x.name for x in g if x.name.endswith("_reduce")], ["q_a_reduce"])
        self.assertEqual(traffic(g, "gemm_partials", True), 128*1024*2*2)
        self.assertEqual(traffic(g, "gemm_partials"), traffic(g, "gemm_partials", True))
        self.assertEqual(traffic(g, "kv_raw", True), 128*512*2*2)
        fills = self.graph(gemm=dict(a, kv=dict(a["kv"], zero_bytes=4*a["kv"]["gx"])))
        self.assertEqual([i.name for i in fills if i.engine=="control"], ["kv_zero"])
        for bad in (dict(zero_bytes=8), dict(duration=1), dict(gz=0), dict(rows=64), dict(regs=True),
                    dict(gx=1), dict(reduce_ctas=0)):
            with self.assertRaises(Unsupported):
                self.graph(gemm=dict(a, q_a=dict(a["q_a"], **bad)))

    def test_fail_closed(self):
        cases = [dict(rows=64), dict(rows=127), dict(length=128), dict(batch=True),
                 dict(locality="unknown"), dict(design="P3"), dict(panels=1),
                 dict(fallback={0: 4}), dict(candidates={0: 100}), dict(addresses=()),
                 dict(addresses=((0,)*512,)*128), dict(addresses=(tuple(range(512)),)*127)]
        for kw in cases:
            with self.subTest(kw=kw), self.assertRaises(Unsupported):
                self.graph(**kw)
        for kw in (dict(fallback={128: 4}), dict(fallback={1: 3}), dict(candidates={0: -1}),
                   dict(candidates={1: 511}), dict(fallback={1: 4}, candidates={1: 512})):
            with self.subTest(kw=kw), self.assertRaises(Unsupported):
                self.graph(length=262144, **kw)

    def test_spill_sector_pitch(self):
        import indexer
        w = Workload(1, 8, 32, design="P1")
        graph = indexer.build(w, self.hw)
        streams = [t for node in graph for t in node.traffic if t.tag == "spill"]
        for write in (False, True):
            sectors = [i for t in streams if t.write == write
                       for i in range(t.offset//32, (t.offset+t.size+31)//32)]
            self.assertEqual(sorted(sectors), list(range(8)))


if __name__ == "__main__":
    unittest.main()
