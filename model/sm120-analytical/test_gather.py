"""Untimed checks for sparse sector identity, wave scheduling and replacement."""
from collections import Counter, OrderedDict
from random import Random
import unittest

import engine
from gather import PhysicalGather, SectorCache
from hardware import default
from schema import Node, Unsupported, Workload
import software


def gather(rows, persistent=False, tile=2, indices=None):
    if indices is None:
        indices = tuple(range(len(rows)))
    slots = [slot for r in indices for slot in rows[r]]
    return PhysicalGather(rows, indices, persistent, len(slots), len(set(slots)), tile, len(rows))


class GatherTests(unittest.TestCase):
    def test_native_pair_and_split(self):
        g = gather(((0, 1, 2, 3),))
        c = SectorCache(4096)
        pair = g.access(c, 0, 2, 2)
        # Four 18-sector payloads, one footer sector. Both readers reload RoPE.
        self.assertEqual((pair["misses"], pair["merges"], pair["hits"]), (73, 73, 32))
        self.assertEqual(pair["gather_scale_reads"], 2)
        self.assertEqual(c.used, 73)
        split = SectorCache(4096)
        a, b = (g.access(split, i, i+1, 2) for i in range(2))
        self.assertEqual(a["reads"] + b["reads"], pair["reads"])
        self.assertEqual((a["misses"], b["misses"], b["merges"]), (73, 0, 0))
        self.assertEqual(b["hits"], 89)

    def test_scale_warp_and_panel_boundaries(self):
        # The same physical footer word appears in both warps and both panels.
        row = (0, *range(64, 95), 1, *range(128, 159), 2)
        stats = gather((row,)).access(SectorCache(1 << 20), 0, 1, 2)
        self.assertEqual(stats["gather_scale_reads"], 9 + 9 + 1)
        self.assertEqual(stats["scattered"], 3)
        self.assertEqual(stats["scattered_misses"], 1)
        self.assertEqual(stats["merges"], 1)
        self.assertEqual(stats["misses"], 65*18 + 17)
        self.assertEqual(stats["hits"], 65*4 + 1)
        # Neighboring footer sectors in different aligned lines stay separate.
        for pair, expected in (((0, 4), 0), ((12, 16), 2), ((0, 8), 2)):
            got = gather((pair,)).access(SectorCache(4096), 0, 1, 2)
            self.assertEqual(got["scattered"], expected)
            self.assertEqual(got["scattered_misses"], expected)

    def test_page_permutation_and_reuse_distance(self):
        def native(slots):
            g = gather(tuple((s,) for s in slots))
            cache = SectorCache(19*32)
            return sum((g.access(cache, i, i+2, 8) for i in range(0, 8, 2)), Counter())

        clustered = native((0, 0, 64, 128))
        delayed = native((0, 64, 0, 128))
        self.assertEqual(clustered["misses"], 3*19)
        self.assertEqual(delayed["misses"], 4*19)
        self.assertEqual(clustered["reads"], delayed["reads"])

        def reordered(slots):
            return gather((slots,)).access(SectorCache(4096), 0, 2, 2)

        linear, permuted = reordered((0, 64, 128)), reordered((0, 128, 64))
        for key in ("reads", "misses", "merges", "hits", "scattered"):
            self.assertEqual(linear[key], permuted[key])
        self.assertEqual(linear["gather_page_jumps"], 0)
        self.assertEqual(permuted["gather_page_jumps"], 2)
        self.assertEqual(permuted["gather_page_distance"], 6)

    def test_persistent_tail_and_remap(self):
        rows = ((0,), (64,), (0,))
        p = gather(rows, persistent=True, indices=(2, 0, 1))
        c = SectorCache(4096)
        stats = p.access(c, 0, 2, 2)
        self.assertEqual((stats["misses"], stats["merges"], stats["hits"]), (38, 19, 57))
        self.assertEqual(stats["gather_rope_rereads"], 0)
        self.assertEqual(p.size, 6*584)
        with self.assertRaises(Unsupported):
            p.access(c, 0, 1, 1)
        # Native enumeration follows the supplied order, including an odd cut.
        g = gather(rows, indices=(1, 0, 2))
        stats = g.access(SectorCache(4096), 1, 4, 6)
        self.assertEqual((stats["misses"], stats["merges"]), (38, 19))

    def test_shared_budget_against_explicit_sectors(self):
        # Independent per-sector LRU with actual DSV4 page offsets. Sample
        # all concurrent readers before inserting their union in issue order.
        rng = Random(713)
        for capacity in (0, 1, 18, 45, 94, 211):
            c = SectorCache(capacity*32)
            lru = OrderedDict()

            def read(requests):
                cold = [key for key in requests if key not in lru]
                for key in requests:
                    lru[key] = None
                    lru.move_to_end(key)
                while len(lru) > capacity:
                    lru.popitem(last=False)
                return len(cold), sum(requests[key]-1 for key in cold)

            for _ in range(50):
                start = rng.randrange(20)
                n = rng.randrange(1, 8)
                cold, _ = read(dict.fromkeys(range(start, start+n), 1))
                self.assertEqual(c.touch("dense", start, start+n), n-cold)
                slots = Counter(rng.choices((0, 1, 4, 63, 64, 66, 127), k=6))
                words = Counter(i//4 for i in slots.elements())
                for xv in (False, True):
                    requests = {}
                    if not xv:
                        for word, count in words.items():
                            page, within = divmod(word, 16)
                            requests["kv", 1168*page + 1152 + within] = count
                    for begin, end in ([(14, 18)] if xv else [(0, 14), (14, 18)]):
                        for slot, count in slots.items():
                            page, within = divmod(slot, 64)
                            for sector in range(begin, end):
                                requests["kv", 1168*page + 18*within + sector] = count
                    expected = read(requests)
                    self.assertEqual(c.panel(slots, words, (), xv=xv)[:2], expected)
                    self.assertEqual(c.used, len(lru))

    def test_engine_and_consumer(self):
        h = dict(default(), sms=1)
        w = Workload(1, 4, 4096, addresses=(tuple(range(512)),)*4)
        a = software.consume(w, h, 0, 4, (), "", "native")[-1]
        stream, = (t for t in a.traffic if t.tag == "compressed_cache")
        self.assertIsInstance(stream, PhysicalGather)
        self.assertIs(engine.Cache, SectorCache)
        result = engine.run([Node("a", "attention", ctas=8, threads=384, regs=168,
                                  traffic=(stream,))], h)
        stats = result["stats"]
        self.assertEqual(result["timeline"]["a"]["waves"], 8)
        self.assertEqual(stats["misses"], 512*18 + 128)
        self.assertEqual(stats["merges"], 0)
        self.assertEqual(stats["reads"], 8*(512*22 + 128))
        self.assertEqual(stats["reads"], stats["gather_reads"])
        self.assertEqual(stats["reads"], stats["misses"] + stats["hits"])
