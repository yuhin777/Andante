"""Synthetic checks for ACT-B host bounds and launch-level bank counters."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from windows import JOIN, check_banks, definition


def fixture(path, arm, gap=0):
    mode, labels = {
        "U": ("resident", ["nativeA", "nativeB"]),
        "O": ("mixed", ["scanA", "mixed", "attendB"]),
    }[arm]
    host = [f"SERVICE {mode} core_ps=3333 slot_ps=5000 deadline_ticks=80000000"]
    markers = [f"format 1 {arm} full 3333 5000 80000000 975 4214"]
    joins, windows = {}, {}
    tick = 7
    for i, label in enumerate(labels):
        if i == 1:
            tick += gap
        run = tick + 4200
        done = run + 30 + i
        status = done + 5 + i
        for tag, t, extra in [
            ("host", tick, ""), ("clear", tick + 1, ""),
            ("preload", tick + 4, " 0"), ("preload", run - 2, " 4095"),
            ("run", run, ""), ("done", done, ""),
        ]:
            markers.append(f"{tag} {t + 4} {t} {label}{extra}")
        entry = dict.fromkeys(JOIN, 0)
        entry.update(start=tick, done=done, status_end=status, preload_bytes=32768,
                     l2_alloc=1, l2_fill=1, l2_install=1, l2_hit=i, read_bytes=64)
        joins[label] = entry
        host.append(f"JOIN {label} " + " ".join(map(str, entry.values())))
        windows[label] = dict(start=tick, launch_edge=tick + 2, first_run=run + 1,
                              done=done, last_run=done, status=status, samples=status - tick)
        tick = status
    requests = [dict(request=r, host_start=joins[a]["start"], main_start=joins[b]["start"],
                     done=joins[b]["done"], completion=joins[b]["status_end"])
                for r, a, b in zip("AB", labels[:2], labels[-2:], strict=True)]
    n = len(labels)
    common = dict(arm=arm, ticks=tick, measurement_edges=[4, tick + 4])
    ledger = dict(**common, core_ps=3333, slot_ps=5000, bytes_per_slot=64,
                  windows=windows, joins=joins, requests=requests)
    meta = dict(**common, run="full", launches=n, preload=n * 4096, cycles=tick + 4,
                ar=n, r=n, aw=0, w=0, b=0, qualified_bits=1, sha256="a" * 64)
    host.append(f"TOTAL {mode} {tick} 0.0")
    markers.append(f"end {tick + 4} {tick} {n} {n * 4096}")
    reference = dict(arm=arm, active_revision="b" * 40, input="c" * 64, service="d" * 64)
    (path / "reference.json").write_text(json.dumps(reference))
    (path / "ledger.json").write_text(json.dumps(ledger))
    (path / "result.json").write_text(json.dumps(meta))
    (path / "host.log").write_text("\n".join(host))
    (path / "markers.tsv").write_text("\n".join(markers))


class MarkerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_host_boundaries(self):
        for arm, label, ticks in [("U", "nativeB", 8479), ("O", "mixed", 12718)]:
            with self.subTest(arm=arm):
                fixture(self.path, arm)
                w = definition(self.path)
                self.assertEqual(w["label"], label)
                self.assertEqual((w["begin"], w["end"]), (4, ticks + 4))
                self.assertEqual((w["first"], w["limit"]), (4246, 8483))
                self.assertEqual(w["steps"], 4200 + 31 + 6)

    def test_reject_inconsistent_capture(self):
        for name, before, after in [
            ("markers.tsv", "full 3333", "full 3334"),
            ("markers.tsv", "host 4246", "host 4245"),
            ("markers.tsv", "mixed 4095", "mixed 4094"),
            ("markers.tsv", "end 12722", "end 12721"),
            ("host.log", "JOIN mixed 4242", "JOIN mixed 4243"),
            ("ledger.json", '"completion": 8479', '"completion": 8478'),
            ("result.json", '"r": 3', '"r": 2'),
        ]:
            with self.subTest(field=before):
                fixture(self.path, "O")
                file = self.path / name
                text = file.read_text()
                self.assertIn(before, text)
                file.write_text(text.replace(before, after))
                with self.assertRaises(ValueError):
                    definition(self.path)

    def test_contiguous_launches(self):
        # Individual launch evidence is consistent even if the host skipped a tick.
        for gap in (-1, 1):
            fixture(self.path, "U", gap=gap)
            with self.assertRaisesRegex(ValueError, "non-contiguous"):
                definition(self.path)

    def test_banks(self):
        fixture(self.path, "O")
        definition(self.path)
        events = self.path / "banks.tsv"
        for scope, words, reads, writes in [("pair", 12288, 6, 3), ("stage", 4096, 2, 1)]:
            iram = f"iram 9 {words} {64 * words} 0\n"
            tag = f"l2tag {reads} {writes} {49 * writes} 0\n"
            events.write_text(2 * iram + tag)
            check_banks(self.path, events, scope)
            for invalid in [iram + tag, 2 * iram + tag.replace(" 0\n", " 1\n")]:
                events.write_text(invalid)
                with self.assertRaises(ValueError):
                    check_banks(self.path, events, scope)


if __name__ == "__main__":
    unittest.main()
