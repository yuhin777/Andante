"""CPU-only pressure accounting, interval and NCU parser checks."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pressure
from pressure_ncu import METRICS, parse_range


class TestPressure(unittest.TestCase):
    def test_reversal_roster_and_causal_byte_counts(self):
        self.assertEqual(len(pressure.SHAPES), 8)
        self.assertNotIn(("ernie", 524288), pressure.SHAPES)
        for name, n in pressure.SHAPES:
            for q in (128, 1024):
                record = pressure.accounting(name, n, q)
                h = n - 128 * (name == "ernie")
                ends = [max(range(start, start + 4)) for start in range(h - q + 1, h + 1, 4)]
                self.assertEqual(record["group_ends"], ends)
                self.assertEqual(record["scan_payload_bytes"], 68 * sum(ends))
                self.assertEqual(record["scan_logical_read_sectors"],
                                 sum((64 * e + 31) // 32 + (4 * e + 31) // 32 for e in ends))
                self.assertEqual(record["full_16_key_block_bytes"],
                                 sum(1088 * ((e + 15) // 16) for e in ends))
                self.assertEqual(record["checksum_write_bytes"], 4 * q * (n // 512))
        self.assertEqual(pressure.accounting("kimi", 524288, 1024)["scan_payload_bytes"],
                         9117927424)
        with self.assertRaises(ValueError):
            pressure.accounting("mistral", 131072, 4)

    def test_rotation_matches_banded_footprint(self):
        # All three orders cover every (row group, tile) exactly once.
        for q in (128, 1024):
            groups, tiles = q // 4, 256
            banded = [(i % groups, i // groups) for i in range(groups * tiles)]
            other = [divmod(i, tiles) for i in range(groups * tiles)]
            self.assertEqual(sorted(banded), other)
            self.assertEqual({g % 16 for g, _ in other}, set(range(16)))

    def test_timing_boundary_and_check_mode(self):
        order = []
        graphs = {k: SimpleNamespace(replay=lambda k=k: order.append(k)) for k in pressure.ARMS}
        event = SimpleNamespace(record=lambda: None, synchronize=lambda: None,
                                elapsed_time=lambda end: 1.25)
        cuda = SimpleNamespace(Event=lambda **kw: event, synchronize=lambda: None)
        with patch.object(pressure.capture, "telemetry", lambda device: "ok"):
            for mode in ("check", "measure"):
                order.clear()
                record = pressure.exercise(SimpleNamespace(cuda=cuda), graphs, lambda: None, {}, mode)
                series = order[record["warmups"] * len(graphs):]
                self.assertEqual(len(series), len(graphs) * record["rounds"])
                self.assertEqual(series[:len(graphs)], list(graphs))
                self.assertEqual(series[len(graphs)], pressure.ARMS[1])
                self.assertEqual("graph_us" in record, mode == "measure")
                if mode == "measure":
                    for values in record["graph_us"].values():
                        self.assertEqual(values["samples"], [1250.0] * 21)

    def test_exactly_one_raw_counter_range(self):
        columns = '","'.join(METRICS)
        table = (f'==PROF== Connected\n"Kernel Name","{columns}"\n'
                 '"","sector","sector","byte","byte"\n"range","2","3","4","5"\n')
        counts = parse_range(table)
        self.assertEqual(counts["l2_read_bytes"], 64)
        self.assertEqual(counts["l2_write_bytes"], 96)
        self.assertEqual(counts["dram__bytes_op_read.sum"], 4)
        for invalid in ("", table + table, table.replace("sector", "Ksector"),
                        table.replace('"2"', '"n/a"'), table.replace('"range"', '"kernel"')):
            with self.assertRaises(ValueError):
                parse_range(invalid)


if __name__ == "__main__":
    unittest.main()
