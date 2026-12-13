"""Small unit checks for event ownership, polarity, and units."""

import copy
import unittest

from banks import shapes
from budget import bank_cost, estimate, period_bound, wire_costs
from events import PRIVATE, events


def sample():
    q = 16
    n = 32768
    keys = 2*sum((n-q+i+1)//4 for i in range(q))
    groups = 2*(q//2)*(n//64)
    raw = {}
    for k, m, _, w, _ in shapes():
        rd, wr = {
            "iram": (2*25000000-4096, 4096), "query": (4*64*keys, 8*q*64),
            "metadata": (64*keys, 4*q*64), "key": (48*groups, 17*groups),
            "candidate": (8*3200 + 1024 + 2*q*512, 1024 + 2*q*512), "masks": (3200, 3200)
        }.get(k, (0, 0))
        raw[k] = dict(instances=m*(2 if k in PRIVATE else 1), reads=rd, writes=wr,
                      written_bits=wr*(32 if k == "metadata" else w))
    return dict(tokens=n, cycles=25000000, mode="mixed", macro_enables=raw,
                export_reads=2*q*512, trace_sha256="test")


class LedgerTest(unittest.TestCase):
    def test_held_key(self):
        row = events(sample())
        parts = dict(delivery_wire=0.2, key_wire=0.1, quad_wire=0.3)
        bank = dict(width=128, read_pj=1, events={"read": {"components_pj": parts}})
        query = row["roles"]["query"]["read"]//4
        key = row["roles"]["key"]["read"]//3
        data = {"32768": dict(cycles={"mixed": row["cycles"]}, rows_per_request=16, requests=2,
                             query_updates=query, key_updates=key, query_rises=query*128,
                             key_rises=key*128)}
        value = wire_costs({"query": bank}, row, data, 0.25)["query"]
        self.assertAlmostEqual(value["read_pj"], 0.9+0.1*key/query)
        self.assertEqual(bank["read_pj"], 1)
        data["32768"]["key_updates"] -= 1
        with self.assertRaises(ValueError):
            wire_costs({"query": bank}, row, data, 0.25)

    def test_candidate_ownership(self):
        data = sample()
        checked = events(data)
        self.assertEqual(checked["rows"], 32)
        self.assertEqual(checked["roles"]["candidate"]["read"], 1024)
        self.assertEqual(checked["roles"]["candidate"]["split_read"], 8*3200)
        for role in ("key", "query", "candidate", "masks"):
            bad = copy.deepcopy(data)
            bad["macro_enables"][role]["reads"] += 1
            with self.assertRaises(ValueError):
                events(bad)
        del data["export_reads"]
        with self.assertRaises(KeyError):
            events(data)

    def test_credit_active_clock_once(self):
        counts = dict(read=5, write=4, written_bits=64, split_read=0, export_read=0)
        bank = dict(area_um2=2, installed_bits=256, leakage_uw=1, read_pj=0.5, dual=False,
                    write_bits=32, write_fixed_pj=0.25, write_per_bit_pj=0.01,
                    split_read_pj=0, export_read_pj=0, ungated_internal_clock_pj=1,
                    events={name: {"included_capture_clock_pj": 0.1} for name in ("read", "write")})
        total = bank_cost(bank, counts, 100, 2, None, True)
        self.assertAlmostEqual(total["write_pj"], 1.64)
        self.assertAlmostEqual(total["ungated_extra_pj"], 200 - 0.9)

    def test_timing_and_units(self):
        paths = dict(base=800, launch={"query": 700})
        banks = {"query": dict(read_ps=300, write_ps=850, export_read_ps=300,
                                split_read_ps=400, other_stage_wire_ps=50)}
        self.assertEqual(period_bound(paths, banks, {"query": dict(read_ps=100)}, banks), 1000)
        row = dict(cycles=200000, rows=32, requests=2)
        digital = dict(period_ps=5000, buffered_um2=900000, mapped_um2=850000, leakage_w=0,
                       internal_w=0.5, switching_w=0.5, clock_pj=0, annotated=1, unannotated=2,
                       timing=dict(checks=True, base=5000))
        memory = dict(dynamic_pj=0, leakage_uw=0, area_um2=100000, ordinary_um2=100000, custom_um2=0)
        result = estimate(row, digital, memory, 6000, 0, 1)
        self.assertAlmostEqual(result["request_uj"], 500)
        self.assertAlmostEqual(result["amortized_edp_uj_ms"], 250)
        self.assertAlmostEqual(result["rows_s_mm2"], 32000)
        self.assertFalse(result["within_bound"])


if __name__ == "__main__":
    unittest.main()
