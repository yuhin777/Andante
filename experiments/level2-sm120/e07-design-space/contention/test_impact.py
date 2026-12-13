"""Small, hand-computable phase and scheduling checks for the E7 engine."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from impact import CIM_PROFILES, group_traces, pair, paired, service, spans


class TestImpact(unittest.TestCase):
    def test_selector_sampling(self):
        p = CIM_PROFILES["csa"]
        for drain, group, excess in ((False, 63, 496), (True, 62, 480)):
            stops = []
            first, last = group_traces(p, None, [[992], [1040]], pauses_at=stops,
                                       drain_before_launch=drain)
            self.assertEqual((first.pauses, first.tails), (0, (480,)))
            self.assertEqual(stops, [(group, (excess,))])
            self.assertEqual(last.tails, (528 - excess,))
            cost = service(p, [1040], trace=last)
            body = 9 + cost.groups * p.frame_cycles + cost.stall_cycles
            self.assertEqual(spans(p, [1040], last, stops, body),
                             f"4 9 {group * 576} {cost.stall_cycles} {(65 - group) * 576}")
            self.assertEqual(spans(p, [992], first, stops, 9 + 62 * 576), f"2 9 {62 * 576}")

    def test_use_recurring_service_and_wave_intersection(self):
        # Synthetic H64 pair. Vary the critical tail without multiplying that
        # straggler's delay across the board. Change initial fill separately.
        def record(mode, variant, wait, initial):
            sites = [dict(sm=i * 170 // 128, skew=0, issued=10880, returned=10880, completed=320,
                          initial=initial, recurring=wait * i, elapsed=184320 + initial + wait * i)
                     for i in range(128)]
            span = sites[-1]["elapsed"]
            scan = dict(cycles=span, release=0, finish=span, outstanding=0,
                        producer_totals=dict(recurring=sum(s["recurring"] for s in sites)),
                        last_gap_group=20)
            return dict(case=mode, study=variant, switches={}, numerics_pass=True, launcher_pass=True,
                        clock_domains_mhz="2895:2895:2317:13801", board_sha256="b", app_sha256="a",
                        runtime_sha256="r", first_issue=span if mode == "D" else 0, ctas=170,
                        sites=sites, scan=scan, active_cycles=202000 if mode == "J" else 200000,
                        timing=dict(passed=True))

        a = record("off85", "uniform", 0, 0)
        for name, wait in (("random", 1), ("sync", 80)):
            d, j = record("D", name, wait, 800), record("J", name, 10, 1200)
            length = j["scan"]["cycles"]
            observed = dict(overlap=length, scan_finish=length, attention_finish=202000,
                            attention_ratio=1.01, scan_ratio=length / d["scan"]["cycles"])
            data = dict(cases={"uniform-off85": a, name+"-D": d, name+"-J": j},
                        comparisons={name: dict(observed=observed)})
            result = pair(data, 64, name)
            self.assertAlmostEqual(result["attention_loss"], 2000 / length)
            self.assertAlmostEqual(result["signed_change"], (10 - wait) * 63.5 / 184320)
            self.assertAlmostEqual(result["extra_per_key_cycle"],
                                   (9 if name == "random" else 10) * 63.5 / 184320)
            j["sites"][0]["returned"] -= 1
            with self.assertRaises(ValueError):
                pair(data, 64, name)

    def test_signed_ratios(self):
        cases = {name: dict(profile="csa", offset=0, native_rows_s=1, speedup=s, rows_s=s,
                            period_us=1 / s, gross_k_us=1)
                 for name, s in zip(("ideal", "nominal", "evidence", "adverse",
                                     "evidence_no_k", "adverse_no_k"), (4, 2, 3, 1, 2, 2))}
        row = paired(cases)
        self.assertEqual([row[k + "_loss"] for k in ("nominal", "additional", "total", "adverse")],
                         [.5, -.5, .25, .5])
        self.assertGreater(row["evidence_hidden"], 1)


@unittest.skipUnless(os.environ.get("IMPACT_ENGINE"), "Set IMPACT_ENGINE to the compiled E7 engine")
class TestSchedule(unittest.TestCase):
    def evaluate(self, settings, *, body="4 1 2 5 2", tile="10 1 50 160", prep="0 0",
                 batch=2, cap=10, overlap=1, check=True):
        record = (f"4 1 {batch} 1 4 1 {overlap} 0 1 4 {cap} {cap} 1 1 1 {prep} 1 1\n{tile}\n")
        with TemporaryDirectory() as d:
            plan, stats = Path(d) / "plan", Path(d) / "stats"
            plan.write_text(f"{settings}\n{body}\n")
            proc = subprocess.run([os.environ["IMPACT_ENGINE"], "prefill", plan, stats],
                                  text=True, input=record, capture_output=True, check=check)
            if not check:
                return proc.returncode
            return {**json.loads(proc.stdout), **json.loads(stats.read_text())}

    def test_busy_link(self):
        # The second tile starts at 11, its first K span at 12, beside A.
        # At k=2 the two K spans take 2*2*1.25 each, the pause costs 5*1.5.
        self.assertEqual(self.evaluate("1 0 0")["cycles"], 44)
        self.assertEqual(self.evaluate("0 0 0")["cycles"], 48.5)
        run = self.evaluate("0 0 1")
        for field, value in dict(cycles=48.5, key_joint=10, body_joint=17.5, extra_sm=5,
                                 last_ready=31.5, pressure_attention=4.5, attention=36.5).items():
            self.assertAlmostEqual(run[field], value)

    def test_only_intersection(self):
        # A single site contributes 1/128 of the reference wave's loss.
        # A continues alone after the last K cycle, including the pause.
        run = self.evaluate("0 0.5 0", cap=100)
        self.assertEqual(run["key_joint"], 4)
        self.assertEqual(run["body_joint"], 9)
        self.assertAlmostEqual(run["attention_extra"], 4 / 256)
        self.assertAlmostEqual(run["cycles"], 44 + 4 / 256)
        self.assertEqual(self.evaluate("0 0.5 0.5", overlap=0)["cycles"], 56)

    def test_isolation_and_preparation(self):
        # No concurrent consumer. Solo service and preparation competition remain.
        for settings in ("1 0 0", "0 0 0", "0 0.5 1"):
            solo = self.evaluate(settings, batch=1, tile="10 1 200 320")
            self.assertEqual(solo["cycles"], 20 + 1 + 1 + 32)
            prep = self.evaluate(settings, prep="4 40")
            self.assertEqual(prep["prep"], 4 + 4 * 1.5)
            self.assertEqual(prep["pressure_prep"], 2)

    def test_inconsistent_phase_input(self):
        for body in ("2 1 8", "2 0 10", "3 1 2 7", "2 1 9 0"):
            self.assertEqual(self.evaluate("0 0 0", body=body, check=False), 2)
        for settings in ("1 0 1", "0 1 0", "0 0 -1"):
            self.assertEqual(self.evaluate(settings, check=False), 2)


if __name__ == "__main__":
    unittest.main()
