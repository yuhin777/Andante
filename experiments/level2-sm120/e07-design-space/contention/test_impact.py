"""Small, hand-computable phase and scheduling checks for the E7 engine."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from impact import CIM_PROFILES, check_traffic, group_traces, pair, paired, service, spans


class TestImpact(unittest.TestCase):
    def test_external_bytes_per_client(self):
        counts = dict(key_bytes=80, kv_bytes=160, scan_offer_bytes=88, consumer_offer_bytes=176)
        row = dict(key_bytes=80, kv_bytes=160, key_share=.5, kv_share=.25, scan_ext=48, gather_ext=56)
        check_traffic(counts, row)
        # Same sum and link floor, different solo service and joint pressure.
        with self.assertRaises(ValueError):
            check_traffic(counts, dict(row, scan_ext=40, gather_ext=64))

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

    def test_each_tile_has_its_own_pause_sequence(self):
        p = CIM_PROFILES["ax"]
        stops = []
        trace, = group_traces(p, None, [[3100] * 8], pauses_at=stops)
        work = service(p, [3100] * 8, trace=trace)
        body = 9 + work.groups * p.frame_cycles + work.stall_cycles
        spans(p, [3100] * 8, trace, stops, body)
        for bad in ([], [(g, sizes[:-1]) for g, sizes in stops],
                    [(0, sizes) for _, sizes in stops], list(reversed(stops))):
            with self.assertRaises(ValueError):
                spans(p, [3100] * 8, trace, bad, body)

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
                        runtime_sha256="r", observer_sha256="o", manifest_sha256="m", blocks_sha256="t",
                        native_bf16_sha256="nb", native_lse_sha256="nl", bf16_sha256="b", lse_sha256="l",
                        first_issue=span if mode == "D" else 0, ctas=2 if mode == "D" else 170,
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
            for field in ("observer_sha256", "manifest_sha256", "native_bf16_sha256", "lse_sha256"):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    cases = {**data["cases"], name+"-J": dict(j, **{field: "changed"})}
                    pair(dict(data, cases=cases), 64, name)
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
                 batch=2, cap=10, overlap=1, check=True, sms=1, tiles=1, warm=0):
        header = (f"4 {sms} {batch} {tiles} 4 1 {overlap} {warm} 1 4 {cap} {cap} "
                  f"1 1 {tiles} {prep} {sms} 1\n")
        record = header + (tile + "\n") * tiles
        with TemporaryDirectory() as d:
            plan, stats = Path(d) / "plan", Path(d) / "stats"
            plan.write_text(settings + "\n" + (body + "\n") * tiles)
            proc = subprocess.run([os.environ["IMPACT_ENGINE"], "prefill", plan, stats],
                                  text=True, input=record, capture_output=True, check=check)
            if not check:
                return proc.returncode
            return {**json.loads(proc.stdout), **json.loads(stats.read_text())}

    def test_two_owners_and_partial_wave(self):
        # Three new K spans start at 9 beside the first consumer. Two full
        # waves cost 8 clocks at k=2. The last two CTAs leave k=5/3.
        run = self.evaluate("0 0 1", batch=3, sms=3, tiles=2, body="2 1 6", tile="7 1 0 0")
        for field, value in dict(first_consume=9, key_joint=34/3, multi=34/3, joint_sm=34,
                                 key_sm=52, extra_sm=16, starts=6, last_ready=67/3, cycles=139/3).items():
            self.assertAlmostEqual(run[field], value)

    def test_warm_window(self):
        # The first two grids retire at 28 and 44. Count only the next
        # two grids and their concurrent scans, starting on the tap edge.
        run = self.evaluate("0 0 0", warm=1, cap=100)
        for field, value in dict(start_cycle=44, cycles=32, starts=2, attention=32,
                                 body_joint=20, key_joint=8, key_sm=8).items():
            self.assertEqual(run[field], value)

    def test_attention_loss_saturates(self):
        # Fill every SM twice. Only the second request's four useful K
        # clocks intersect a grid. Extra sites cannot raise the loss above p.
        run = self.evaluate("0 0.5 0", sms=170, tiles=170, tile="10 1 0 0")
        self.assertEqual(run["above_reference"], 4)
        self.assertEqual(run["joint_sm"], 4 * 170)
        self.assertEqual(run["attention_extra"], 2)
        self.assertEqual(run["cycles"], 46)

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
