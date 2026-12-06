"""Small synthetic packed traces. No simulator or GPU is needed."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

import packed_report as p


class PackedReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.case = Path(temp.name)
        self.trace = self.case / "trace"
        self.trace.mkdir()
        self.receipt = self.case / "out/request-000/validation.json"
        self.receipt.parent.mkdir(parents=True)
        self.receipt.write_text(json.dumps(dict(rows=6, id_mismatches=0, slot_mismatches=0,
                                                bf16_bit_mismatches=2, max_row_rel_l2=0.01, max_abs=0.05)))
        self.workload = "batch=1 rows=6 length=4096 group=4 packing=4"
        self.log = self.case / "sim.log"
        self.events = []
        lines = []
        for j, slot in enumerate([0, 1, 2, 3, 0, 4]):
            group, row = divmod(j, 4)
            times = ([10, 15, 20, 40, 7040, 7100, 7200, 7300, 7400, 13000] if not group else
                     [7500, 7510, 7520, 7600, 9900, 10000, 10100, 13100, 13200, 16000])
            fields = dict(slot=slot, domain=slot // 4, pair=slot // 2 % 2, mode=0,
                          tag=1 if group else slot % 2, candidates=768 + (j + 1) // 4)
            self.events.append(dict(**fields, group_id=group, row_id=row, valid_count=512,
                                    **dict(zip(p.ORDER, times))))
            fields.update(generation=j + 1, family=2, count=512, admitted=times[2], ready=times[6])
            lines.append("andante_b_row " + " ".join(f"{k}={v}" for k, v in fields.items()))
        self.log.write_text("\n".join(reversed(lines)) + "\ngpu_tot_sim_cycle = 16050\n"
                            + "PASS mode=pipeline " + self.workload + "\n")
        self.write_events()
        hw = dict(num_domains=2, fp4_lanes=32, max_credits=32, cmd_fifo_depth=1,
                  timeline_window_cycles=2500)
        (self.trace / "hw_config.json").write_text(json.dumps(hw))
        domains = []
        for domain, n in enumerate([3842, 769]):
            domains.append(dict(domain=domain, candidate_scores=n, dots=64*n, scanner_dot_busy=2*n,
                                outstanding_high=10, fifo_high=1, scanner_wait_key=2, rank_backpressure=1,
                                credit_wait=0, icnt_full_wait=0, slot_release_wait=0, sram_residency_wait=0,
                                mem_read_sector_bytes=320, mem_write_sector_bytes=64))
        agg = {k: sum(d[k] for d in domains) for k in domains[0]}
        agg.update(gpu_tot_sim_cycle=16050, total_dots=agg.pop("dots"),
                   concurrent_dot_and_bf16_mma_cycles=0, concurrent_endpoint_and_bf16_mma_cycles=10)
        self.stats = dict(aggregate=agg, domains=domains, **agg)
        self.write_stalls()
        (self.trace / "timeline.csv").write_text(
            "cycle_start,cycle_end,endpoint_dot_count,sm_bf16_mma_count,endpoint_dma_sectors\n"
            "0,2500,75000,0,10\n2500,5000,75000,0,2\n5000,7500,46672,0,4\n"
            "7500,10000,98432,50,6\n10000,12500,0,80,2\n15000,17500,0,20,0\n")

    def write_events(self):
        with (self.trace / "events.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.events[0]))
            writer.writeheader()
            writer.writerows(reversed(self.events))

    def write_stalls(self):
        (self.trace / "stalls.json").write_text(json.dumps(self.stats))

    def test_partial_group_and_window_coincidence(self):
        report, svg = p.analyze(self.case)
        self.assertEqual(report["groups"][1]["packing"], 1)
        self.assertEqual(report["candidate_scores"], 4611)
        self.assertEqual(report["dot_envelope_overlap_cycles"], 2301)
        self.assertEqual(report["activity"]["mixed_dot_mma_windows"], 1)
        self.assertEqual(report["aggregate"][p.DOT_MMA], 0)
        ElementTree.fromstring(svg)

    def test_simultaneous_activity(self):
        self.stats["aggregate"][p.DOT_MMA] = self.stats[p.DOT_MMA] = 7
        self.write_stalls()
        report, _ = p.analyze(self.case)
        self.assertEqual(report["aggregate"][p.DOT_MMA], 7)

    def test_corrupt_events(self):
        for field, value in [("slot", 1), ("group_id", 0), ("row_id", 0), ("first_dep_gather_cycle", 0),
                             ("slot_release_cycle", 12000), ("submit_cycle", 7300)]:
            with self.subTest(field=field):
                old = self.events[-1][field]
                self.events[-1][field] = value
                self.write_events()
                with self.assertRaises(ValueError):
                    p.analyze(self.case)
                self.events[-1][field] = old

    def test_two_group_envelopes(self):
        # The second and third dot spans intersect in the first attention
        # interval. The bound must count the intersection only once.
        groups = [dict(first_dot_cycle=a, last_dot_cycle=b, first_dep_gather_cycle=c,
                       final_writeback_cycle=d)
                  for a, b, c, d in [(1, 8, 10, 30), (5, 23, 35, 50), (20, 40, 55, 65)]]
        self.assertEqual(p.overlap_bounds(groups, 2, True), (9, 27))
        self.assertEqual(p.overlap_bounds(groups, 1, False), (0, 20))

    def test_reuse_after_two_submissions(self):
        # Two tags per pair. The singleton tail returns to tag zero even
        # though group one still owns tag one on the same pair.
        self.events = []
        log = {}
        for j in range(5):
            g, row = divmod(j, 2)
            fields = dict(slot=2*row, domain=0, pair=row, mode=0, tag=g%2,
                          candidates=768 + (j+1)//4)
            times = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 20],
                     [4, 8, 8, 9, 10, 11, 12, 21, 22, 30],
                     [10, 13, 13, 14, 15, 16, 17, 31, 32, 40]][g]
            self.events.append(dict(**fields, group_id=g, row_id=row, valid_count=512,
                                    **dict(zip(p.ORDER, times))))
            log[j+1] = dict(**fields, family=2, count=512, admitted=times[2], ready=times[6])
        w = dict(mode="pipeline2", group=2, packing=2, rows=5, batch=1, length=4096)
        self.write_events()
        groups, _ = p.check_events(self.trace / "events.csv", w, 40, log)
        self.assertEqual([g["rows"] for g in groups], [2, 2, 1])
        self.events[-1]["submit_cycle"] = 8
        self.write_events()
        with self.assertRaisesRegex(ValueError, "descriptor bank"):
            p.check_events(self.trace / "events.csv", w, 40, log)

        # Slot 0 can advance ahead of the second mapper only with fusion.
        self.events[-1]["submit_cycle"] = 10
        self.events[1]["slot_release_cycle"] = 15
        self.write_events()
        with self.assertRaisesRegex(ValueError, "descriptor bank"):
            p.check_events(self.trace / "events.csv", w, 40, log)
        w.update(fused=1)
        groups, _ = p.check_events(self.trace / "events.csv", w, 40, log)
        self.assertEqual(groups[2]["early_refills_before_last_release"], 1)
        self.assertEqual(groups[2]["first_dots_before_last_release"], 1)
        self.events[0]["slot_release_cycle"] = 11
        self.write_events()
        with self.assertRaisesRegex(ValueError, "before owner"):
            p.check_events(self.trace / "events.csv", w, 40, log)

    def test_four_tag_wrap(self):
        self.events, log = [], {}
        for g in range(5):
            fields = dict(slot=0, domain=0, pair=0, mode=0, tag=g%4, candidates=768+(g+1)//4)
            start = 10*g
            submit = g+1 if g < 4 else 10
            times = [submit] + [start+t for t in range(2, 10)] + [start+10]
            self.events.append(dict(**fields, group_id=g, row_id=0, valid_count=512,
                                    **dict(zip(p.ORDER, times))))
            log[g+1] = dict(**fields, family=2, count=512, admitted=times[2], ready=times[6])
        w = dict(mode="pipeline4", group=1, packing=1, rows=5, batch=1, length=4096)
        self.write_events()
        groups, _ = p.check_events(self.trace / "events.csv", w, 50, log)
        self.assertEqual(groups[-1]["last_submit_cycle"], 10)
        for i, field, bad in [(4, "submit_cycle", 8), (3, "submit_cycle", 9), (2, "tag", 0),
                              (1, "desc_done_cycle", 7)]:
            good = self.events[i][field]
            self.events[i][field] = bad
            self.write_events()
            with self.assertRaises(ValueError):
                p.check_events(self.trace / "events.csv", w, 50, log)
            self.events[i][field] = good

    def test_refill_shape(self):
        original = self.log.read_text().rstrip()
        for mode, packing, flag in [("serial", 2, 1), ("pipeline", 4, 1), ("pipeline", 2, 2)]:
            self.log.write_text(original.replace("pipeline", mode).replace("packing=4", f"packing={packing}")
                                + f" fused={flag}\n")
            with self.assertRaisesRegex(ValueError, "invalid fused"):
                p.read_log(self.log)

    def test_variable_widths(self):
        before = self.log.read_text()
        self.log.write_text("group_plan=4,2\n" + before)
        report, svg = p.analyze(self.case)
        self.assertEqual(report["workload"]["group_plan"], [4, 2])
        self.assertIn("plan of 2 groups", svg)
        for plan in ("2,4", "0,2,4", "5,1", "2,3", "3,,3", "4,2\ngroup_plan=4,2"):
            self.log.write_text("group_plan=" + plan + "\n" + before)
            with self.assertRaises(ValueError):
                p.analyze(self.case)

    def test_two_group_tags(self):
        self.log.write_text(self.log.read_text().replace("pipeline", "pipeline2"))
        with self.assertRaisesRegex(ValueError, "distinct tags"):
            p.read_log(self.log)

    def test_early_counter(self):
        self.log.write_text(self.log.read_text().replace("packing=4", "packing=4 prep=3"))
        with self.assertRaisesRegex(ValueError, "missing preparation"):
            p.analyze(self.case)
        self.stats["aggregate"]["dot_mma_before_first_reply"] = 3
        self.stats["aggregate"][p.DOT_MMA] = self.stats[p.DOT_MMA] = 7
        self.write_stalls()
        report, _ = p.analyze(self.case)
        self.assertEqual(report["dot_with_preparation_mma_cycles"], 3)
        self.assertEqual(report["dot_with_attention_mma_cycles"], 4)
        self.stats["aggregate"]["dot_mma_before_first_reply"] = 8
        self.write_stalls()
        with self.assertRaisesRegex(ValueError, "envelope"):
            p.analyze(self.case)

    def test_serial_cannot_look_ahead(self):
        self.log.write_text(self.log.read_text().replace("pipeline", "serial"))
        with self.assertRaisesRegex(ValueError, "serial group"):
            p.analyze(self.case)

    def test_missing_generation(self):
        self.log.write_text(self.log.read_text().split("\n", 1)[1])
        with self.assertRaisesRegex(ValueError, "generations"):
            p.analyze(self.case)

    def test_conservation(self):
        for key in ("candidate_scores", "dots", "mem_write_sector_bytes", "credit_wait"):
            with self.subTest(key=key):
                self.stats["domains"][0][key] += 1
                self.write_stalls()
                with self.assertRaises(ValueError):
                    p.analyze(self.case)
                self.stats["domains"][0][key] -= 1

    def test_missing_timeline_work(self):
        path = self.trace / "timeline.csv"
        original = path.read_text()
        for before, after in [("98432", "98431"), (",50,6", ",50,5")]:
            path.write_text(original.replace(before, after))
            with self.assertRaisesRegex(ValueError, "timeline"):
                p.analyze(self.case)

    def test_shipping_requires_empty_exact_list(self):
        log = ("gpu_tot_sim_cycle = 10\nPASS mode=shipping batch=1 rows=1024 "
               "length=262144 group=1024 packing=1\n")
        for line in ("", "exact_list=1 overflow=0\n", "exact_list=0 overflow=1\n"):
            self.log.write_text(line + log)
            with self.assertRaisesRegex(ValueError, "exact path"):
                p.read_log(self.log)
        self.log.write_text("exact_list=0 overflow=0\n" + log)
        self.assertEqual(p.read_log(self.log)[1], 10)
        self.log.write_text(log.replace("262144", "131072"))
        self.assertEqual(p.read_log(self.log)[0]["mode"], "shipping")

    def test_receipts_and_native_run(self):
        self.log.write_text("gpu_tot_sim_cycle = 16050\nPASS mode=native " + self.workload + "\n")
        self.assertIsNone(p.analyze(self.case)[1])
        r = json.loads(self.receipt.read_text())
        for key in ("slot_mismatches", "id_mismatches", "max_abs", "max_row_rel_l2", "rows"):
            self.receipt.write_text(json.dumps(dict(r, **{key: 1})))
            with self.assertRaisesRegex(ValueError, "validation"):
                p.analyze(self.case)
        self.receipt.unlink()
        with self.assertRaisesRegex(ValueError, "request set"):
            p.analyze(self.case)


if __name__ == "__main__":
    unittest.main()
