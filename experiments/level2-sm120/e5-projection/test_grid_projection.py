"""CPU checks for direct layouts, measured controls and V7 finite projections."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import audit_inputs
import grid


KEY = "csa", 131072, 200000
CONTROL = dict(chain_us=3, submit_us=1, chain_p95_us=7)
LAYOUT = dict(layout_sha256="d" * 64, native_main_us=1050, query_bytes=4718592, append_bytes=17408)


class ProbeInputs(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_control_roster_and_device_percentiles(self):
        # Each batch has device samples 1..303 shifted by its batch size.
        paths = [self.root / f"control{i}.csv" for i in range(3)]
        for i, file in enumerate(paths):
            with file.open("w") as out:
                print("batch,pair,arm,device_us,host_submit_us,host_complete_us", file=out)
                for b in range(1, 17):
                    for j in range(101):
                        t = b + i * 101 + j + 1
                        print(f"{b},{j},submit,{b},2,{t+8}", file=out)
                        print(f"{b},{j},chain,{t},3,{t+10}", file=out)
        rows = list(audit_inputs.controls(paths))
        self.assertEqual(len(rows), 16)
        for b, r in enumerate(rows, 1):
            self.assertEqual((r["batch"], r["rounds"], r["chain_us"], r["submit_us"]),
                             (b, 303, b + 152, b))
            self.assertEqual((r["chain_p05_us"], r["chain_p95_us"]), (b + 16, b + 288))
            self.assertEqual((r["host_submit_us"], r["host_complete_us"]), (3, b + 162))
        with self.assertRaises(ValueError):
            list(audit_inputs.controls(paths[:2]))
        with self.assertRaises(ValueError):
            list(audit_inputs.controls([paths[0]] * 3))
        lines = paths[0].read_text().splitlines(keepends=True)
        for change in ("", lines[1], "1,0,chain,nan,1,3\n", "1,0,chain,1,0,3\n",
                       "1,0,chain,1,1,inf\n", "1,101,chain,1,1,3\n", "1,0,chain,1,5,2\n"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                paths[0].write_text("".join(lines[:2] + [change] + lines[3:]))
                list(audit_inputs.controls(paths))

    def test_direct_paired_deltas_and_identity(self):
        # Median of paired differences is 1. Subtracting the medians would give 11.
        samples = [dict(native=n, direct=d, adapted=n+15, matched_split=n+2,
                        native_main=1050, direct_main=1054, adapter=16)
                   for n, d in [(100, 101), (120, 190), (130, 131)] * 7]
        timing = dict(samples_us=samples, median_us=dict(native=120, direct=131, adapted=135,
                      matched_split=122, native_main=1050, direct_main=1054, adapter=16),
                      paired_delta_us=dict(direct_minus_native=1, direct_minus_matched_split=-1,
                      adapted_minus_direct=14, adapted_minus_native=15, main_after_direct_minus_native=4))
        request = dict(workload="csa", context=131072, rows=1024, seed=200713,
                       **{k+"_sha256": str(i)*64 for i, k in enumerate(
                           ("inputs", "hidden", "weights", "ids", "results", "maps", "output", "lse"))})
        conversion = dict(query_bytes=4718592, append_bytes=17408, heads=64, appended_keys=256,
                          logical_read_bytes=4736000, logical_write_bytes=4736000)
        layout = dict(workload="csa", context=131072, rows=1024, heads=64, ratio=4,
                      query_bytes=4718592, append_bytes=17408, history_bytes=32512*68,
                      main_query_bytes=67108864, kv_rows=[1024, 256], kv_entry_bytes=584,
                      kv_append_bytes=1280*584, direct_repack_bytes=0, direct_readback_bytes=0,
                      adapter_read_bytes=4736000, adapter_write_bytes=4736000, appended_keys=256)
        ref = dict(workload="csa", context=131072, device=dict(uuid="GPU"), seed_offset=200000,
                   requests=[request], conversion=conversion)
        file = self.root / "run.json"
        raw = dict(schema="sm120.direct-preparation.v1", tier="confirm", manifest_sha256="a"*64,
                   batch=1, verified=True, device=ref["device"], seed_offset=200000, adapter=conversion,
                   request=request, timing=timing, layout=layout)

        def probe(record):
            file.write_text(json.dumps(record))
            return audit_inputs.layout(file, ref, "a"*64)

        result = probe(raw)
        self.assertEqual(result["direct_minus_native_us"], 1)
        self.assertEqual(result["main_after_direct_minus_native_us"], 4)
        self.assertEqual(result["layout_sha256"], grid.digest(file))
        incomplete = deepcopy(timing)
        for sample in [*incomplete["samples_us"], incomplete["median_us"]]:
            del sample["adapter"]
        for path, value in (("verified", False), ("tier", "check"), ("seed_offset", 300000),
                            ("manifest_sha256", "b"*64), ("device.uuid", "different GPU"),
                            ("request.ids_sha256", "9"*64), ("request.results_sha256", "8"*64),
                            ("request.maps_sha256", "9"*64), ("request.output_sha256", "8"*64),
                            ("request.lse_sha256", "9"*64), ("layout.kv_append_bytes", 1024*584),
                            ("layout.history_bytes", 0), ("layout.main_query_bytes", 1024),
                            ("layout.direct_readback_bytes", 1), ("layout.query_bytes", 1),
                            ("timing", incomplete),
                            ("timing.samples_us", [dict(samples[0], direct=float("nan"))]*21),
                            ("timing.samples_us", samples[:-1]), ("timing.median_us.adapter", 0),
                            ("timing.paired_delta_us.direct_minus_native", 11)):
            wrong = deepcopy(raw)
            *prefix, field = path.split(".")
            obj = wrong
            for name in prefix:
                obj = obj[name]
            obj[field] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                probe(wrong)


def anchors():
    shared = dict(native_board="GPU", service_board="GPU", trace_board="proxy", native_sha256="n",
                  trace_sha256="t", calibration_sha256="c")
    return {(*KEY, 1): dict(shared, native_us=1800, native_pipeline_us=1600, native_barrier_us=1700,
                            native_batched_us=2000, best_native_arm="pipeline", best_native_us=1600),
            (*KEY, 4): dict(shared, native_us=4500, native_pipeline_us=4600, native_barrier_us=5300,
                            native_batched_us=3500, best_native_arm="batched", best_native_us=3500)}


def example(b):
    """Two 500 us producer stages and two 1000 us consumers, with 100 us of stalls."""
    key = *KEY, b
    ids = 1024 * 512 * 4 * b
    row = dict(profile=KEY[0], length=KEY[1], offset=KEY[2], batch=b, scenario="nominal",
               board="GPU", sha256="c", trace_board="proxy", trace_sha256="t", model_version="V7",
               prepare_us=0, conversion_us=0, dispatch_us=3, submit_only_us=1, fallback_conversion_us=15*b,
               index_query_bytes=4718592*b, append_bytes=17408*b, id_read_bytes=ids, id_write_bytes=ids,
               main_floor_us=1000*b, index_floor_us=300*b, sparse_memory_floor_us=750*b,
               main_bytes=900000000*b, main_logical_bytes=902037504*b, main_external_bytes=800000000*b,
               index_bytes=280000000*b+ids, index_external_bytes=160000000*b+ids,
               l2_excess_bytes=0, dram_excess_bytes=0,
               proxy_l2_bytes=900000000*b, proxy_dram_bytes=800000000*b,
               join_cycles=853*b, tile_launch_cycles=128*118*b, stop_cycles=1024*b,
               visibility_cycles_per_tile=852)
    events = {}
    for arm in ("serial", "async"):
        pipelined = arm == "async" and b == 2
        schedule = [(0, 500, 500, 1600), (0, 800, 1600, 2600)] if pipelined else [
            (0, 500, 500, 1500), (1500, 2000, 2000, 3000)][:b]
        for i, (start, join, consume, complete) in enumerate(schedule):
            events[*key, "nominal", arm, i] = dict(prepare_us=0, prepared_us=0, scan_us=start,
                visible_us=join-853/2730, joined_us=join, consume_us=consume, complete_us=complete)
        loss = 100 if pipelined else 0
        fields = dict(core_us=complete, us=complete+3, main_loss_us=loss, main_busy_us=1000*b+loss,
                      scan_loss_us=0, scan_alone=0, scan_joint=0, main_joint=loss*2730, main_alone=0,
                      overlap_us=200 if pipelined else 0, first_us=schedule[0][-1],
                      index_to_visible_us=join-853/2730, peak_scans=170 if pipelined else 128,
                      scan_utilization=.5, l2_busy=0, dram_busy=0, peak_l2=.9, peak_dram=1,
                      stores=ids, scan_l2=280000000*b, scan_dram=160000000*b,
                      main_l2=row["main_bytes"], main_dram=row["main_external_bytes"])
        row.update({arm+"_"+k: v for k, v in fields.items()})
    row["scheduling"] = row["serial_us"] / row["async_us"]
    old = dict(row, model_version="V6", conversion_us=15*b, dispatch_us=32*b)
    for arm in ("serial", "async"):
        old[arm+"_core_us"] += 20*b
        old[arm+"_main_loss_us"] += 20*b
        old[arm+"_us"] = old[arm+"_core_us"] + 47*b
    return key, row, old, events


class GridProjection(unittest.TestCase):
    def test_choose_native_after_interpolating_each_arm(self):
        ref = anchors()
        for b, source, serial, best, arm in [(1, "measured", 1800, 1600, "pipeline"),
                                             (2, "interpolated", 2700, 2500, "batched"),
                                             (4, "measured", 4500, 3500, "batched"),
                                             (16, "extrapolated", 15300, 9500, "batched")]:
            row = grid.native((*KEY, b), ref)
            self.assertEqual((row["native_source"], row["native_us"], row["native_arm"]),
                             (source, serial, "serial"))
            self.assertEqual((row["best_native_us"], row["best_native_arm"]), (best, arm))
        ref[*KEY, 1]["best_native_arm"] = "serial"
        with self.assertRaises(ValueError):
            grid.native((*KEY, 1), ref)

    def test_one_control_charge_and_loss_partition(self):
        key, model, old, events = example(2)
        grid.audit_timeline(key, model, events)
        row = grid.compare(grid.native(key, anchors()), model, old, LAYOUT, CONTROL, 800)
        self.assertEqual((row["serial_us"], row["async_us"]), (3003, 2603))
        self.assertEqual(tuple(row[k] for k in grid.RATIOS), (2700/3003, 3003/2603, 2700/2603, 2500/2603))
        self.assertEqual((row["fallback_us"], row["old_allowance_us"], row["submit_only_us"],
                          row["control_p95_us"]), (2633, 2664, 2601, 2607))
        loss, = grid.losses(row)
        self.assertEqual((loss["reference"], loss["arm"], loss["deficit_us"]),
                         ("best_native", "batched", 103))
        self.assertEqual((loss["exposed_gaps_us"], loss["main_increment_us"], loss["control_us"],
                          loss["reference_budget_above_solo_main_us"]), (500, 100, 3, 500))

    def test_solo_calibration_and_secondary_probe(self):
        key, model, old, events = example(1)
        grid.audit_timeline(key, model, events)
        row = grid.compare(grid.native(key, anchors()), model, old, LAYOUT, CONTROL, 800)
        self.assertEqual(row["serial_over_async"], 1)
        solo = grid.solo(row, LAYOUT)
        self.assertEqual((solo["calibrated_us"], solo["v6_us"], solo["v7_us"]), (1000, 1020, 1000))
        self.assertEqual((solo["v6_error_pct"], solo["v7_error_pct"]), (2, 0))
        self.assertAlmostEqual(solo["probe_delta_pct"], 5)

    def test_reject_mismatched_provenance_and_control(self):
        key, model, old, _ = example(2)
        for name in ("board", "sha256", "trace_board", "trace_sha256", "scenario", "model_version",
                     "dispatch_us", "main_floor_us"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                changed = dict(model, **{name: 99})
                grid.compare(grid.native(key, anchors()), changed, old, LAYOUT, CONTROL, 800)

    def test_reject_broken_handoffs_and_resource_accounting(self):
        key, model, _, events = example(2)
        for arm, field in (("serial", "scan_us"), ("async", "joined_us"), ("async", "consume_us"),
                           ("async", "complete_us"), ("async", "prepared_us")):
            changed = deepcopy(events)
            changed[*key, "nominal", arm, 1][field] += .01
            with self.subTest(field=field), self.assertRaises(ValueError):
                grid.audit_timeline(key, model, changed)
        for invalid in (-1, float("nan"), float("inf")):
            changed = deepcopy(events)
            changed[*key, "nominal", "async", 1]["scan_us"] = invalid
            with self.subTest(scan=invalid), self.assertRaises(ValueError):
                grid.audit_timeline(key, model, changed)
            with self.subTest(peak=invalid), self.assertRaises(ValueError):
                grid.audit_timeline(key, dict(model, async_peak_l2=invalid), events)
        for field in ("prepare_us", "conversion_us", "async_peak_l2", "serial_peak_dram", "async_core_us",
                      "serial_main_loss_us", "async_stores", "async_main_l2", "serial_scan_dram",
                      "serial_us", "async_main_loss_us", "serial_overlap_us", "async_main_busy_us",
                      "id_write_bytes", "async_first_us", "serial_index_to_visible_us"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                grid.audit_timeline(key, dict(model, **{field: model[field]+1}), events)


if __name__ == "__main__":
    unittest.main()
