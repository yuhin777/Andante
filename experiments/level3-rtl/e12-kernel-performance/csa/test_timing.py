"""Formula and provenance checks. Use the matrix to test actual RTL."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import matrix
import replay
import timing


def anchor(mode="idx", serial=False, cores=2, history=32768, rows=4, attn_batches=None):
    # Both harts have the same durations. Hart 1 begins three edges later.
    harts = []
    for h in range(cores):
        a, b = (dict(live=j, publish_control=control, topk=80, score_select=60,
                     scan_events={"dot": {"first": 10, "last": 521}},
                     attention_done=900, publication=880)
                for j, control in ((8191, 25), (8191 + (h % 2), 5)))
        b["gap"] = 200
        harts.append(dict(first_dot=100+h*3, fill=120, drain=150, rows=[a, b]))
    meta = dict(cores=cores, history=history, rows=rows, mode=mode, serial=serial,
                workers=4, index_only=False, ties=False, staged=False, rescan=False, enable_idx=False,
                hashes={"input.bin": "same"}, fixture="oracle", sources={}, executable=mode)
    if attn_batches is not None:
        meta["attn_batches"] = attn_batches
    return dict(name="anchor", meta=meta,
                first=100, harts=harts, sparse=473, launch=600, consumer_sha256="same")


def write_synthetic_run(root, name, *, mode="native", cores=2, history=32768, rows=4,
                        serial=False, index_only=False, enable_idx=False,
                        attn_batches=1, include_attn_batches=True, k16_override=None,
                        launch_cycles=2000):
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    batches = attn_batches if include_attn_batches else 4
    full = not index_only
    p = 2 if cores == 2 else 4
    active = min(cores, rows)
    code = b"\x00" * 32768
    (run_dir / "code.bin").write_bytes(code)
    (run_dir / "check.log").write_text(
        f"PASS {mode} {history} {rows} {cores} {'full' if full else 'index'} dense\n"
    )
    events_lines = []
    hashes = {"code.bin": hashlib.sha256(code).hexdigest(), "input.bin": f"shared_input_{rows}"}
    for h in range(cores):
        scores_bytes = b""
        copies_bytes = b""
        (run_dir / f"scores{h}.bin").write_bytes(scores_bytes)
        (run_dir / f"copies{h}.bin").write_bytes(copies_bytes)
        hashes[f"scores{h}.bin"] = hashlib.sha256(scores_bytes).hexdigest()
        hashes[f"copies{h}.bin"] = hashlib.sha256(copies_bytes).hexdigest()
        if h >= active:
            events_lines.append("H " + " ".join(map(str, [h] + [0] * len(timing.HART))))
            events_lines.append("O " + " ".join(map(str, [h] + [0] * len(timing.OVERLAP))))
            continue
        live = [(history - rows + r + 1) // 4 for r in range(h, rows, cores)]
        t = len(live)
        k16 = k16_override if k16_override is not None else int(full) * t * 2 * 640 * 512 * (16 * batches) // (16 * p)
        k64 = 0
        idx_dots = 0
        if mode == "native":
            blocks = sum(timing.div(j, 64) for j in live)
            k64 = blocks * 8192 // p
        else:
            idx_dots = sum(timing.div(j, 16) * 32 * (64 // p) for j in live)
        first_dot = 10 + h
        cursor = first_dot
        for i, j in enumerate(live):
            if mode == "native":
                b = timing.div(j, 64)
                events_lines.append(f"E {cursor} {h} 0 csa_native " + " 0" * 11)
                events_lines.append(f"E {cursor + 5} {h} 0 csa_producer " + " 0" * 11)
                for blk in range(b):
                    events_lines.append(f"E {cursor + 10 + blk} {h} 0 csa_mma_block " + " 0" * 11)
                    for w in range(4):
                        events_lines.append(f"E {cursor + 12 + blk} {h} {w + 1} csa_reduce_block " + " 0" * 11)
                events_lines.append(f"E {cursor + 20 + b} {h} 0 csa_producer_done " + " 0" * 11)
                for w in range(4):
                    events_lines.append(f"E {cursor + 25 + b} {h} {w + 1} csa_reduce_done " + " 0" * 11)
                events_lines.append(f"E {cursor + 30 + b} {h} 0 csa_scores_ready " + " 0" * 11)
                events_lines.append(f"E {cursor + 35 + b} {h} 0 csa_topk " + " 0" * 11)
                events_lines.append(f"E {cursor + 45 + b} {h} 0 csa_selected " + " 0" * 11)
                export_t = cursor + 50 + b
                events_lines.append(f"E {export_t} {h} 0 csa_export " + " 0" * 11)
            else:
                g = timing.div(j, 16)
                m = timing.div(j, 256)
                admit = cursor
                dot0 = admit + 1
                dot1 = dot0 + g - 1
                rank1 = dot1 + 2
                merge1 = rank1 + 1
                grant0 = merge1 + 1
                ack1 = grant0 + 5
                arrival = ack1
                events_lines.append(f"E {admit} {h} 0 csa_submit " + " 0" * 11)
                vals = [
                    (rank1 - 1, rank1, j),
                    (dot0, rank1, 72 + 17 * g),
                    (dot0, dot1, 72 + 17 * g),
                    (ack1, arrival, 1),
                    (grant0 + 1, ack1, 16),
                    (grant0, ack1 - 1, 16),
                    (merge1 - 1, merge1, m),
                    (merge1 - 1, merge1, m),
                    (dot0, dot1, 17 * g),
                    (admit, admit, 1),
                    (dot0, dot1, g * 32 * (64 // p)),
                ]
                flat = [x for span in vals for x in span]
                events_lines.append(f"X {h} {i} " + " ".join(map(str, flat)))
                pub_t = arrival + (20 if i == 0 and t > 1 and not serial else 0)
                export_t = pub_t + (25 if i == 0 and t > 1 and not serial else 5)
                events_lines.append(f"E {pub_t} {h} 0 csa_published " + " 0" * 11)
                events_lines.append(f"E {export_t} {h} 0 csa_export " + " 0" * 11)
            if full:
                attn_start = export_t + 5
                events_lines.append(f"E {attn_start} {h} 0 csa_attention " + " 0" * 11)
                cur = attn_start + 10
                for _ in range(batches):
                    events_lines.append(f"E {cur} {h} 0 csa_qk " + " 0" * 11)
                    events_lines.append(f"E {cur + 20} {h} 0 csa_softmax " + " 0" * 11)
                    events_lines.append(f"E {cur + 35} {h} 0 csa_pv " + " 0" * 11)
                    events_lines.append(f"E {cur + 60} {h} 0 csa_output " + " 0" * 11)
                    cur += 75
                events_lines.append(f"E {cur} {h} 0 csa_attention_done " + " 0" * 11)
                events_lines.append(f"E {cur + 2} {h} 0 csa_row_done " + " 0" * 11)
                # A lookahead job starts before the current attention. The other
                # two schedules start the next producer only after it finishes.
                cursor = attn_start - 1 if mode == "idx" and not serial else cur + 10
                last_store = cur - 1
            else:
                events_lines.append(f"E {export_t + 5} {h} 0 csa_row_done " + " 0" * 11)
                cursor = export_t + 10
                last_store = 0
        h_vals = dict.fromkeys(timing.HART, 0)
        h_vals.update(k64=k64, k16=k16, idx_dots=idx_dots, first_dot=first_dot, last_store=last_store)
        events_lines.append("H " + " ".join(map(str, [h] + [h_vals[k] for k in timing.HART])))
        events_lines.append("O " + " ".join(map(str, [h] + [0] * len(timing.OVERLAP))))
    events_lines.append(f"TOTAL {launch_cycles} 0 0 0 0")
    events_text = "\n".join(events_lines) + "\n"
    (run_dir / "events.log").write_text(events_text)
    hashes["events.log"] = hashlib.sha256(events_text.encode()).hexdigest()
    hashes["check.log"] = hashlib.sha256((run_dir / "check.log").read_bytes()).hexdigest()
    meta = dict(
        cores=cores, history=history, rows=rows, mode=mode, serial=serial,
        workers=4, index_only=index_only, ties=False, staged=False, rescan=False,
        enable_idx=enable_idx, status="pass",
        hashes=hashes, fixture="oracle", sources={},
        config=f"c{cores}i{int(mode == 'idx' or enable_idx)}",
        executable=f"c{cores}i{int(mode == 'idx' or enable_idx)}",
    )
    if include_attn_batches:
        meta["attn_batches"] = attn_batches
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    return run_dir


class TimingTests(unittest.TestCase):
    def test_calibration_selection(self):
        all_cases = dict(matrix.selected("all"))
        picks = dict(matrix.selected("calibration"))
        self.assertEqual(len(all_cases), 55)
        expected = {"native_edge", "idx_edge"}
        for cores, histories, lengths in ((1, (128,), (2, 3)), (2, (32, 128), (1, 4)),
                                           (4, (32, 128), (1, 8))):
            for history in histories:
                for rows in lengths:
                    for arm in (("native", "idx") if rows == 1 else ("native", "idx", "serial")):
                        expected.add(f"p{cores}q{rows}k{history}_{arm}")
        self.assertEqual(picks, {name: all_cases[name] for name in expected})
        data = dict(build_inventory=True, runs=[dict(name=n) for n in picks],
                    comparisons=[{}]*24, holdout=[dict(arm=a) for a in ("native", "idx", "serial")])
        matrix.check_calibration(data)
        for field in ("runs", "comparisons", "holdout"):
            with self.assertRaises(ValueError):
                matrix.check_calibration({**data, field: data[field][:-1]})

    def test_terminal_gap(self):
        for mode, serial in (("native", False), ("idx", True), ("idx", False)):
            x = anchor(mode, serial)
            self.assertEqual(timing.project(x, 4), x["sparse"])
            # Extra waves of X must pay for new submissions. The terminal
            # measured gap has no following submit instruction.
            delta = 20 if mode == "idx" and not serial else 0
            self.assertEqual(timing.project(x, 8), x["sparse"] + 2*(200+delta))

    def test_hidden_scan(self):
        x = anchor()
        # The earlier causal rows have fewer 16-Key groups. With the second
        # scan entirely hidden, only the isolated first fill can shrink.
        self.assertEqual(timing.project(x), x["sparse"] + 62*220 - 2)
        for h in x["harts"]:
            h["rows"][1]["publication"] = 950
        self.assertLess(timing.project(x), x["sparse"] + 62*220 - 2)

    def test_pairing(self):
        b, s, x = anchor("native"), anchor(serial=True), anchor()
        self.assertEqual(len(timing.compare([b, s, x])), 3)
        for field in ("hashes", "sources", "fixture", "executable"):
            wrong = deepcopy(s)
            wrong["meta"][field] = ({"input.bin": "different"}
                                    if field in ("hashes", "sources") else "different")
            with self.assertRaises(ValueError):
                timing.compare([b, wrong, x])
        x["consumer_sha256"] = "different"
        with self.assertRaises(ValueError):
            timing.compare([b, x])

    def test_summarize_attn_batches_and_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b1 = timing.summarize(write_synthetic_run(
                root, "b1_native", mode="native", cores=2, rows=4, attn_batches=1))
            self.assertEqual(b1["meta"]["attn_batches"], 1)
            self.assertEqual(b1["harts"][0]["k16"], 2 * 2 * 640 * 512 * 16 // (16 * 2))
            row0 = b1["harts"][0]["rows"][0]
            self.assertEqual((row0["translation"], row0["qk"], row0["softmax"], row0["pv"], row0["output"]),
                             (10, 20, 15, 25, 15))
            self.assertEqual(row0["attention"], 85)

            # Archived run.json without "attn_batches" defaults cleanly to 4 batches.
            legacy = timing.summarize(write_synthetic_run(
                root, "legacy_b4", mode="native", cores=1, rows=1, include_attn_batches=False))
            self.assertEqual(legacy["harts"][0]["k16"], 2 * 640 * 512 * 64 // (16 * 4))
            lrow = legacy["harts"][0]["rows"][0]
            self.assertEqual((lrow["qk"], lrow["softmax"], lrow["pv"], lrow["output"]),
                             (80, 60, 100, 60))

            # Mismatched K16 count for attn_batches=1 is rejected.
            bad_k16 = write_synthetic_run(
                root, "bad_k16", mode="native", cores=2, rows=4, attn_batches=1,
                k16_override=2 * 2 * 640 * 512 * 64 // (16 * 2))
            with self.assertRaises(ValueError):
                timing.summarize(bad_k16)

    def test_attn_batches_isolation(self):
        b1_b = anchor("native", attn_batches=1)
        b1_s = anchor("idx", serial=True, attn_batches=1)
        b1_x = anchor("idx", serial=False, attn_batches=1)
        b4_b = anchor("native", attn_batches=4)
        b4_x = anchor("idx", serial=False, attn_batches=4)
        legacy_x = anchor("idx", serial=False, attn_batches=None)

        # Different attn_batches never mix.
        self.assertEqual(timing.compare([b1_b, b4_x]), [])
        self.assertEqual(timing.compare([b1_b, legacy_x]), [])
        # Legacy run.json without "attn_batches" pairs with attn_batches=4.
        paired_legacy = timing.compare([b4_b, legacy_x])
        self.assertEqual(len(paired_legacy), 3)
        self.assertTrue(all(item["attn_batches"] == 4 for item in paired_legacy))

        # Both batch counts coexist in one report with distinct grouping keys.
        both = timing.compare([b1_b, b1_s, b1_x, b4_b, b4_x])
        self.assertEqual(len(both), 6)
        self.assertEqual({item["attn_batches"] for item in both}, {1, 4})

    def test_holdout_attn_batches_1_and_isolation(self):
        # 1-core Q=2 -> Q=3 holdout projection with attn_batches=1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rows in (2, 3):
                for arm, mode, serial in (("native", "native", False),
                                         ("serial", "idx", True),
                                         ("idx", "idx", False)):
                    write_synthetic_run(
                        root, f"p1q{rows}k32_b1_{arm}",
                        mode=mode, cores=1, history=32768, rows=rows, serial=serial, attn_batches=1)
            # An unmatched attn_batches=4 run at the same 1-core Q=3 geometry must not mix.
            write_synthetic_run(
                root, "p1q3k32_b4_native",
                mode="native", cores=1, history=32768, rows=3, serial=False, attn_batches=4)
            report = timing.analyze(root)
            self.assertEqual(
                {(h["arm"], h["history"], h["attn_batches"]) for h in report["holdout"]},
                {("native", 32768, 1), ("serial", 32768, 1), ("idx", 32768, 1)},
            )
            anchor_idx = next(r for r in report["runs"] if r["name"] == "p1q2k32_b1_idx")
            self.assertEqual(timing.project(anchor_idx, target=3),
                             next(h["predicted"] for h in report["holdout"] if h["arm"] == "idx"))

            # Verify no pairing occurs when Q=2 is b1 and Q=3 is only b4.
            iso_root = root / "isolated"
            iso_root.mkdir()
            write_synthetic_run(iso_root, "p1q2k32_b1_native", mode="native", cores=1,
                                history=32768, rows=2, attn_batches=1)
            write_synthetic_run(iso_root, "p1q3k32_b4_native", mode="native", cores=1,
                                history=32768, rows=3, attn_batches=4)
            self.assertEqual(timing.analyze(iso_root)["holdout"], [])

    def test_balance_selection_and_checks(self):
        cases = list(matrix.selected("balance"))
        common = "49152 --cores 2 --rows 4"
        self.assertEqual([spec for _, spec in cases], [
            f"native {common} --attn-batches 1", f"idx {common} --serial --attn-batches 1",
            f"idx {common} --attn-batches 1"])
        runs = []
        for name, spec in cases:
            run = anchor(spec.split()[0], "--serial" in spec, history=49152, attn_batches=1)
            run["name"] = name
            runs.append(run)
        data = dict(runs=runs, comparisons=timing.compare(runs), build_inventory=True)
        matrix.check_balance(data)
        with self.assertRaises(ValueError):
            matrix.check_balance({**data, "comparisons": timing.compare(runs[::2])})
        data["comparisons"][0]["history"] = 32768
        with self.assertRaises(ValueError):
            matrix.check_balance(data)

    def test_trimmed_selection_and_checks(self):
        trimmed = dict(matrix.selected("trimmed"))
        trimmed_4c = dict(matrix.selected("trimmed-4c"))
        self.assertEqual(len(trimmed), 28)
        self.assertEqual(len(trimmed_4c), 18)
        self.assertEqual(trimmed["p2_d4"], "native 32768 --cores 2 --index-only")
        self.assertEqual(trimmed["p2_d4_idx"], "native 32768 --cores 2 --index-only --enable-idx")
        self.assertEqual(trimmed["p2q4k32_b1_serial"],
                         "idx 32768 --cores 2 --rows 4 --serial --attn-batches 1")
        self.assertEqual(trimmed["p1q3k32_b1_idx"],
                         "idx 32768 --cores 1 --rows 3 --attn-batches 1")
        self.assertEqual(trimmed_4c["p4q8k32_b1_serial"],
                         "idx 32768 --cores 4 --rows 8 --serial --attn-batches 1")

        # Exercise `matrix.py --suite trimmed --plan` and `--suite trimmed-4c --plan`.
        csa_dir = Path(matrix.__file__).resolve().parent
        plan_2c = subprocess.check_output(
            [sys.executable, str(csa_dir / "matrix.py"), "/tmp/b", "/tmp/r",
             "--suite", "trimmed", "--plan"], text=True).splitlines()
        plan_4c = subprocess.check_output(
            [sys.executable, str(csa_dir / "matrix.py"), "/tmp/b", "/tmp/r",
             "--suite", "trimmed-4c", "--plan"], text=True).splitlines()
        self.assertEqual(len(plan_2c), 28)
        self.assertEqual(len(plan_4c), 18)

        runs = []
        for name in trimmed:
            entry = dict(name=name)
            if name in ("p2_d4", "p2_d4_idx"):
                entry.update(launch=1234, first=10)
            runs.append(entry)
        comparisons = [
            dict(cores=c, history=32768, rows=r, attn_batches=1, metric=m)
            for c, r, metrics in (
                (1, 2, ("launch", "sparse")),
                (1, 3, ("launch", "sparse")),
                (2, 1, ("launch", "sparse")),
                (2, 4, ("launch", "sparse")),
                (2, 128, ("projection",)),
            )
            for m in metrics
        ]
        holdout = [dict(arm=a, history=32768, attn_batches=1) for a in ("native", "serial", "idx")]
        data = dict(build_inventory=True, runs=runs, comparisons=comparisons, holdout=holdout)
        matrix.check_trimmed(data)

        for field in ("runs", "comparisons", "holdout"):
            with self.assertRaises(ValueError):
                matrix.check_trimmed({**data, field: data[field][:-1]})
        bad_idle = deepcopy(data)
        next(r for r in bad_idle["runs"] if r["name"] == "p2_d4_idx")["launch"] = 1235
        with self.assertRaises(ValueError):
            matrix.check_trimmed(bad_idle)
        wrong_batches = deepcopy(data)
        wrong_batches["comparisons"][0]["attn_batches"] = 4
        with self.assertRaises(ValueError):
            matrix.check_trimmed(wrong_batches)

        # Verify trimmed-4c checker too.
        runs_4c = []
        for name in trimmed_4c:
            entry = dict(name=name)
            if name in ("p4_d4", "p4_d4_idx"):
                entry.update(launch=1500, first=12)
            runs_4c.append(entry)
        comps_4c = [
            dict(cores=4, history=32768, rows=r, attn_batches=1, metric=m)
            for r, metrics in ((1, ("launch", "sparse")), (8, ("launch", "sparse")), (128, ("projection",)))
            for m in metrics
        ]
        data_4c = dict(build_inventory=True, runs=runs_4c, comparisons=comps_4c, holdout=[])
        matrix.check_trimmed_4c(data_4c)
        bad_4c = deepcopy(data_4c)
        next(r for r in bad_4c["runs"] if r["name"] == "p4_d4_idx")["launch"] = 1501
        with self.assertRaises(ValueError):
            matrix.check_trimmed_4c(bad_4c)

    def test_replay_attn_batches_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = root / "build"
            (build / "c2i0" / "obj").mkdir(parents=True)
            (build / "c2i0" / "obj" / "Vtb_csa").write_bytes(b"sim")
            (build / "fixture").write_bytes(b"host")

            def invoke(argv, name):
                out = root / name
                seen = []

                def fake_run(cmd, **kwargs):
                    seen.append(cmd)
                    if Path(cmd[0]).name == "image.sh":
                        (out / "code.bin").write_bytes(b"\x00" * 32768)
                    elif cmd[1] == "prepare":
                        (out / "input.bin").write_bytes(b"in")
                    elif Path(cmd[0]).name == "Vtb_csa":
                        (out / "output.bin").write_bytes(b"out")
                        for h in range(2):
                            (out / f"scores{h}.bin").write_bytes(b"")
                            (out / f"copies{h}.bin").write_bytes(b"")

                with mock.patch.object(sys, "argv", ["replay.py", str(build), str(out), *argv]), \
                        mock.patch.object(replay.subprocess, "run", side_effect=fake_run):
                    replay.main()
                return seen, json.loads((out / "run.json").read_text())

            cmds_b4, meta_b4 = invoke(["native", "32768", "--cores", "2", "--rows", "4"], "run_b4")
            self.assertEqual(meta_b4["attn_batches"], 4)
            self.assertNotIn("-DATTN_BATCHES=4", cmds_b4[0])
            self.assertEqual(len(cmds_b4[1]), 8)
            self.assertEqual(len(cmds_b4[3]), 8)

            cmds_b1, meta_b1 = invoke(
                ["native", "32768", "--cores", "2", "--rows", "4", "--attn-batches", "1"], "run_b1")
            self.assertEqual(meta_b1["attn_batches"], 1)
            self.assertIn("-DATTN_BATCHES=1", cmds_b1[0])
            self.assertEqual(cmds_b1[1][-1], "1")
            self.assertEqual(cmds_b1[3][-1], "1")

    def test_timing_summary_printing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode, serial, name in (("native", False, "b"), ("idx", False, "x")):
                write_synthetic_run(root, name, mode=mode, cores=2, rows=4, serial=serial, attn_batches=1)
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", ["timing.py", str(root)]), \
                    mock.patch.object(sys, "stdout", buf):
                timing.main()
            out = buf.getvalue()
            self.assertIn("batches 1", out)

            root4 = root / "b4"
            root4.mkdir()
            for mode, serial, name in (("native", False, "b"), ("idx", False, "x")):
                write_synthetic_run(root4, name, mode=mode, cores=2, rows=4, serial=serial,
                                    include_attn_batches=False)
            buf4 = io.StringIO()
            with mock.patch.object(sys, "argv", ["timing.py", str(root4)]), \
                    mock.patch.object(sys, "stdout", buf4):
                timing.main()
            self.assertNotIn("batches", buf4.getvalue())


if __name__ == "__main__":
    unittest.main()
