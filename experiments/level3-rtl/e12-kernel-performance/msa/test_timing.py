"""Formula, scan-count, isolation, and matrix validation tests for MSA (mode=0)."""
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


def write_synthetic_msa_run(root, name, *, mode="native", cores=2, blocks=128, rows=8,
                            jobs=4, serial=False, index_only=False, enable_idx=False,
                            distinct_kv=False, k_sel=4, include_k_sel=True,
                            k16_override=None, launch_cycles=20000, ties=False):
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    full = not index_only
    p = 2 if cores == 2 else 4
    active = min(cores, jobs)
    code = b"\x00" * 32768
    (run_dir / "code.bin").write_bytes(code)
    (run_dir / "check.log").write_text(
        f"PASS {mode} {blocks} {rows} {cores} {jobs} {'full' if full else 'index'} "
        f"{'ties' if ties else 'dense'} {'distinct' if distinct_kv else 'shared'} ksel={k_sel}\n"
    )
    events_lines = []
    hashes = {"code.bin": hashlib.sha256(code).hexdigest(), "input.bin": f"in_{distinct_kv}"}

    for h in range(cores):
        (run_dir / f"scores{h}.bin").write_bytes(b"")
        (run_dir / f"copies{h}.bin").write_bytes(b"")
        hashes[f"scores{h}.bin"] = hashlib.sha256(b"").hexdigest()
        hashes[f"copies{h}.bin"] = hashlib.sha256(b"").hexdigest()
        if h >= active:
            events_lines.append("H " + " ".join(map(str, [h] + [0] * len(timing.HART))))
            events_lines.append("O " + " ".join(map(str, [h] + [0] * len(timing.OVERLAP))))
            continue

        job_ids = list(range(h, jobs, cores))
        t = len(job_ids)
        live_keys = 128 * blocks
        k16 = (k16_override if k16_override is not None
               else int(full) * t * rows * k_sel * 64 * 256 // p)
        k64 = 0
        idx_dots = 0
        if mode == "native":
            k64 = t * 2 * live_keys * 8 * ((rows + 7) // 8) // p
        else:
            idx_dots = t * 2 * live_keys * ((rows + p - 1) // p)

        first_dot = (10 + h) if blocks > 0 else 0
        cursor = 10 + h
        next_admit = cursor
        last_store = 0
        for i, _ in enumerate(job_ids):
            if mode == "native":
                events_lines.append(f"E {cursor} {h} 0 msa_native " + " 0" * 11)
                events_lines.append(f"E {cursor + 5} {h} 0 msa_producer " + " 0" * 11)
                for blk in range(blocks):
                    events_lines.append(f"E {cursor + 10 + blk} {h} 0 msa_mma_block " + " 0" * 11)
                    events_lines.append(f"E {cursor + 11 + blk} {h} 1 msa_reduce_block " + " 0" * 11)
                if blocks > 0:
                    events_lines.append(f"E {cursor + 12 + blocks} {h} 1 msa_reduce_done " + " 0" * 11)
                events_lines.append(f"E {cursor + 15 + blocks} {h} 0 msa_topk " + " 0" * 11)
                events_lines.append(f"E {cursor + 20 + blocks} {h} 0 msa_selected " + " 0" * 11)
                events_lines.append(f"E {cursor + 25 + blocks} {h} 0 msa_producer_done " + " 0" * 11)
                export_t = cursor + 30 + blocks
                events_lines.append(f"E {export_t} {h} 0 msa_export " + " 0" * 11)
                events_lines.append(f"E {export_t + 3} {h} 0 msa_export_done " + " 0" * 11)
            else:
                admit = next_admit if (not serial and i > 0) else cursor
                exp_rows = (rows + 1) // 2
                if blocks == 0:
                    grant0 = admit + 2
                    ack1 = grant0 + exp_rows
                    arrival = ack1
                    vals = [
                        (0, 0, 0),
                        (0, 0, 0),
                        (0, 0, 0),
                        (ack1, arrival, 1),
                        (grant0, ack1, exp_rows),
                        (grant0, ack1, exp_rows),
                        (0, 0, 0),
                        (0, 0, 0),
                        (0, 0, 0),
                        (admit, admit, 1),
                        (0, 0, 0),
                    ]
                else:
                    groups = 8 * blocks
                    setup = ((rows + 7) & ~7) + ((rows + 15) >> 4)
                    chunks = (rows + p - 1) // p
                    dot0 = admit + 2
                    dot1 = dot0 + groups - 1
                    rank1 = dot1 + 2
                    merge1 = rank1 + 1
                    grant0 = merge1 + 1
                    ack1 = grant0 + exp_rows
                    arrival = ack1
                    vals = [
                        (rank1 - 1, rank1, blocks * rows),
                        (dot0, rank1, setup + 17 * groups),
                        (dot0, dot1, setup + 17 * groups),
                        (ack1, arrival, 1),
                        (grant0 + 1, ack1, exp_rows),
                        (grant0, ack1, exp_rows),
                        (merge1 - 1, merge1, blocks),
                        (merge1 - 1, merge1, blocks),
                        (dot0, dot1, 17 * groups),
                        (admit, admit, 1),
                        (dot0, dot1, groups * 32 * chunks),
                    ]
                events_lines.append(f"E {admit} {h} 0 msa_submit " + " 0" * 11)
                flat = [x for span in vals for x in span]
                events_lines.append(f"X {h} {i} " + " ".join(map(str, flat)))
                pub_t = max(arrival, cursor) + (15 if i == 0 and t > 1 and not serial else 0)
                if not serial and i + 1 < t:
                    next_admit = pub_t + 5
                export_t = pub_t + (20 if i == 0 and t > 1 and not serial else 5)
                events_lines.append(f"E {pub_t} {h} 0 msa_published " + " 0" * 11)
                events_lines.append(f"E {export_t} {h} 0 msa_export " + " 0" * 11)
                events_lines.append(f"E {export_t + 3} {h} 0 msa_export_done " + " 0" * 11)

            if full:
                attn_start = export_t + 5
                events_lines.append(f"E {attn_start} {h} 0 msa_attention " + " 0" * 11)
                cur = attn_start + 5
                for _ in range(rows):
                    events_lines.append(f"E {cur} {h} 0 msa_row_start " + " 0" * 11)
                    cur += 5
                    for _ in range(k_sel):
                        events_lines.append(f"E {cur} {h} 0 msa_qk " + " 0" * 11)
                        events_lines.append(f"E {cur + 10} {h} 0 msa_softmax " + " 0" * 11)
                        events_lines.append(f"E {cur + 20} {h} 0 msa_pv " + " 0" * 11)
                        events_lines.append(f"E {cur + 30} {h} 0 msa_combine " + " 0" * 11)
                        cur += 40
                    events_lines.append(f"E {cur} {h} 0 msa_output " + " 0" * 11)
                    cur += 10
                events_lines.append(f"E {cur} {h} 0 msa_attention_done " + " 0" * 11)
                events_lines.append(f"E {cur + 2} {h} 0 msa_row_done " + " 0" * 11)
                last_store = cur - 1
                cursor = cur + 10
            else:
                events_lines.append(f"E {export_t + 5} {h} 0 msa_row_done " + " 0" * 11)
                cursor = export_t + 10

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
        cores=cores, blocks=blocks, rows=rows, jobs=jobs, mode=mode, serial=serial,
        index_only=index_only, ties=ties, enable_idx=enable_idx, distinct_kv=distinct_kv,
        status="pass", hashes=hashes, fixture="oracle", sources={},
        executable=f"c{cores}i{int(mode == 'idx' or enable_idx)}",
    )
    if include_k_sel:
        meta["k_sel"] = k_sel
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    return run_dir


def synthetic_anchor(mode="idx", serial=False, distinct_kv=False, k_sel=4):
    harts = []
    for h in range(2):
        a = dict(publish_control=25, gap=None)
        b = dict(publish_control=10, gap=200)
        harts.append(dict(first_dot=100 + h * 3, fill=120, drain=150, rows=[a, b]))
    meta = dict(
        cores=2, blocks=128, rows=8, jobs=4, mode=mode, serial=serial,
        index_only=False, ties=False, enable_idx=False, distinct_kv=distinct_kv,
        k_sel=k_sel, hashes={"input.bin": f"same_{distinct_kv}"}, fixture="oracle",
        sources={}, executable=f"c2i{int(mode == 'idx')}",
    )
    return dict(name=f"a_{mode}_{serial}", meta=meta, first=100, harts=harts,
                sparse=473, launch=600, consumer_sha256="same")


class MsaTimingTests(unittest.TestCase):
    def test_summarize_modes_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Full 2-core shared-KV IDX vs native, plus 1-core R=1/16 and b=0 edge.
            idx_full = timing.summarize(write_synthetic_msa_run(
                root, "idx_full", mode="idx", cores=2, blocks=128, rows=8, jobs=4, serial=False))
            self.assertEqual(idx_full["harts"][0]["k16"], 2 * 8 * 4 * 64 * 256 // 2)
            self.assertEqual(idx_full["harts"][0]["idx_dots"], 2 * 2 * 128 * 128 * (8 // 2))
            self.assertEqual(idx_full["harts"][0]["rows"][0]["qk"], 8 * 4 * 10)
            self.assertGreater(idx_full["harts"][0]["rows"][1]["scan_attention_intersection"], 0)

            ser_full = timing.summarize(write_synthetic_msa_run(
                root, "ser_full", mode="idx", cores=2, blocks=128, rows=8, jobs=4, serial=True))
            self.assertEqual(ser_full["harts"][0]["rows"][1]["scan_attention_intersection"], 0)

            nat_full = timing.summarize(write_synthetic_msa_run(
                root, "nat_full", mode="native", cores=2, blocks=128, rows=8, jobs=4))
            self.assertEqual(nat_full["harts"][0]["k64"], 2 * 2 * (128 * 128) * 8 // 2)
            self.assertEqual(nat_full["harts"][0]["rows"][0]["producer_span"], 10 + 128)
            self.assertEqual(nat_full["harts"][0]["rows"][0]["topk_span"], 5)
            self.assertEqual(nat_full["harts"][0]["rows"][0]["reduce_span"], 128 + 1)

            # b=0 index-only edge control, and J=1 idle hart check on 2/4 cores.
            zero_idx = timing.summarize(write_synthetic_msa_run(
                root, "zero_idx", mode="idx", cores=4, blocks=0, rows=1, jobs=1, index_only=True))
            self.assertEqual(len(zero_idx["harts"]), 1)
            self.assertEqual(zero_idx["harts"][0]["idx_dots"], 0)

            zero_nat = timing.summarize(write_synthetic_msa_run(
                root, "zero_nat", mode="native", cores=2, blocks=0, rows=1, jobs=1, index_only=True))
            self.assertEqual(len(zero_nat["harts"]), 1)
            self.assertEqual(zero_nat["harts"][0]["k64"], 0)

            dec_nat = timing.summarize(write_synthetic_msa_run(
                root, "dec_nat", mode="native", cores=2, blocks=128, rows=1, jobs=1))
            dec_idx = timing.summarize(write_synthetic_msa_run(
                root, "dec_idx", mode="idx", cores=2, blocks=128, rows=1, jobs=1))
            self.assertEqual(len(dec_nat["harts"]), 1)
            self.assertEqual(dec_nat["harts"][0]["k64"], 2 * (128 * 128) * 8 // 2)
            self.assertEqual(len(timing.compare([dec_nat, dec_idx])), 2)

            # Reject bad K16 count.
            bad_k16 = write_synthetic_msa_run(
                root, "bad_k16", mode="native", cores=2, blocks=128, rows=8, jobs=4, k16_override=123)
            with self.assertRaises(ValueError):
                timing.summarize(bad_k16)

    def test_pairing_and_distinct_kv_isolation(self):
        b_sh = synthetic_anchor("native", distinct_kv=False)
        s_sh = synthetic_anchor("idx", serial=True, distinct_kv=False)
        x_sh = synthetic_anchor("idx", serial=False, distinct_kv=False)
        x_di = synthetic_anchor("idx", serial=False, distinct_kv=True)
        x_k2 = synthetic_anchor("idx", serial=False, distinct_kv=False, k_sel=2)

        self.assertEqual(len(timing.compare([b_sh, s_sh, x_sh])), 2)
        self.assertEqual(timing.compare([b_sh, x_di]), [])
        self.assertEqual(timing.compare([b_sh, x_k2]), [])

        both = timing.compare([
            b_sh, x_sh,
            synthetic_anchor("native", distinct_kv=True), x_di,
        ])
        self.assertEqual(len(both), 4)
        self.assertEqual({row["distinct_kv"] for row in both}, {False, True})

        bad = deepcopy(x_sh)
        bad["consumer_sha256"] = "different"
        with self.assertRaises(ValueError):
            timing.compare([b_sh, bad])

    def test_projection_and_holdout_isolation(self):
        for mode, serial in (("native", False), ("idx", True), ("idx", False)):
            anc = synthetic_anchor(mode, serial)
            self.assertEqual(timing.project(anc, target=4), anc["sparse"])
            delta = 15 if mode == "idx" and not serial else 0
            self.assertEqual(timing.project(anc, target=6), anc["sparse"] + 200 + delta)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for jobs in (2, 3):
                for arm, mode, serial in (("native", "native", False),
                                          ("serial", "idx", True),
                                          ("idx", "idx", False)):
                    write_synthetic_msa_run(
                        root, f"p1r8b128j{jobs}_shared_{arm}",
                        mode=mode, cores=1, blocks=128, rows=8, jobs=jobs, serial=serial)
            # Distinct-KV 1-core Q=3 run must not interfere with shared holdout.
            write_synthetic_msa_run(
                root, "p1r8b128j3_distinct_native",
                mode="native", cores=1, blocks=128, rows=8, jobs=3, distinct_kv=True)
            report = timing.analyze(root)
            self.assertEqual(
                {(h["arm"], h["blocks"], h["rows"], h["k_sel"]) for h in report["holdout"]},
                {("native", 128, 8, 4), ("serial", 128, 8, 4), ("idx", 128, 8, 4)},
            )

    def test_trimmed_matrix_plans_and_checks(self):
        trimmed = dict(matrix.selected("trimmed"))
        trimmed_4c = dict(matrix.selected("trimmed-4c"))
        all_cases = dict(matrix.selected("all"))
        self.assertEqual(len(trimmed), 31)
        self.assertEqual(len(trimmed_4c), 8)
        self.assertEqual(len(all_cases), 39)
        self.assertEqual(trimmed["p2r1b64j4_idx_io"], "idx 64 --cores 2 --rows 1 --jobs 4 --index-only")
        self.assertEqual(trimmed["p2r8b32j4_native_io"], "native 32 --cores 2 --rows 8 --jobs 4 --index-only")
        self.assertEqual(trimmed["p2r8b128j4_idx_io"], "idx 128 --cores 2 --rows 8 --jobs 4 --index-only")
        self.assertEqual(trimmed["p2r1b128j1_shared_native"], "native 128 --cores 2 --rows 1 --jobs 1")
        self.assertEqual(trimmed["p2r1b128j2_distinct_idx"],
                         "idx 128 --cores 2 --rows 1 --jobs 2 --distinct-kv")
        self.assertEqual(trimmed["p2r8b64j4_native_idle_idx_io"],
                         "native 64 --cores 2 --rows 8 --jobs 4 --index-only --enable-idx")
        self.assertEqual(trimmed["p2r8b128j4_distinct_idx"],
                         "idx 128 --cores 2 --rows 8 --jobs 4 --distinct-kv")
        self.assertEqual(trimmed_4c["p4r8b128j8_distinct_serial"],
                         "idx 128 --cores 4 --rows 8 --jobs 8 --serial --distinct-kv")

        msa_dir = Path(matrix.__file__).resolve().parent
        plan_2c = subprocess.check_output(
            [sys.executable, str(msa_dir / "matrix.py"), "/tmp/b", "/tmp/r",
             "--suite", "trimmed", "--plan"], text=True).splitlines()
        plan_4c = subprocess.check_output(
            [sys.executable, str(msa_dir / "matrix.py"), "/tmp/b", "/tmp/r",
             "--suite", "trimmed-4c", "--plan"], text=True).splitlines()
        self.assertEqual(len(plan_2c), 31)
        self.assertEqual(len(plan_4c), 8)

        runs = []
        for name in trimmed:
            entry = dict(name=name)
            if name in ("p2r8b64j4_native_io", "p2r8b64j4_native_idle_idx_io"):
                entry.update(launch=1234, first=10)
            runs.append(entry)
        comparisons = [
            dict(cores=c, blocks=128, rows=r, jobs=j, distinct_kv=dkv, k_sel=4, metric=m)
            for c, r, j, dkv in (
                (1, 8, 2, False), (1, 8, 3, False),
                (2, 1, 1, False), (2, 1, 2, True),
                (2, 8, 4, False), (2, 8, 4, True),
            )
            for m in ("launch", "sparse")
        ]
        holdout = [dict(arm=a, blocks=128, rows=8, k_sel=4) for a in ("native", "serial", "idx")]
        data = dict(build_inventory=True, runs=runs, comparisons=comparisons, holdout=holdout)
        matrix.check_trimmed(data)

        for field in ("runs", "comparisons", "holdout"):
            with self.assertRaises(ValueError):
                matrix.check_trimmed({**data, field: data[field][:-1]})
        bad_idle = deepcopy(data)
        next(r for r in bad_idle["runs"] if r["name"] == "p2r8b64j4_native_idle_idx_io")["launch"] = 1235
        with self.assertRaises(ValueError):
            matrix.check_trimmed(bad_idle)

        runs_4c = []
        for name in trimmed_4c:
            entry = dict(name=name)
            if name in ("p4r8b64j8_native_io", "p4r8b64j8_native_idle_idx_io"):
                entry.update(launch=1500, first=12)
            runs_4c.append(entry)
        comps_4c = [
            dict(cores=4, blocks=128, rows=8, jobs=8, distinct_kv=dkv, k_sel=4, metric=m)
            for dkv in (False, True)
            for m in ("launch", "sparse")
        ]
        data_4c = dict(build_inventory=True, runs=runs_4c, comparisons=comps_4c, holdout=[])
        matrix.check_trimmed_4c(data_4c)
        bad_4c = deepcopy(data_4c)
        next(r for r in bad_4c["runs"] if r["name"] == "p4r8b64j8_native_idle_idx_io")["launch"] = 1501
        with self.assertRaises(ValueError):
            matrix.check_trimmed_4c(bad_4c)

    def test_replay_cli_and_summary_print(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = root / "build"
            (build / "c2i0" / "obj").mkdir(parents=True)
            (build / "c2i0" / "obj" / "Vtb_msa").write_bytes(b"sim")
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
                    elif Path(cmd[0]).name == "Vtb_msa":
                        (out / "output.bin").write_bytes(b"out")
                        for h in range(2):
                            (out / f"scores{h}.bin").write_bytes(b"")
                            (out / f"copies{h}.bin").write_bytes(b"")

                with mock.patch.object(sys, "argv", ["replay.py", str(build), str(out), *argv]), \
                        mock.patch.object(replay.subprocess, "run", side_effect=fake_run):
                    replay.main()
                return seen, json.loads((out / "run.json").read_text())

            cmds, meta = invoke(
                ["native", "128", "--cores", "2", "--rows", "8", "--jobs", "4", "--distinct-kv"],
                "run_dkv",
            )
            self.assertEqual((meta["jobs"], meta["distinct_kv"], meta["k_sel"]), (4, True, 4))
            self.assertIn("-DDISTINCT_KV=1", cmds[0])
            self.assertEqual(cmds[1][-3:], ["1", "0", "1"])

            with self.assertRaises(ValueError):
                invoke(["native", "64", "--cores", "2", "--jobs", "3"], "bad_jobs")

            sum_root = root / "summary"
            sum_root.mkdir()
            write_synthetic_msa_run(sum_root, "nat", mode="native", cores=2, blocks=128, rows=8, jobs=4)
            write_synthetic_msa_run(sum_root, "idx", mode="idx", cores=2, blocks=128, rows=8, jobs=4)
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", ["timing.py", str(sum_root)]), \
                    mock.patch.object(sys, "stdout", buf):
                timing.main()
            out_txt = buf.getvalue()
            self.assertIn("c2j4b128r8 shared", out_txt)
            self.assertIn("B/X=", out_txt)


if __name__ == "__main__":
    unittest.main()
