"""CPU-only checks using synthetic GPU records, with no archived timings."""

import hashlib
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lite.shortlist import check_topk, save_ids
from measurements import OFFSETS, SEEDS, Batch, Probe, ax_times, full_times, timing, verify_inputs
from run import aggregate, compose, links, stress, validate
from schedule import MHZ, decode, intervals


class Inputs(unittest.TestCase):
    def test_both_manifest_formats_and_incomplete_file_list(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "out").mkdir()
            (root / "out/one.json").write_bytes(b"{}")
            inventory = root / "SHA256SUMS"
            for prefix in ("./", ""):
                inventory.write_text(
                    hashlib.sha256(b"{}").hexdigest() + "  " + prefix + "out/one.json\n"
                )
                verify_inputs(root)
            (root / "out/two.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Missing measurements"):
                verify_inputs(root)
            inventory.write_text("")
            with self.assertRaises(ValueError):
                verify_inputs(root)

    def test_chronological_and_causal(self):
        delta = np.ones((1024, 2048), dtype="<u2")
        delta[:, 0] = 0
        np.testing.assert_array_equal(decode(delta, 32768)[0], np.arange(2048))
        delta[4, 0] = 32768 - 1023 + 4 - 2047
        with self.assertRaisesRegex(ValueError, "noncausal"):
            decode(delta, 32768)
        delta[4, 0] = delta[17, 2] = 0
        with self.assertRaisesRegex(ValueError, "duplicate"):
            decode(delta, 32768)

    def test_selector_score_order_and_id_ties(self):
        # The large future score cannot win the first row. Higher IDs win ties.
        scores = np.array([[1, 1, 1, 1, 10], [1, 0, 2, 1, -1]], dtype="<f4")
        winners = np.array([[2, 3], [2, 3]], dtype="<i4")
        check_topk(scores, winners)
        for malformed in (winners[:, 0], winners[:, :0], winners[:1]):
            with self.assertRaises(ValueError):
                check_topk(scores, malformed)
        with self.assertRaisesRegex(ValueError, "Wrong Top-K"):
            check_topk(scores, np.array([[1, 3], [2, 3]], dtype="<i4"))
        with self.assertRaisesRegex(ValueError, "Wrong Top-K"):
            check_topk(scores, np.array([[2, 3], [0, 3]], dtype="<i4"))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            check_topk(scores, np.array([[2, 4], [2, 3]], dtype="<i4"))
        scores[1, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            check_topk(scores, winners)

    def test_large_first_id_round_trip(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "ids.npz"
            ids = np.tile(np.arange(65536, 65536 + 2048, dtype="<i4"), (1024, 1))
            record = save_ids(out, ids)
            self.assertEqual(record["dtype"], "<u4")
            with np.load(out, allow_pickle=False) as source:
                np.testing.assert_array_equal(decode(source["delta"], 131072), ids)

    def test_verified_timings(self):
        for samples in ([2] * 8, [3] * 9, [0] + [2] * 8, [2] * 8 + [float("nan")]):
            with self.assertRaises(ValueError):
                timing(dict(samples_us=samples, us=2))
        samples = [dict(pair=i, arm=arm, unmarked_us=1) for i in range(21) for arm in ("a", "b")]
        row = dict(verified=True, inputs_verified=True, pairs=21, batch=1, samples=samples)
        self.assertEqual(ax_times(row, 1, ("a", "b")), {"a": 1, "b": 1})
        samples[-1]["pair"] = 0
        with self.assertRaisesRegex(ValueError, "Missing paired"):
            ax_times(row, 1, ("a", "b"))

    def test_graph_identity(self):
        endpoint = dict(seed=0, token_sha256="abc", logit_sha256="xyz", token_ids=[1])
        clock = dict(blocks_us=[[2] * 3] * 3, samples_us=[2] * 9, median_us=2, logit_sha256="xyz")
        row = dict(endpoint, depth=27, fake=False, best="a", clocks=dict(common=clock, a=clock.copy()))
        self.assertEqual(full_times(row, endpoint, ["a"]), {"a": 2})
        row["clocks"]["a"]["logit_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Invalid full graph"):
            full_times(row, endpoint, ["a"])


class Accounting(unittest.TestCase):
    def test_timeline_conservation(self):
        grid = dict(scan=0, visible=1, joined=2, consume=3, complete=6)
        output = dict(
            timeline=[grid, dict(grid, consume=8, complete=10)],
            joins=2,
            completed_rows=2048,
            admissions=256,
            reused=False,
            cycles=10,
            wall_cycles=[13, 11, 10, 10],
            mixed_cycles=1,
        )
        ledger = intervals(output, 2, True)
        for k, v in dict(first=3, gaps=2, service=5, mixed=1, initial=13).items():
            self.assertAlmostEqual(ledger[k] * MHZ, v)
        with self.assertRaises(ValueError):
            intervals(output, 2, False)
        output["timeline"][1]["consume"] = 5
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            intervals(output, 2, True)

    def test_observed_and_replayed_winners_are_independent(self):
        p = Probe("lite", 65536, 4, 0, 1204, 1, 2, Path(), [])
        batch = Batch([p] * 27, {1204: (10, 20, 30, 40)}, {"a": 300, "b": 320}, 1, {"a": 510, "b": 410})
        layer = dict(
            layout=2,
            dispatch=1,
            v11=9,
            first=1,
            gaps=3,
            service=5,
            mixed=2,
            initial=20,
            repeat0=11,
            displaced=13,
        )
        serial = dict(layer, v11=12)
        (pair,) = compose(batch, [(serial, layer)] * 27)
        self.assertAlmostEqual(pair["native_ms"], 0.4)
        self.assertAlmostEqual(pair["async_ms"], (100 + 27 * (2 + 1 + 9)) / 1000)
        self.assertAlmostEqual(pair["serial_ms"], (100 + 27 * (2 + 1 + 12)) / 1000)
        self.assertAlmostEqual(pair["serial_x"] * pair["serial_over_async"], pair["speedup"])
        self.assertAlmostEqual(pair["speedup"], 0.4 / pair["async_ms"])
        graph = validate(batch, pair)
        self.assertEqual((graph["replay_policy"], graph["gpu_policy"]), ("a", "b"))
        self.assertAlmostEqual(graph["error_pct"], 100 * (400 / 410 - 1))
        self.assertAlmostEqual(graph["graph_numerator_x"], 0.41 / pair["async_ms"])

    def test_paired_medians_keep_both_ratios(self):
        pairs = []
        for (seed, offset), (gpu, sim) in zip(
            product(SEEDS, OFFSETS), [(50, 5), (5, 10), (30, 30)] * 3, strict=True
        ):
            pairs.append(
                dict(
                    model="ax",
                    n=131072,
                    b=8,
                    pp=32,
                    seed=seed,
                    offset=offset,
                    native_ms=gpu,
                    async_ms=sim,
                    speedup=gpu / sim,
                    serial_over_async=2 * gpu / sim,
                )
            )
        (row,) = aggregate(pairs)
        self.assertEqual(row["speedup"], 1)
        self.assertEqual(row["serial_over_async"], 2)
        self.assertNotEqual(row["speedup"], row["native_ms"] / row["async_ms"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(aggregate(pairs[:-1] + [pairs[0]]))

    def test_static_links_and_underestimation(self):
        self.assertEqual(links(8, 2048, 1), 0)
        self.assertAlmostEqual(links(8, 2048, 2), 0.0066 + 1000 * (32 / 1024) / 25)
        self.assertAlmostEqual(links(8, 7168, 32), 31 * links(8, 7168, 2))
        self.assertAlmostEqual(stress(120, 100, 0), 1.2)
        self.assertAlmostEqual(stress(120, 100, 85), 120 / 115)
        self.assertAlmostEqual(stress(120, 100, 100), 1.2 * 0.85)
        with self.assertRaises(ValueError):
            stress(120, 100, 101)


if __name__ == "__main__":
    unittest.main()
