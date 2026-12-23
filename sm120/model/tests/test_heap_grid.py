"""Analytical service checks for the optional eight-window heap grid."""

from dataclasses import replace
import unittest

from sm120.model.frontend.heap import Config, publish
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, Grid, preload, simulate


def run_grid(*, grid, heap, **cfg):
    return simulate(**cfg, grid=replace(grid, heap=heap))


class HeapGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()

    def setUp(self):
        # Two requests on exactly one request's worth of producers. Align
        # Main 0's start with the end of scan 1 by choosing join = body.
        # Main saturates L2 on its own. The 128 simultaneous writers each
        # reserve 2 B/clock, leaving exactly 3/4 of L2 for Main.
        self.board = Board(128, 1000, 118, 1071, 136, 325, 852, 1024, 1024)
        self.prefix = 37

    def inputs(self, profile, main):
        b = self.board
        q, k = 8 * max(32, profile.heads) * 72, profile.k
        grid = Grid(8 * k * 4, b.dram_cycles, query_bytes=q, per_source=True)
        keys = 1088 * (k // 16 + 1)
        body = b.launch + max(preload(q // 32, b.dram_cycles, b.credits), 2 * k) + keys // 4
        # Eight count/scan/scatter operations, seven turnarounds, and
        # eight exports. The last writer is followed by one visibility wait.
        retirement = self.prefix + 8 * (9 * k + 130 + 2 * k) + 7 + grid.ack_cycles
        tiles = [(body, retirement, q + keys, main * 1024 // 128)] * 128
        return dict(engine=self.engine, board=b, profile=profile, records=tiles,
                    rest_us=main / b.mhz, batch=2, overlap=True, warm=0, epochs=1,
                    delivery=Delivery(0, 0, body), batch_barrier=True, grid=grid)

    def test_window_positions(self):
        for name in ("glm", "ax"):
            profile = CONTINUOUS_PROFILES[name]
            k = profile.k
            export = publish(Config(profile.heads, k), [k] * 8, self.prefix, self.board.dram_cycles)
            for row in range(8):
                with self.subTest(k=k, row=row):
                    # End Main halfway through a chosen write interval.
                    # Elapsed time contains full progress in seven or fewer
                    # gaps and 75% progress throughout the active writes.
                    sorting = (row + 1) * (9 * k + 130) + row
                    writing = row * 2 * k + k
                    elapsed = self.prefix + sorting + writing
                    main = elapsed - writing // 4
                    cfg = self.inputs(profile, main)
                    result = run_grid(**cfg, heap=True)
                    first, second = result["timeline"]
                    body, retire, reads, _ = cfg["records"][0]
                    self.assertEqual(export.windows[row], (elapsed - k, elapsed + k))
                    self.assertEqual(export.visible, retire)
                    self.assertAlmostEqual(first["visible"], body + retire)
                    self.assertAlmostEqual(second["scan"], first["visible"])
                    self.assertAlmostEqual(first["consume"], second["scan"] + body)
                    self.assertAlmostEqual(first["complete"] - first["consume"], elapsed)
                    self.assertAlmostEqual(second["visible"], second["scan"] + body + retire)
                    self.assertAlmostEqual(result["cycles"], second["visible"] + body + main)
                    self.assertAlmostEqual(result["consumer_pressure"], writing // 4)
                    self.assertAlmostEqual(result["stores"], 256 * cfg["grid"].id_bytes)
                    self.assertAlmostEqual(result["scan_l2"], 256 * reads, places=4)
                    self.assertAlmostEqual(result["main_l2"], 2 * main * 1024, places=4)
                    self.assertLessEqual(result["peak_l2"], 1 + 1e-10)

    def test_terminal_and_private_controls(self):
        profile = CONTINUOUS_PROFILES["mistral"]
        main = self.prefix + 9 * profile.k + 130 + profile.k
        cfg = self.inputs(profile, main)
        terminal = simulate(**cfg)
        self.assertEqual(terminal, run_grid(**cfg, heap=False))
        self.assertAlmostEqual(terminal["consumer_pressure"], 0)
        shifted = run_grid(**cfg, heap=True)
        # The extra wait on Main 0 fits in the gap before request 1 joins.
        self.assertGreater(shifted["consumer_pressure"], 0)
        self.assertAlmostEqual(shifted["cycles"], terminal["cycles"])
        self.assertAlmostEqual(shifted["stores"], terminal["stores"])
        cfg["grid"] = replace(cfg["grid"], private_ports=True)
        for heap in (False, True):
            private = run_grid(**cfg, heap=heap)
            self.assertAlmostEqual(private["cycles"], terminal["cycles"])
            self.assertAlmostEqual(private["consumer_pressure"], 0)
        cfg["grid"] = Grid(cfg["grid"].id_bytes, self.board.dram_cycles)
        legacy = simulate(**cfg)
        self.assertAlmostEqual(legacy["stores"], terminal["stores"])
        self.assertAlmostEqual(legacy["cycles"], terminal["cycles"])

    def test_whole_batch_changes_with_writer_placement(self):
        profile = CONTINUOUS_PROFILES["ax"]
        k = profile.k
        cfg = self.inputs(profile, 500000)
        # Start the first long Main halfway through row 0. The terminal
        # schedule charges all 8 rows against it, the new one charges 7.5.
        offset = self.prefix + 9 * k + 130 + k
        cfg["delivery"] = Delivery(0, 0, cfg["records"][0][0] + offset)
        terminal, rows = (run_grid(**cfg, heap=h) for h in (False, True))
        self.assertAlmostEqual(terminal["consumer_pressure"], 4 * k)
        self.assertAlmostEqual(rows["consumer_pressure"], 4 * k - k // 4)
        self.assertAlmostEqual(terminal["cycles"] - rows["cycles"], k // 4)

    def test_single_and_serial(self):
        cfg = self.inputs(CONTINUOUS_PROFILES["ax"], 3000)
        body, retirement, _, _ = cfg["records"][0]
        cfg["overlap"] = False
        for batch in (1, 2, 4):
            cfg["batch"] = batch
            single = body + retirement + cfg["delivery"].join_cycles + 3000
            for heap in (False, True):
                result = run_grid(**cfg, heap=heap)
                self.assertAlmostEqual(result["cycles"], batch * single)
                self.assertEqual(result["joins"], batch)
                self.assertEqual(result["completed_rows"], batch * 1024)

    def test_clear_in_wall_time(self):
        profile = CONTINUOUS_PROFILES["mistral"]
        # At latency 325, isolated Q takes 1662 clocks. Across 128 sites
        # these link rates stretch it to 3072, 4096 and 4608 respectively.
        for rate in (2048, 768, 576, 512):
            with self.subTest(rate=rate):
                self.board = replace(self.board, dram_cycles=325, l2_gbps=rate, dram_gbps=rate)
                cfg = self.inputs(profile, 3000)
                cfg["batch"] = 1
                r = run_grid(**cfg, heap=True)
                body, retirement, reads, _ = cfg["records"][0]
                query = cfg["grid"].query_bytes
                wall_q = max(1662, 128 * query / rate)
                elapsed = body + max(0, wall_q - 4096) + retirement
                self.assertAlmostEqual(r["timeline"][0]["visible"], elapsed)
                self.assertAlmostEqual(r["scan_pressure"], wall_q - 1662)
                self.assertAlmostEqual(r["scan_l2"], 128 * reads, places=4)
                self.assertAlmostEqual(r["scan_dram"], 128 * query, places=4)

    def test_clear_waiters_have_no_source_share(self):
        # Stagger two 64-site cohorts of request 1 by 2400 clocks.
        # During the second Q preload, the first cohort is still clearing:
        # its Q completed at 1662 but its K work cannot begin until 4096.
        self.board = replace(self.board, dram_cycles=325)
        cfg = self.inputs(CONTINUOUS_PROFILES["mistral"], 600)
        body, retirement, reads, main = cfg["records"][0]
        cfg["records"][64:] = [(body + 2400, retirement, reads, main)] * 64
        cfg["delivery"] = Delivery(0, 0, self.board.launch)
        r = run_grid(**cfg, heap=True)
        first, second = r["timeline"]
        self.assertAlmostEqual(first["consume"], second["scan"] + 2400 + self.board.launch)
        # Main's 128 sources share L2 with just 64 readers, so it obtains
        # 2/3 of the link. Including 64 silent sites would cost 1200 clocks.
        self.assertAlmostEqual(first["complete"] - first["consume"], 900)
        self.assertAlmostEqual(r["scan_l2"], 256 * reads, places=4)
        self.assertAlmostEqual(r["scan_dram"], 256 * cfg["grid"].query_bytes, places=4)

    def test_no_key_time_after_clear(self):
        self.board = replace(self.board, dram_cycles=325)
        cfg = self.inputs(CONTINUOUS_PROFILES["mistral"], 1000)
        _, retirement, reads, main = cfg["records"][0]
        cfg["records"][0] = (self.board.launch + 4096, retirement, reads, main)
        with self.assertRaisesRegex(RuntimeError, "invalid prefill"):
            run_grid(**cfg, heap=True)

    def test_reject_unsupported(self):
        cfg = self.inputs(CONTINUOUS_PROFILES["ax"], 1000)
        grid = cfg["grid"]
        for changes in (dict(grid=Grid(grid.id_bytes, grid.ack_cycles)),
                        dict(grid=replace(grid, query_bytes=32)), dict(batch_barrier=False)):
            with self.assertRaises(ValueError):
                run_grid(**(cfg | changes), heap=True)
        with self.assertRaises(ValueError):
            run_grid(**cfg, heap=1)
        for profile in (replace(cfg["profile"], rows=4), replace(cfg["profile"], k=1024)):
            cfg["records"] = [cfg["records"][0]] * (1024 // profile.rows)
            cfg["profile"] = profile
            cfg["grid"] = replace(grid, id_bytes=profile.rows * profile.k * 4)
            with self.assertRaises(ValueError):
                run_grid(**cfg, heap=True)

    def test_one_edge_short(self):
        cfg = self.inputs(CONTINUOUS_PROFILES["ax"], 1000)
        body, retirement, reads, main = cfg["records"][0]
        cfg["records"][-1] = (body, retirement - self.prefix, reads, main)
        run_grid(**cfg, heap=True)
        cfg["records"][-1] = (body, retirement - self.prefix - 1, reads, main)
        with self.assertRaisesRegex(RuntimeError, "invalid prefill"):
            run_grid(**cfg, heap=True)


if __name__ == "__main__":
    unittest.main()
