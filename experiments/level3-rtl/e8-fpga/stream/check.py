"""Small offline checks for measured completion boundaries. No hardware access."""
import unittest

from compare import compare
from fixtures import check_shape
from reduce import measure, timeline


def example(mode):
    # Artificial times, giving deliberately different scan and drain durations.
    seq = [("native"+c, 0) for c in "ABCDEF"]
    if mode == "mixed":
        seq = [("scanA", 4)] + [("mixed"+c, 4) for c in "ABCDE"] + [("attendF", 0)]
    if mode == "serial":
        seq = [(kind+c, rows) for c in "ABCDEF" for kind, rows in (("scan", 4), ("attend", 0))]
    lines = ["CASE requests=6 history=131072 heads=64 index=64 k=512 rows=4 "
             "bytes=138412032 watchdog=2000000000",
             "TRANSPORT XRT device=slot shell=xilinx_u250_gen3x16_xdma_shell_4_1 "
             f"image={mode} bank=0",
             "SETUP seconds=1", "H2D bytes=138412032 seconds=1"]
    t = 1
    for name, rows in seq:
        t += 7 if name == "scanA" else 9 if name.endswith("F") else 2
        lines.append(f"LAUNCH {name} rows={rows} error=0 addr=0 drain=197379 cycles=100 "
                     f"code_h2d_s=0.001 start_to_idle_s=0.5 completed_s={t} tile_row=0 id_head=0")
    return lines + ["D2H bytes=138412032 seconds=1",
                    f"WALL commands_s={t-1} data_to_data_s={t+2}",
                    f"PASS {mode} complete stream DDR image"]


def image(mode):
    return dict(verified=True, arm="andante" if mode == "mixed" else mode,
                mhz=40, bank=0, uuid=mode, interface="common")


class Checks(unittest.TestCase):
    def test_long_layouts(self):
        for profile, mib, cap in (("csa", 169, 24), ("glm", 555, 7),
                                  ("mistral", 746, 5), ("axk2", 746, 5),
                                  ("ernie", 1242, 3), ("kimi", 1242, 3), ("dots3", 1242, 3)):
            with self.subTest(profile=profile):
                for count in (1, 2, cap):
                    check_shape(profile, 1048576, count, count*mib << 20)
                for n, b, size in ((1048576, cap+1, (cap+1)*mib << 20),
                                   (1048576, cap, (cap*mib << 20)-64*cap),
                                   (1048577, 2, 2*mib << 20), (524288, 2, 2*mib << 20)):
                    with self.assertRaises(ValueError):
                        check_shape(profile, n, b, size)

    def test_long_launch(self):
        size = 3 * (1242 << 20)
        lines = ["CASE requests=3 history=1048576 heads=128 index=64 k=2048 rows=4 "
                 f"bytes={size} watchdog=12000000000", *example("mixed")[1:3],
                 f"H2D bytes={size} seconds=1", "PLAN one_mixed rows=12 ctas=4",
                 "LAUNCH one_mixed rows=12 error=0 addr=0 drain=197379 cycles=100 "
                 "code_h2d_s=0.001 start_to_idle_s=0.5 completed_s=2 tile_row=0 id_head=0 "
                 "ctas=4 releases=8 cta0=4 cta1=4",
                 f"D2H bytes={size} seconds=1", "WALL commands_s=1 data_to_data_s=3",
                 "PASS mixed complete stream DDR image"]
        self.assertEqual(measure(lines, "dots3", 40)["requests"], 3)
        with self.assertRaisesRegex(ValueError, "multi-command"):
            measure([s.replace("12000000000", "2000000000") for s in lines
                     if not s.startswith("PLAN ")], "dots3", 40)

    def test_one(self):
        fixture = dict(profile="csa", history=131072, requests=6,
                       request_bytes=23068672, input_sha256="fixture")
        runs = {}
        for mode, rows, ctas in (("native", 0, 17), ("serial", 24, 17), ("mixed", 24, 7)):
            arm = "native" if mode == "native" else "mixed"
            lines = example(arm)[:4]
            lines[0] = lines[0].replace("2000000000", "24000000000")
            lines += [f"PLAN one_{mode} rows={rows} ctas={ctas}",
                      f"LAUNCH one_{mode} rows={rows} error=0 addr=0 drain=197379 cycles=100 "
                      f"code_h2d_s=0.001 start_to_idle_s=0.5 completed_s=2 tile_row=0 id_head=0 "
                      f"ctas={ctas} releases={2*ctas} cta0={ctas} cta1={ctas}",
                      "D2H bytes=138412032 seconds=1", "WALL commands_s=1 data_to_data_s=3",
                      f"PASS {mode} complete stream DDR image"]
            runs[mode] = (lines, image(arm))
        result = compare(fixture, runs)
        self.assertNotIn("observed", result["speedup"])
        self.assertNotIn("requests_per_s", result["mixed"])
        self.assertEqual(result["mixed"]["device_cycles"], 100)
        for field in ("cta1=7", "releases=14", "rows=24", "ctas=7", "watchdog=24000000000"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                measure([s.replace(field, field+"0") for s in lines], "csa", 40)
        with self.assertRaises(ValueError):
            compare(fixture, {k: v for k, v in runs.items() if k != "serial"})

    def test_serial(self):
        fixture = dict(profile="csa", history=131072, requests=6,
                       request_bytes=23068672, input_sha256="fixture")
        runs = {mode: (example(mode), image(mode)) for mode in ("native", "mixed")}
        lines = [s.replace("image=serial", "image=mixed") for s in example("serial")]
        runs["serial"] = (lines, image("mixed"))
        result = compare(fixture, runs)
        self.assertEqual(len(result["serial"]["launches"]), 12)
        self.assertEqual(result["serial"]["device_cycles"], 1200)
        ratios = result["speedup"]
        self.assertAlmostEqual(ratios["hardware"]*ratios["scheduling"], ratios["commands_seconds"])
        for old, new in [("scanB", "scanA"), ("attendD", "mixedD"), ("rows=4", "rows=0")]:
            with self.assertRaises(ValueError):
                measure([s.replace(old, new) for s in lines], "csa", 40)
        runs["serial"] = (lines, dict(image("mixed"), sha256="other"))
        with self.assertRaises(ValueError):
            compare(fixture, runs)

    def test_interior(self):
        for mode in ("native", "mixed"):
            r = measure(example(mode), "csa", 40)
            self.assertEqual(r["requests_per_s"], 0.5)
            self.assertEqual(r["observed_seconds"]["fill"], 2 if mode == "native" else 9)
            self.assertEqual(r["observed_seconds"]["drain"], 9)
            self.assertEqual(r["execution_cycles"]["span"], 400)
        t = timeline([1, 3, 7, 12, 15, 99])
        self.assertEqual(t["interior"], [2, 4, 5, 3])
        self.assertEqual(t["span"], 14)
        self.assertEqual(t["drain"], 84)

    def test_refuse(self):
        original = "\n".join(example("mixed"))
        for old, new in [("scanA", "scanB"), ("mixedD", "mixedC"), ("addr=0", "addr=4"),
                         ("completed_s=8 ", "completed_s=0 "), ("heads=64", "heads=16"),
                         ("PASS", "FAIL"), ("rows=4", "rows=3"), ("bank=0", "bank=1"),
                         ("cycles=100 ", "cycles=0 "), ("requests=6", "requests=2")]:
            with self.subTest(old=old):
                self.assertIn(old, original)
                with self.assertRaises(ValueError):
                    measure(original.replace(old, new, 1).splitlines(), "csa", 40)

    def test_command_bounds(self):
        lines = example("mixed")
        for old, new in (("commands_s=26", "commands_s=19.49"),
                         ("commands_s=26", "commands_s=27.5"),
                         ("code_h2d_s=0.001", "code_h2d_s=1.51")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                measure([line.replace(old, new) for line in lines], "csa", 40)

    def test_initial_delay(self):
        lines = example("native")
        # One second between upload and command start affects fill only.
        lines[-2] = lines[-2].replace("commands_s=19", "commands_s=18")
        self.assertEqual(measure(lines, "csa", 40)["requests_per_s"], 0.5)

    def test_pair(self):
        runs = {m: (example(m), image(m)) for m in ("native", "mixed")}
        meta = dict(profile="csa", requests=6, history=131072, request_bytes=23068672,
                    input_sha256="example")
        self.assertEqual(compare(meta, runs)["speedup"]["observed"], 1)
        for key, value in (("mhz", 25), ("uuid", "native"), ("arm", "native"),
                           ("verified", False), ("interface", "other")):
            with self.subTest(key=key):
                runs["mixed"] = (example("mixed"), dict(image("mixed"), **{key: value}))
                with self.assertRaises(ValueError):
                    compare(meta, runs)


if __name__ == "__main__":
    unittest.main()
