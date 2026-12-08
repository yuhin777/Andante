"""Synthetic checks for elapsed cycles, kernel identity and launcher validation."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import anchors as a


def _manifest(path, entries):
    path.write_text("".join(f"{digest}  {name}\n" for name, digest in entries.items()))


def _run(run, rows, grids, last):
    run.mkdir()
    joined = len(grids) == 6
    for name in a.PROFILE:
        (run / name).write_text(name)
    ids = dict(a.PROFILE)
    if joined:
        images = {"replay": "b" * 64, "observe.so": "c" * 64}
        _manifest(run / "images.sha256", images)
        _manifest(run / "runtime.sha256", {"lib/libcudart.so": "a" * 64})
        ids.update(images)
        ids["libcudart.so"] = "a" * 64
        ids["manifest.json"] = a.CAPTURE
        (run / "capture.json").write_text(json.dumps(
            dict(seed=713, verified_files=25, manifest_sha256=a.CAPTURE)))
    else:
        ids.update({"libcudart.so.13": "a" * 64, "attention_sim": "d" * 64,
                    "prefix-observer.so": "e" * 64, "manifest.json": a.HOLDOUT})
    _manifest(run / "identity.sha256", ids)
    (run / "simulation.exit").write_text("0\n")
    lines = [f"-gpgpu_clock_domains {a.CLOCKS} # MHz"]
    for uid, (name, n, threads) in enumerate(grids, 1):
        first = uid * 100
        retired = last if uid == len(grids) else first + 75
        lines.append(f"GPGPU-Sim PTX: pushing kernel '{name}' to stream 0, gridDim= ({n},1,1) "
                     f"blockDim = ({threads},1,1) ")
        lines.append(f"observed_kernel_uid={uid} first_issue={first} retired={retired}")
    total = sum(n for _, n, _ in grids)
    lines.extend([f"gpu_tot_sim_cycle = {last + 17}", f"gpu_tot_issued_cta = {total}",
                  f"ctas_completed {total}, Shader 0"])
    if joined:
        for warp in (3, 7):
            lines.append(f"FIRST_QK cycle=316 kernel=3 sm=1 cta=0 warp_in_cta={warp} lane_mask=0xffffffff "
                         f"pc=0x20 instruction_uid={warp + 1} opcode={a.K64}")
        lines.extend([f"FINAL_OUTPUT bytes={rows * 64 * 512 * 2} cycle=670",
                      f"PASS {rows} causal row bounds and 1 resident class masks"])
        for name, width in zip(("ids", "counts", "lens", "local", "extra", "out"),
                               (512, 1, 1, 128, 512, 64 * 512)):
            lines.append(f"PASS /capture/{name}.bin ({rows * width} elements)")
    label = "Attention" if joined else f"First {rows} queries"
    lines.append(f"{label} BF16 elements={rows * 64 * 512} unequal_bits=1 max_abs=0.002 "
                 "relative_rms=1e-4 outside_tolerance=0")
    if not joined:
        lines.append(f"PASS all 64 heads of each of the first {rows} queries")
    (run / "simulation.log").write_text("\n".join(lines) + "\n")


class TestAnchors(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.joined, self.q84, self.q86 = self.runs = [Path(tmp.name) / p for p in ("joined", "84", "86")]
        profile = patch.dict(a.PROFILE, {n: hashlib.sha256(n.encode()).hexdigest() for n in a.PROFILE})
        profile.start()
        self.addCleanup(profile.stop)
        _run(self.joined, 2, [(a.INDEX + "11rows_kernelENS0_10RowsParamsE", 1, 256),
                              (a.SCORE.format(4), 1, 384), (a.SCORE.format(2), 1, 384),
                              ("count_ids", 2, 128), ("map_batch", 2, 128), (a.ATTENTION, 4, 384)], 675)
        _run(self.q84, 84, [(a.ATTENTION, 168, 384)], 300)
        _run(self.q86, 86, [(a.ATTENTION, 172, 384)], 450)

    def test_elapsed_cycles_and_tied_starts(self):
        self.assertEqual(a.anchors(*self.runs), dict(first_wave=200, next_wave=150, qk_offset=16, ack_tail=5))
        log = self.joined / "simulation.log"
        log.write_text(log.read_text().replace("cycle=670", "cycle=675"))
        self.assertEqual(a.anchors(*self.runs)["ack_tail"], 0)

    def test_reject_inconsistent_evidence(self):
        for run, name, before, after in [
                (self.q84, "simulation.exit", "0", "1"),
                (self.q86, "identity.sha256", "d" * 64, "f" * 64),
                (self.joined, "identity.sha256", "a" * 64, "f" * 64),
                (self.joined, "gpgpusim.config", "gpgpusim", "different"),
                (self.q84, "simulation.log", a.CLOCKS, "100:200:300:400"),
                (self.q86, "simulation.log", "PASS all", "FAIL all"),
                (self.q86, "simulation.log", "retired=450", "retired=300"),
                (self.q84, "simulation.log", "1e-4", "0.05"),
                (self.joined, "simulation.log", "max_abs=0.002", "max_abs=nan"),
                (self.joined, "simulation.log", "outside_tolerance=0", "outside_tolerance=1"),
                (self.joined, "simulation.log", "extra.bin", "other.bin"),
                (self.joined, "simulation.log", "map_batch", "count_ids"),
                (self.joined, "simulation.log", "uid=3", "uid=4"),
                (self.joined, "simulation.log", "kernel=3", "kernel=2"),
                (self.joined, "simulation.log", "cycle=316", "cycle=299"),
                (self.joined, "simulation.log", "lane_mask=0xffffffff", "lane_mask=0x0"),
                (self.joined, "simulation.log", a.K64, "mma"),
                (self.joined, "simulation.log", "bytes=131072", "bytes=131071"),
                (self.joined, "simulation.log", "cycle=670", "cycle=676")]:
            with self.subTest(run=run, file=name, before=before):
                path = run / name
                original = path.read_text()
                self.assertIn(before, original)
                path.write_text(original.replace(before, after))
                try:
                    with self.assertRaises(ValueError):
                        a.anchors(*self.runs)
                finally:
                    path.write_text(original)


if __name__ == "__main__":
    unittest.main()
