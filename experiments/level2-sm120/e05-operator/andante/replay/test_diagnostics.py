"""Small hand-computed cases for the replay reductions."""
from unittest import TestCase, main

if __package__:
    from .contention import paired, transfer
    from .diagnostics import cache, dispatch
else:
    from contention import paired, transfer
    from diagnostics import cache, dispatch


class DiagnosticsTests(TestCase):
    def test_masked_work_and_dispatch(self):
        # At 128K the first request's two eight-row groups each require
        # 2,033 frames. Partially occupied final groups still issue full K64.
        d = dict(wave=1, scans=2, consumers=0, groups=4066)
        self.assertEqual(dispatch(d, 131072), (2033*512, 2033*512))
        d["consumers"] = 2
        self.assertEqual(dispatch(d, 131072), (2033*512, 2033*512 + 8*110080))
        d.update(scans=0, groups=0)
        self.assertEqual(dispatch(d, 131072), (8*110080, 8*110080))

    def test_accepted_sectors(self):
        values = cache(dict(hit=4, merge=3, forward=1, retry=11))
        self.assertEqual(values["accepted"], 8)
        self.assertEqual(values["merge_fraction"], 3/8)

    def test_replace_extension_and_switch_critical_path(self):
        # Consumer nominal 100, old corrected 130, scan 120. The original
        # wave takes 5 admission + 130 work + 2 release cycles.
        wave = dict(scans=170, consumers=170, consumer_begin=105, origin=100,
                    scan_end=225, nominal_consumer_end=205, calibrated_origin=90,
                    calibrated_release=227, barrier=2)
        d = dict(waves=[dict(scans=170, consumers=0), wave, dict(scans=0, consumers=16)],
                 calibrated_release=501, calibrated_last_output=499, calibrated_first_grant=70)
        no_delta = transfer(d, 1)
        self.assertEqual(no_delta["index_to_output"], 491)
        self.assertEqual(no_delta["mixed_scan_later"], 1)
        self.assertEqual(transfer(d, 1.3)["first_qk_to_output"], 429)
        self.assertEqual(transfer(d, 1.5)["delta_cycles"], 20)

    def test_ratios_are_paired_before_reduction(self):
        cases = [(1, 3), (2, 2), (3, 6)] * 5
        rounds = [{"idle_m2": {"post_ms": x}, "stream_m2": {"post_ms": y}} for x, y in cases]
        probe = dict(gpu="RTX 5090", sms=170, verified=True, matched=[32]*3,
                     warmup_rounds=4, seed=31279, rounds=rounds)
        self.assertEqual(paired(probe, "stream")["paired_ratio"], 2)


if __name__ == "__main__":
    main()
