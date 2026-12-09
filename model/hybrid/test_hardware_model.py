"""Unit tests for BoardConfig, occupancy, overrides, and Andante extension config."""

import unittest

from .core import Hardware
from .hardware_model import AndanteExtensionConfig, BoardConfig, deep_merge


class TestHardwareModel(unittest.TestCase):
    def test_load_legacy_and_extended_profiles(self):
        legacy = Hardware.load("rtx5090")
        extended = Hardware.load("rtx5090_sm120")

        b_legacy = BoardConfig.from_hardware(legacy)
        b_ext = BoardConfig.from_hardware(extended)

        self.assertEqual(b_legacy.sm_version, 120)
        self.assertEqual(b_legacy.sms, 170)
        self.assertEqual(b_legacy.warps_per_sm, 48)
        self.assertEqual(b_legacy.regs_per_sm, 65536)
        self.assertEqual(b_legacy.smem_per_sm, 101376)
        self.assertEqual(b_legacy.tensor_partitions_per_sm, 4)
        self.assertFalse(b_legacy.extensions.enabled)

        self.assertEqual(b_ext.sm_version, b_legacy.sm_version)
        self.assertEqual(b_ext.l2_capacity_bytes, 128 * 256 * 24 * 128)
        self.assertAlmostEqual(b_ext.dram_peak_gbs, extended.peak_gbs)
        self.assertEqual(b_ext.tensor_rates["mxfp4_k64"], 4096.0)
        self.assertEqual(b_ext.tensor_rates["bf16_k16"], 512.0)

    def test_deep_merge_and_overrides(self):
        base = {"sms": 170, "extensions": {"enabled": False, "k64_partitions": 4}}
        merged = deep_merge(base, {"extensions": {"enabled": True}})
        self.assertEqual(base["extensions"]["enabled"], False)
        self.assertEqual(merged["sms"], 170)
        self.assertTrue(merged["extensions"]["enabled"])
        self.assertEqual(merged["extensions"]["k64_partitions"], 4)

        board = BoardConfig.from_profile(
            "rtx5090_sm120",
            overrides={
                "sms": 80,
                "extensions": {
                    "enabled": True,
                    "dedicated_k64": True,
                    "k64_partitions": 2,
                    "onchip_index_sram_bytes": 65536,
                },
            },
        )
        self.assertEqual(board.sms, 80)
        self.assertTrue(board.extensions.enabled)
        self.assertTrue(board.extensions.dedicated_k64)
        self.assertEqual(board.extensions.k64_partitions, 2)
        self.assertEqual(board.extensions.onchip_index_sram_bytes, 65536)
        self.assertEqual(board.extensions.key_ring_slots, 6)

    def test_effective_core_mhz(self):
        board = BoardConfig.from_profile("rtx5090_sm120")
        self.assertEqual(board.effective_core_mhz(), 2895.0)
        self.assertEqual(board.effective_core_mhz({"dram_read_gbs": 1400}), 2895.0)
        self.assertEqual(board.effective_core_mhz({"calibrated_core_mhz": 2580}), 2580.0)
        self.assertAlmostEqual(board.ms(2580000, {"calibrated_core_mhz": 2580}), 1.0)
        with self.assertRaises(ValueError):
            board.effective_core_mhz({"calibrated_core_mhz": 0})
        with self.assertRaises(ValueError):
            board.effective_core_mhz({"calibrated_core_mhz": True})

    def test_occupancy_limits_and_waves(self):
        board = BoardConfig.from_profile("rtx5090_sm120")

        # 384 threads (12 warps), 168 regs/thread -> 12 * 5376 = 64512 <= 65536 -> 1 CTA/SM.
        occ_tight = board.occupancy(threads_per_cta=384, regs_per_thread=168, smem_bytes=67328)
        self.assertEqual(occ_tight.ctas_per_sm, 1)
        self.assertEqual(occ_tight.active_warps_per_sm, 12)
        self.assertEqual(occ_tight.max_concurrent_ctas, 170)
        self.assertEqual(occ_tight.limiting_factor, "regs")
        self.assertEqual(occ_tight.waves(0), 0)
        self.assertEqual(occ_tight.tail_efficiency(0), 0.0)
        self.assertEqual(occ_tight.waves(170), 1)
        self.assertAlmostEqual(occ_tight.tail_efficiency(170), 1.0)
        self.assertEqual(occ_tight.waves(171), 2)
        self.assertAlmostEqual(occ_tight.tail_efficiency(171), 171 / 340)

        # Register rounding: 128 threads (4 warps), 64 regs -> 4 * 2048 = 8192 -> 8 CTAs/SM.
        occ_reg = board.occupancy(threads_per_cta=128, regs_per_thread=64, smem_bytes=0)
        self.assertEqual(occ_reg.ctas_per_sm, 8)
        self.assertEqual(occ_reg.active_warps_per_sm, 32)
        self.assertEqual(occ_reg.limiting_factor, "regs")

        # SMEM-limited: 48 KiB + 128 B -> rounds to 49280 B -> 2 CTAs/SM.
        occ_smem = board.occupancy(threads_per_cta=128, regs_per_thread=32, smem_bytes=49152)
        self.assertEqual(occ_smem.ctas_per_sm, 2)
        self.assertEqual(occ_smem.limiting_factor, "smem")

        # Warp-limited: 256 threads (8 warps), low regs/smem -> 48 // 8 = 6 CTAs/SM.
        occ_warp = board.occupancy(threads_per_cta=256, regs_per_thread=16, smem_bytes=1024)
        self.assertEqual(occ_warp.ctas_per_sm, 6)
        self.assertEqual(occ_warp.active_warps_per_sm, 48)
        self.assertAlmostEqual(occ_warp.warp_occupancy, 1.0)
        self.assertEqual(occ_warp.limiting_factor, "warps")

        # CTA-count limited: 32 threads (1 warp), 0 regs, 0 smem -> 24 CTAs/SM.
        occ_cta = board.occupancy(threads_per_cta=32, regs_per_thread=0, smem_bytes=0)
        self.assertEqual(occ_cta.ctas_per_sm, 24)
        self.assertEqual(occ_cta.limiting_factor, "ctas")

    def test_occupancy_validation_errors(self):
        board = BoardConfig.from_profile("rtx5090_sm120")

        # Exceeds SM register file (12 warps * ceil(32*172/256)*256 = 67584 > 65536).
        with self.assertRaises(ValueError):
            board.occupancy(threads_per_cta=384, regs_per_thread=172, smem_bytes=0)
        # Exceeds SMEM limit.
        with self.assertRaises(ValueError):
            board.occupancy(threads_per_cta=128, regs_per_thread=32, smem_bytes=101377)
        # Exceeds thread limit.
        with self.assertRaises(ValueError):
            board.occupancy(threads_per_cta=1537, regs_per_thread=16, smem_bytes=0)
        # Invalid argument types/ranges.
        for bad_threads in (0, -32, True, 128.0):
            with self.subTest(bad_threads=bad_threads), self.assertRaises(ValueError):
                board.occupancy(bad_threads, 32, 0)
        with self.assertRaises(ValueError):
            board.occupancy(128, -1, 0)
        with self.assertRaises(ValueError):
            board.occupancy(128, 256, 0)
        with self.assertRaises(ValueError):
            board.occupancy(128, 32, -16)

    def test_extension_validation(self):
        with self.assertRaises(ValueError):
            AndanteExtensionConfig(k64_partitions=0)
        with self.assertRaises(ValueError):
            AndanteExtensionConfig(enabled=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
