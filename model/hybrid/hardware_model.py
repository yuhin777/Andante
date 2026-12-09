"""Configurable hardware board model, occupancy limits, and Andante extensions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import ceil, isfinite
from types import MappingProxyType
from typing import Any, Mapping

from .core import Hardware
from .service import positive


_SM120_DEFAULTS: dict[str, Any] = {
    "sm_version": 120,
    "sms": 170,
    "warps_per_sm": 48,
    "warp_size": 32,
    "regs_per_sm": 65536,
    "reg_alloc_granularity": 256,
    "max_regs_per_thread": 255,
    "smem_per_sm": 101376,
    "smem_alloc_granularity": 128,
    "max_ctas_per_sm": 24,
    "tensor_partitions_per_sm": 4,
    # FLOPs (2 * MACs) per core cycle per SM across all tensor partitions.
    # Source: NVIDIA, "NVIDIA RTX Blackwell GPU Architecture", Appendix A,
    # Table 3, "GeForce RTX 5090 vs GeForce RTX 4090 vs GeForce RTX 3090
    # Specs", GB202 column (page 46). Footnote 1 states that peak rates are
    # based on the GPU boost clock, which the same table gives as 2407 MHz;
    # footnote 2 marks the larger number of each pair as the sparsity rate, so
    # the smaller number is the dense rate.
    #
    # Dense BF16 tensor throughput with FP32 accumulate is 209.5 TFLOPS:
    #   209.5e12 / (170 SMs * 2407e6 Hz) = 512 FLOPs per SM per cycle.
    # The same table lists TF32 at 104.8 TFLOPS dense, which is exactly half:
    #   104.8e12 / (170 SMs * 2407e6 Hz) = 256 FLOPs per SM per cycle.
    # TF32 therefore keeps its own entry instead of borrowing the BF16 rate.
    # (FP16 with FP16 accumulate is 419 TFLOPS, twice the FP32-accumulate
    # rate; this model uses the FP32-accumulate rate.)
    "tensor_rates": {
        "bf16_k16": 512,
        "tf32_k16": 256,
        "fp16_k16": 512,
        "fp8_k32": 1024,
        "mxfp4_k64": 4096,
        "nvfp4_k64": 4096,
        "int8_k32": 1024,
        "int4_k64": 2048,
    },
    "fp32_alus_per_sm": 128,
    "sfu_pipes_per_sm": 16,
    "smem_bytes_per_cycle_per_sm": 128,
    "extensions": {
        "enabled": False,
        "dedicated_k64": False,
        "streaming_selector": False,
        "selector_merge_cycles": 32,
        "private_sram_bytes": 94976,
        "key_ring_slots": 6,
        "dma_fifo_depth": 8,
        "dma_pending_credits": 136,
        "onchip_index_sram_bytes": 0,
        "k64_partitions": 4,
    },
}


def _pos_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive integer {name}, got {value!r}")
    return value


def _nonneg_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected non-negative integer {name}, got {value!r}")
    return value


def _pos_num(value: Any, name: str) -> float:
    return float(positive(value, name))


def _bool_val(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"Expected bool {name}, got {value!r}")
    return value


def deep_merge(base: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Recursively merge two mappings without mutating either input."""
    if not isinstance(base, Mapping):
        raise TypeError("Base configuration must be a mapping")
    result: dict[str, Any] = deepcopy(dict(base))
    if overrides is None:
        return result
    if not isinstance(overrides, Mapping):
        raise TypeError("Overrides must be a mapping")
    for key, val in overrides.items():
        if isinstance(val, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = deepcopy(val)
    return result


@dataclass(frozen=True)
class AndanteExtensionConfig:
    """Hardware configuration for Andante SM-level sparse attention extensions."""

    enabled: bool = False
    dedicated_k64: bool = False
    streaming_selector: bool = False
    selector_merge_cycles: int = 32
    private_sram_bytes: int = 94976
    key_ring_slots: int = 6
    dma_fifo_depth: int = 8
    dma_pending_credits: int = 136
    onchip_index_sram_bytes: int = 0
    k64_partitions: int = 4

    def __post_init__(self) -> None:
        _bool_val(self.enabled, "extensions.enabled")
        _bool_val(self.dedicated_k64, "extensions.dedicated_k64")
        _bool_val(self.streaming_selector, "extensions.streaming_selector")
        _nonneg_int(self.selector_merge_cycles, "extensions.selector_merge_cycles")
        _nonneg_int(self.private_sram_bytes, "extensions.private_sram_bytes")
        _nonneg_int(self.key_ring_slots, "extensions.key_ring_slots")
        _nonneg_int(self.dma_fifo_depth, "extensions.dma_fifo_depth")
        _nonneg_int(self.dma_pending_credits, "extensions.dma_pending_credits")
        _nonneg_int(self.onchip_index_sram_bytes, "extensions.onchip_index_sram_bytes")
        _pos_int(self.k64_partitions, "extensions.k64_partitions")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> AndanteExtensionConfig:
        data = dict(raw or {})
        return cls(
            enabled=data.get("enabled", False),
            dedicated_k64=data.get("dedicated_k64", False),
            streaming_selector=data.get("streaming_selector", False),
            selector_merge_cycles=data.get("selector_merge_cycles", 32),
            private_sram_bytes=data.get("private_sram_bytes", 94976),
            key_ring_slots=data.get("key_ring_slots", 6),
            dma_fifo_depth=data.get("dma_fifo_depth", 8),
            dma_pending_credits=data.get("dma_pending_credits", 136),
            onchip_index_sram_bytes=data.get("onchip_index_sram_bytes", 0),
            k64_partitions=data.get("k64_partitions", 4),
        )


@dataclass(frozen=True)
class Occupancy:
    """Per-SM and device-wide CTA residency summary."""

    ctas_per_sm: int
    active_warps_per_sm: int
    max_concurrent_ctas: int
    warps_per_cta: int
    limiting_factor: str
    warps_per_sm: int

    def waves(self, total_ctas: int) -> int:
        """Return whole execution waves required for total_ctas."""
        n = _nonneg_int(total_ctas, "total_ctas")
        if n == 0:
            return 0
        return ceil(n / self.max_concurrent_ctas)

    def tail_efficiency(self, total_ctas: int) -> float:
        """Return wave-packing efficiency in (0, 1] for total_ctas (0.0 if 0)."""
        n = _nonneg_int(total_ctas, "total_ctas")
        if n == 0:
            return 0.0
        w = self.waves(n)
        return n / (w * self.max_concurrent_ctas)

    @property
    def warp_occupancy(self) -> float:
        return self.active_warps_per_sm / self.warps_per_sm


@dataclass(frozen=True)
class BoardConfig:
    """Immutable, validated GPU board architecture model."""

    name: str
    sm_version: int
    sms: int
    warps_per_sm: int
    warp_size: int
    regs_per_sm: int
    reg_alloc_granularity: int
    max_regs_per_thread: int
    smem_per_sm: int
    smem_alloc_granularity: int
    max_ctas_per_sm: int
    tensor_partitions_per_sm: int
    tensor_rates: Mapping[str, float]
    fp32_alus_per_sm: int
    sfu_pipes_per_sm: int
    smem_bytes_per_cycle_per_sm: int
    mhz: Mapping[str, float]
    l2: Mapping[str, int]
    dram: Mapping[str, Any]
    extensions: AndanteExtensionConfig

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Board name must be a non-empty string")
        _pos_int(self.sm_version, "sm_version")
        _pos_int(self.sms, "sms")
        _pos_int(self.warps_per_sm, "warps_per_sm")
        _pos_int(self.warp_size, "warp_size")
        _pos_int(self.regs_per_sm, "regs_per_sm")
        _pos_int(self.reg_alloc_granularity, "reg_alloc_granularity")
        _pos_int(self.max_regs_per_thread, "max_regs_per_thread")
        _pos_int(self.smem_per_sm, "smem_per_sm")
        _pos_int(self.smem_alloc_granularity, "smem_alloc_granularity")
        _pos_int(self.max_ctas_per_sm, "max_ctas_per_sm")
        _pos_int(self.tensor_partitions_per_sm, "tensor_partitions_per_sm")
        _pos_int(self.fp32_alus_per_sm, "fp32_alus_per_sm")
        _pos_int(self.sfu_pipes_per_sm, "sfu_pipes_per_sm")
        _pos_int(self.smem_bytes_per_cycle_per_sm, "smem_bytes_per_cycle_per_sm")
        if not self.tensor_rates:
            raise ValueError("tensor_rates must be non-empty")
        for prec, rate in self.tensor_rates.items():
            if not isinstance(prec, str) or not prec:
                raise ValueError(f"Invalid tensor precision key {prec!r}")
            _pos_num(rate, f"tensor_rates[{prec!r}]")
        for key in ("core", "interconnect", "l2", "dram"):
            if key not in self.mhz:
                raise ValueError(f"Missing clock domain mhz.{key}")
            _pos_num(self.mhz[key], f"mhz.{key}")
        for key in ("partitions", "sets", "ways", "line_bytes", "sector_bytes"):
            if key not in self.l2:
                raise ValueError(f"Missing L2 parameter l2.{key}")
            _pos_int(self.l2[key], f"l2.{key}")
        for key in ("channels", "bytes_per_burst", "ticks_per_burst"):
            if key not in self.dram:
                raise ValueError(f"Missing DRAM parameter dram.{key}")
            _pos_int(self.dram[key], f"dram.{key}")

    @classmethod
    def from_hardware(
        cls,
        device: Hardware,
        overrides: Mapping[str, Any] | None = None,
    ) -> BoardConfig:
        """Construct a BoardConfig from a core.Hardware profile plus optional overrides."""
        if not isinstance(device, Hardware):
            raise TypeError("Expected a Hardware instance")
        base_spec = deepcopy(device.spec)
        if "sm_version" not in base_spec and "sm" in base_spec:
            base_spec["sm_version"] = base_spec["sm"]
        merged = deep_merge(_SM120_DEFAULTS, base_spec)
        merged = deep_merge(merged, overrides)
        if "sm_version" not in merged and "sm" in merged:
            merged["sm_version"] = merged["sm"]

        rates = MappingProxyType({k: float(v) for k, v in merged["tensor_rates"].items()})
        mhz_map = MappingProxyType({k: float(v) for k, v in merged["mhz"].items()})
        l2_map = MappingProxyType(dict(merged["l2"]))
        dram_map = MappingProxyType(dict(merged["dram"]))
        ext = AndanteExtensionConfig.from_mapping(merged.get("extensions"))

        return cls(
            name=device.name,
            sm_version=merged["sm_version"],
            sms=merged["sms"],
            warps_per_sm=merged["warps_per_sm"],
            warp_size=merged["warp_size"],
            regs_per_sm=merged["regs_per_sm"],
            reg_alloc_granularity=merged["reg_alloc_granularity"],
            max_regs_per_thread=merged["max_regs_per_thread"],
            smem_per_sm=merged["smem_per_sm"],
            smem_alloc_granularity=merged["smem_alloc_granularity"],
            max_ctas_per_sm=merged["max_ctas_per_sm"],
            tensor_partitions_per_sm=merged["tensor_partitions_per_sm"],
            tensor_rates=rates,
            fp32_alus_per_sm=merged["fp32_alus_per_sm"],
            sfu_pipes_per_sm=merged["sfu_pipes_per_sm"],
            smem_bytes_per_cycle_per_sm=merged["smem_bytes_per_cycle_per_sm"],
            mhz=mhz_map,
            l2=l2_map,
            dram=dram_map,
            extensions=ext,
        )

    @classmethod
    def from_profile(
        cls,
        name: str,
        overrides: Mapping[str, Any] | None = None,
    ) -> BoardConfig:
        """Load a named hardware profile and wrap it in a BoardConfig."""
        return cls.from_hardware(Hardware.load(name), overrides=overrides)

    @property
    def core_mhz(self) -> float:
        return self.mhz["core"]

    @property
    def interconnect_mhz(self) -> float:
        return self.mhz["interconnect"]

    @property
    def l2_mhz(self) -> float:
        return self.mhz["l2"]

    @property
    def dram_mhz(self) -> float:
        return self.mhz["dram"]

    @property
    def l2_capacity_bytes(self) -> int:
        return (
            self.l2["partitions"]
            * self.l2["sets"]
            * self.l2["ways"]
            * self.l2["line_bytes"]
        )

    @property
    def l2_line_bytes(self) -> int:
        return self.l2["line_bytes"]

    @property
    def l2_sector_bytes(self) -> int:
        return self.l2["sector_bytes"]

    @property
    def dram_peak_gbs(self) -> float:
        return (
            self.dram["channels"]
            * self.dram["bytes_per_burst"]
            * self.dram_mhz
            / (1000.0 * self.dram["ticks_per_burst"])
        )

    def effective_core_mhz(self, cal_card: Mapping[str, Any] | None = None) -> float:
        """Return calibrated_core_mhz if present on cal_card, else core_mhz."""
        if cal_card is not None and "calibrated_core_mhz" in cal_card:
            val = cal_card["calibrated_core_mhz"]
            if type(val) not in (int, float) or not isfinite(val) or val <= 0:
                raise ValueError(f"Invalid calibrated_core_mhz: {val!r}")
            return float(val)
        return self.core_mhz

    def has_dedicated_k64(self) -> bool:
        """Return True if dedicated K64 tensor partitions are available."""
        return self.extensions.enabled and self.extensions.dedicated_k64

    def has_streaming_selector(self) -> bool:
        """Return True if streaming selector hardware is available."""
        return self.extensions.enabled and self.extensions.streaming_selector

    def get_k64_precisions(self) -> tuple[str, ...]:
        """Return tuple of tensor precision names that use K64 partitions."""
        return tuple(k for k in self.tensor_rates if k.endswith("_k64"))

    def ms(self, cycles: float, cal_card: Mapping[str, Any] | None = None) -> float:
        return cycles / (self.effective_core_mhz(cal_card) * 1000.0)

    def cycles(self, ms: float, cal_card: Mapping[str, Any] | None = None) -> int:
        return max(1, round(_pos_num(ms, "ms") * self.effective_core_mhz(cal_card) * 1000.0))

    def occupancy(self, threads_per_cta: int, regs_per_thread: int, smem_bytes: int) -> Occupancy:
        """Compute CTA occupancy per SM under warp, register, SMEM, and CTA limits."""
        threads = _pos_int(threads_per_cta, "threads_per_cta")
        regs = _nonneg_int(regs_per_thread, "regs_per_thread")
        smem = _nonneg_int(smem_bytes, "smem_bytes")

        max_threads_per_sm = self.warps_per_sm * self.warp_size
        if threads > max_threads_per_sm:
            raise ValueError(
                f"CTA threads ({threads}) exceed SM thread limit ({max_threads_per_sm})"
            )
        if regs > self.max_regs_per_thread:
            raise ValueError(
                f"Registers per thread ({regs}) exceed hardware limit ({self.max_regs_per_thread})"
            )

        warps_per_cta = ceil(threads / self.warp_size)
        if regs == 0:
            regs_per_cta = 0
        else:
            raw_regs_per_warp = regs * self.warp_size
            aligned_regs_per_warp = (
                ceil(raw_regs_per_warp / self.reg_alloc_granularity)
                * self.reg_alloc_granularity
            )
            regs_per_cta = warps_per_cta * aligned_regs_per_warp

        if regs_per_cta > self.regs_per_sm:
            raise ValueError(
                f"Single CTA register demand ({regs_per_cta}) exceeds SM register file ({self.regs_per_sm})"
            )

        if smem == 0:
            smem_per_cta = 0
        else:
            smem_per_cta = (
                ceil(smem / self.smem_alloc_granularity) * self.smem_alloc_granularity
            )
        if smem_per_cta > self.smem_per_sm:
            raise ValueError(
                f"Single CTA shared memory ({smem_per_cta} B) exceeds SM limit ({self.smem_per_sm} B)"
            )

        limits: list[tuple[int, str]] = [
            (self.max_ctas_per_sm, "ctas"),
            (self.warps_per_sm // warps_per_cta, "warps"),
        ]
        if regs_per_cta > 0:
            limits.append((self.regs_per_sm // regs_per_cta, "regs"))
        if smem_per_cta > 0:
            limits.append((self.smem_per_sm // smem_per_cta, "smem"))

        ctas_per_sm, limiting_factor = min(limits, key=lambda pair: pair[0])
        active_warps = ctas_per_sm * warps_per_cta
        return Occupancy(
            ctas_per_sm=ctas_per_sm,
            active_warps_per_sm=active_warps,
            max_concurrent_ctas=ctas_per_sm * self.sms,
            warps_per_cta=warps_per_cta,
            limiting_factor=limiting_factor,
            warps_per_sm=self.warps_per_sm,
        )
