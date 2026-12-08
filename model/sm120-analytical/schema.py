"""Common contracts. Work and traffic are totals over one grid (or grid slice)."""
from dataclasses import dataclass, field


class Unsupported(ValueError):
    """A requested path cannot be predicted with this configuration."""


@dataclass(frozen=True)
class Workload:
    batch: int
    rows: int
    length: int
    seed: int = 713
    design: str = "B1"
    mode: str = "native"
    tile: int = 8
    slots: int = 6
    panels: int = 2
    locality: str = "random"
    fallback: dict[int, int] | None = None
    candidates: dict[int, int] | None = None
    # Physical compressed KV slots by global query row, excluding padding.
    addresses: tuple[tuple[int, ...], ...] | None = None
    gemm: dict[str, dict] | None = None

    @property
    def total(self):
        return self.batch * self.rows


@dataclass(frozen=True)
class Traffic:
    tag: str
    size: int  # total bytes requested across all CTAs, including repeated reads
    unique: int  # distinct bytes in this grid
    write: bool = False
    offset: int = 0  # first byte of the working set in this address space
    mergeable: bool = False  # synchronized readers of an aligned stream
    scattered: bool = False  # separate 32 B sectors, not adjacent vector loads


@dataclass(frozen=True)
class Node:
    name: str
    stage: str  # prepare, index, count_and_map, attention
    deps: tuple[str, ...] = ()
    ctas: int = 1
    threads: int = 32
    regs: int = 32
    smem: int = 0
    work: dict[str, float] = field(default_factory=dict)
    # Total warp instructions: fp4,fp8,bf16,ffma,imad,shuffle,reduce,other.
    # shared = total bytes. barriers = total CTA barriers. No dedicated MMA here.
    traffic: tuple[Traffic, ...] = ()
    launch: bool = True
    engine: str = "sm"  # sm, dma (independent private engine), control
    floor: float = 0  # critical path cycles per CTA, includes pipelined service
    serial: float = 0  # non-overlappable cycles per resident wave
    depth: int = 1  # independent memory pipeline stages
    qk: bool = False
    # Optional first arithmetic offset from CTA start, after launch.
    prologue: float = 0
    stats: dict[str, float] = field(default_factory=dict)
    sectors_per_warp: int = 4
    # Optional CTA-indexed dependency paths within a heterogeneous grid.
    cta_cycles: tuple[float, ...] = ()
