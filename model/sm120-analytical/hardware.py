"""SM120 hardware records. The source tree contains no fitted or measured rates."""
import json
import math
from pathlib import Path

REVISION = "sm120-independent-1"
CAP = "https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html"
BEST = "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/"
CARD = "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090.html"
SPEC = "https://www.nvidia.com/en-us/geforce/news/rtx-50-series-graphics-cards-gpu-laptop-announcements/"
DESIGN = "doc/andante-sm120/rtx5090.md"
SCENARIO = "model/sm120-analytical/hardware.md"
RATE = "warp/SM/cycle"
BW = "B/cycle"
CYC = "cycles"


def database():
    """Return a fresh, uncalibrated scenario including sweep bounds."""
    records = {}

    def add(key, value, unit, meaning, source, method, bounds=None, category="C",
            domain="RTX 5090 SM120, nominal scenario"):
        lo, hi = bounds or (value, value)
        records[key] = dict(value=value, low=lo, high=hi, category=category,
                            source=source, method=method, unit=unit, meaning=meaning,
                            applicability=domain, revision=REVISION,
                            uncertainty=("Fixed specification" if not bounds else
                                         "Scenario endpoints, no statistical confidence assigned"))

    for key, value, unit, meaning in (
        ("registers", 65536, "32-bit registers/SM", "Register file"),
        ("smem", 100 * 1024, "B/SM", "Maximum shared memory carveout"),
        ("smem_block", 99 * 1024, "B/CTA", "Opt-in shared memory limit"),
        ("warps", 48, "warps/SM", "Resident warp slots"),
        ("max_blocks", 24, "CTA/SM", "Resident CTA slots"),
        ("thread_limit", 1024, "threads/CTA", "Block size limit"),
        ("warp_size", 32, "threads/warp", "SIMT width"),
    ):
        add(key, value, unit, meaning, CAP, "Compute capability 12.x table",
            category="A", domain="CC 12.0, full carveout and opt-in")
    add("sms", 170, "SM", "Enabled SMs", SPEC, "21760 CUDA cores / 128 per SM")
    add("mhz", 2410, "MHz", "SM clock", CARD, "Published boost clock in MHz",
        (2010, 2410), "A", "Reference board base to boost, not a clock lock")
    add("l2_bytes", 96 << 20, "B", "Device L2 capacity", SCENARIO,
        "Require a matching device property during E3 import", (96 << 20, 96 << 20))
    add("dram_bw", 1792000 / 2410, BW, "Chip DRAM payload ceiling", SPEC,
        "1792 decimal GB/s divided by boost GHz", (1792000 / 2410, 1792000 / 2010))
    for key, n, meaning in (("shared_banks", 32, "Shared bank count"),
                            ("bank_word", 4, "Shared bank word width")):
        add(key, n, "banks/SM" if n == 32 else "B", meaning, BEST,
            "Shared memory bank organization", category="A")
    add("shared_bw", 128, "B/SM/cycle", "Conflict-free bank service ceiling", BEST,
        "32 banks x 4 B per bank per cycle")
    add("shared_scalar_bw", 128, "B/SM/cycle", "Scalar shared read issue limit", BEST,
        "One conflict-free warp per cycle before independent calibration", (32, 128))
    for name, lanes, meaning in (
        ("ffma", 128, "FP32 multiply-add"), ("imad", 64, "Integer multiply-add"),
        ("shuffle", 32, "Warp shuffle"), ("sfu", 16, "Approximate FP32 special function"),
    ):
        add(name + "_rate", lanes / 32, RATE, meaning, BEST,
            f"Native instruction table, {lanes} lane results / 32", domain="CC 12.0 peak")
    add("issue_rate", 4, RATE, "Aggregate warp issue", BEST,
        "One issue per 32 FP32 lanes, four partitions", (2, 4))
    add("reduce_rate", 1, RATE, "Warp integer reduction", SCENARIO,
        "One warp collective port, sweep one per four cycles to two ports", (0.25, 2))
    # Pre-calibration estimates are explicit structural scenarios. No historical
    # simulator timing or observed kernel durations enter these records.
    for name, k, interval in (("fp4", 64, 16), ("fp8", 32, 32), ("bf16", 16, 32)):
        add(name + "_rate", 4 / interval, RATE, f"m16n8k{k} FP32 accumulate", DESIGN,
            f"Four partitions, assumed {interval}-cycle grant spacing", (2 / interval, 4 / interval))
        add(name + "_latency", interval, CYC, f"Dependent m16n8k{k}", SCENARIO,
            "One grant interval as provisional feedback depth", (interval / 2, interval * 2))
    for name in ("ffma", "imad"):
        add(name + "_latency", 4, CYC, "Dependent " + name.upper(), SCENARIO,
            "Four-stage arithmetic pipeline scenario", (2, 8))
    for key, value, limits, meaning, method in (
        ("l1_latency", 32, (16, 128), "Warm L1 load to use", "One 32-cycle local path"),
        ("l2_latency", 256, (128, 512), "Warm L2 load to use", "Eight local path intervals"),
        ("dram_latency", 768, (384, 1536), "End-to-end miss to use", "Three nominal L2 trips including lookup"),
        ("barrier", 32, (8, 128), "CTA synchronization", "Eight four-cycle arrival cohorts"),
        ("mbarrier", 32, (8, 128), "Single-lane phase wait", "Eight control operations at four cycles"),
        ("bulk448", 320, (128, 1024), "Warm 448 B copy with wait", "Nominal L2 trip plus two phase operations"),
        ("prefix_latency", 80, (20, 320), "Five-step inclusive warp scan", "Four dependent instructions per step"),
        ("grid_sync", 1536, (256, 6144), "Cooperative grid rendezvous",
         "Device-wide release, polling and acquire, six nominal L2 trips"),
        ("fence", 512, (64, 2048), "Device write followed by threadfence",
         "One nominal round trip for the store and one for its acknowledgement"),
        ("counter_latency", 512, (128, 2048), "Atomic increment and dependent publication",
         "Two nominal round trips for the read-modify-write and a dependent store"),
        ("warp_gate", 48, (8, 192), "Warp-uniform conditional path with reconvergence",
         "A condition, two control transfers and a reconvergence, nominal twelve cycles each"),
        ("partial_mask", 16, (1, 128), "Partial-warp reconvergence increment",
         "Extra transition to retire lanes that skipped the region"),
        ("warp_group", 64, (8, 256), "Outer loop transition for the stream control",
         "Two control intervals in the unmeasured scenario, replace using a register contrast"),
        ("launch", 2410, (241, 24100), "Empty grid increment in a replay chain", "0.1 to 10 us at boost, geometric center"),
    ):
        add(key, value, CYC, meaning, SCENARIO, method, limits)
    for key, meaning in (("l2_bw", "Device L2 service"), ("fabric_bw", "Device interconnect service")):
        add(key, 170 * 32 / 2, BW, meaning, SCENARIO,
            "One sector per SM every two cycles, sweep 1/8 to 1 per cycle", (170 * 4, 170 * 32))
    for tier in ("l2", "dram"):
        peak = records[tier+"_bw"]["value"]
        add(tier+"_scatter_bw", peak, BW, "Isolated sector service at " + tier, SCENARIO,
            "Use contiguous ceiling until an independent scattered chase is available",
            (peak/4, peak))
    add("cta_rate", 1, "CTA/device/cycle", "Device block allocation envelope", SCENARIO,
        "One global CTA grant per cycle before independent calibration", (0.125, 4))
    add("warp_rate", 16, "warps/device/cycle", "Device warp admission envelope", SCENARIO,
        "Half of a maximum-size block per cycle before independent calibration", (2, 64))
    add("mlp", 192, "sectors/SM", "Native in-flight sector capacity", SCENARIO,
        "48 warps x one contiguous 128 B request, sweep 1 to 16 sectors/warp", (48, 768))
    add("async_groups", 8, "groups/warp", "Outstanding converged copy groups", SCENARIO,
        "Three-bit group index scenario, sweep two through eight groups", (2, 8))
    for key, n, unit, bounds, meaning, method in (
        ("dma_credits", 204, "sectors/SM", (34, 204), "Private DMA in-flight sectors",
         "One to six 34-sector groups"),
        ("selector_cycles", 1664, CYC, (1591, 1856), "Exclusive merge reservation",
         "Histogram, compaction and handoff within regular service gap"),
        ("submit_cycles", 2, CYC, (1, 32), "Descriptor submission",
         "One shared descriptor grant plus one control cycle"),
        ("wave_cycles", 256, CYC, (16, 1536), "Wave synchronization",
         "One nominal L2 round trip, sweep tree to delayed global return"),
        ("publish_cycles", 1, CYC, (1, 256), "Publication after memory acknowledgement",
         "Next-edge visibility through one further nominal L2 trip"),
    ):
        add(key, n, unit, meaning, DESIGN + " and " + SCENARIO, method, bounds,
            "D", "Proposed Andante extension only")
    return dict(revision=REVISION, parameters=records, evidence={})


def values(db):
    expected = database()["parameters"]
    if db["revision"] != REVISION or db["parameters"].keys() != expected.keys():
        raise ValueError("Incompatible hardware database or parameter set")
    for key, rec in db["parameters"].items():
        if (not expected[key].keys() <= rec.keys() or rec["unit"] != expected[key]["unit"]
                or rec["category"] not in ("A", "B", "C", "D")
                or not all(isinstance(rec[x], str) and rec[x].strip() for x in
                           ("meaning", "method", "source", "applicability", "revision", "uncertainty"))
                or not all(type(rec[x]) in (int, float) and math.isfinite(rec[x])
                           for x in ("low", "value", "high"))
                or not 0 < rec["low"] <= rec["value"] <= rec["high"]):
            raise ValueError(f"Invalid parameter {key}")
    for name in ("fp4_rate", "bf16_rate", "fp8_rate"):
        if db["parameters"][name]["high"] > expected[name]["high"]:
            raise ValueError(f"{name} exceeds native partition capacity")
    return {k: rec["value"] for k, rec in db["parameters"].items()}


def default():
    return values(database())


def load(path):
    return values(json.loads(Path(path).read_text()))
