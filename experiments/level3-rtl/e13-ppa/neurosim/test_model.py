#!/usr/bin/env python3
"""Independent arithmetic, event-count, ownership and model consistency tests."""

import argparse
from itertools import product
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from banks import CASES, ENGINE, SHARED, primitive
from build import LOCK, prepare


def signed(value, width):
    assert -(1 << (width - 1)) <= value < 1 << (width - 1)
    return value


def half_units(nibble):
    return (-1 if nibble & 8 else 1)*(0, 1, 2, 3, 4, 6, 8, 12)[nibble & 7]


def multiply(q, k):
    kg = (k & 7) if (k & 7) <= 4 else (6, 8, 12)[(k & 7) - 5]
    exponent = (q >> 1) & 3
    significand = (q & 1)*kg + bool(exponent)*2*kg
    magnitude = significand << max(0, exponent - 1)
    return signed(-magnitude if (q ^ k) & 8 else magnitude, 9)


def local_slice(q, k):
    quads = []
    active = False
    for i in range(0, 128, 16):
        q_mat, k_mat = (q >> i) & 65535, (k >> i) & 65535
        terms = [multiply(q_mat >> j & 15, k_mat >> j & 15) for j in range(0, 16, 4)]
        quads.append(signed(sum(terms), 11))
        active |= any(terms)
    return (signed(sum(quads[:4]), 13), signed(sum(quads[4:]), 13), active)


def test_query(rng):
    for q, k in product(range(16), repeat=2):
        assert multiply(q, k) == half_units(q)*half_units(k)
    assert local_slice(0x99, 0x91) == (0, 0, True)
    assert local_slice(0x88, 0xFF) == (0, 0, False)
    arrays = [[rng.getrandbits(128) for _ in range(128)] for _ in range(4)]
    issues = 0
    for address in list(range(128)) + list(reversed(range(128))):
        k = rng.getrandbits(512)
        for i in range(4):
            q = arrays[i][address]
            kk = k >> (128*i)
            expected = [half_units(q >> j & 15)*half_units(kk >> j & 15) for j in range(0, 128, 4)]
            assert local_slice(q, kk) == (sum(expected[:16]), sum(expected[16:]), any(expected))
        issues += 1
    print(f"Q PASS. 256 E2M1 pairs, ±0, nonzero cancellation and {issues} consecutive four-slice issues.")


def test_keys():
    # Slot-select bit is part of the decoder address. Only rows {0..16} in
    # each half are populated. The read register for the other slot must hold.
    data = [[(i, j) for j in range(17)] for i in range(2)]
    packed = {(i << 5) | j: data[i][j] for i in range(2) for j in range(17)}
    held, expected = [None, None], [None, None]
    concurrent = 0
    for cycle, (s, a, b) in enumerate(product(range(2), range(18), range(18))):
        if a < 17:
            held[s] = packed[(s << 5) | a]
            expected[s] = data[s][a]
        if b < 17:
            packed[((1-s) << 5) | b] = cycle
            data[1-s][b] = cycle
        assert held == expected
        concurrent += int(a < 17 and b < 17)
    assert concurrent == 578 and len(packed) == 34
    print(f"K PASS. {concurrent} simultaneous read/write address pairs plus held cycles.")


def select(records, row, k):
    banks = [[0]*640 for _ in range(8)]
    # Inactive register groups hold stale bits. Never observe those bits
    # during a split or live export. Copy refreshes the entire record.
    segmented = {1: [0]*8, 8: [0]*8, 32: [0]*8}

    def write(i, value):
        banks[i & 7][320*row + i//8] = value

    def read(i):
        return banks[i & 7][320*row + i//8]

    n = len(records)
    for i, record in enumerate(records):
        write(i, record)
    groups = ceil(n / 8)
    masks = [(1 << min(8, n - g*8)) - 1 for g in range(groups)]
    need, skip, threshold = k, n-k, 0
    splits, bank_reads = 0, 0
    for bit in reversed(range(32)):
        high = []
        for g in range(groups):
            splits += 1
            selected = 0
            for lane in range(8):
                record = banks[lane][320*row+g]
                value = (record >> (19 + bit)) & 1
                for width, held in segmented.items():
                    enabled = ((1 << width) - 1) << (19 + width*(bit//width))
                    held[lane] = (record & enabled) | (held[lane] & ~enabled)
                    assert (held[lane] >> (19 + bit)) & 1 == value
                selected |= value << lane
                bank_reads += 1
            high.append(selected & masks[g])
        ones = sum(h.bit_count() for h in high)
        if ones >= need:
            masks = high
            threshold |= 1 << bit
            skip = ones - need
        else:
            masks = [a ^ h for a, h in zip(masks, high)]
            need -= ones
    assert bank_reads == 8*splits and splits == 32*groups
    dest = 0
    for i in range(n):
        record = read(i)
        for held in segmented.values():
            held[i & 7] = record
        assert record == records[i] and dest <= i
        if record >> 19 == threshold and skip:
            skip -= 1
        elif record >> 19 >= threshold:
            write(dest, record)
            dest += 1
    assert skip == 0 and dest == k
    # Compare with stable top-k in original scan order. IDs increase with i.
    reference = sorted(sorted(records, reverse=True)[:k], key=lambda v: v & 0x7ffff)
    assert [read(i) for i in range(k)] == reference
    exported, held = [], None
    for cycle in range(2*k):
        if cycle % 2 == 0:
            held = read(len(exported)) & 0x7ffff
            for staged in segmented.values():
                lane = len(exported) & 7
                staged[lane] = (staged[lane] & ~0x7ffff) | held
        else:
            assert held == (reference[len(exported)] & 0x7ffff)
            assert all((s[len(exported) & 7] & 0x7ffff) == held for s in segmented.values())
            exported.append(held)
    assert len(exported) == k
    return splits


def test_candidates(rng):
    splits, runs = 0, 0
    for row in (0, 1):
        for n in [*range(17, 25), 1024, 2560]:
            for spread in (1, 32):
                records = [(rng.getrandbits(spread) << 19) | i for i in range(n)]
                splits += select(records, row, min(2048, n//2))
                runs += 1
        splits += select([(0xffffffff << 19) | i for i in range(1024)], row, 512)
        runs += 1
    print(f"Rank PASS. {runs} merges, both row offsets, all tails, ties, in-place copy, ID holds, "
          f"{splits} split groups and {8*splits} bank activations.")


def test_costs(out):
    costs = json.loads((out / "costs.json").read_text())
    raw = json.loads((out / "mats.json").read_text())
    assert costs["commit"] == LOCK["commit"]
    assert sum(b.words*b.width*b.count for b in SHARED.values()) == 480*8192
    assert sum(b.words*b.width*b.count for b in ENGINE.values()) == 44672*8
    for name, m in raw.items():
        rows, cols, dual, pitch, repair = map(float, name.split("_"))
        assert all(isfinite(v) and v > 0 for v in m.values())
        assert m["temperature_k"] == 300 and isclose(m["vdd_v"], .7)
        assert isclose(m["cell_m2"], rows*cols*16*34.43*pitch*(7e-9)**2)
        assert isclose(m["precharge_read_j"], m["col_f"]*.49*cols)
        assert m["row_f"] > 2e-10*m["row_m"] and m["col_f"] > 2e-10*m["col_m"]
        assert m["decoder_rows"] >= rows and m["dff_j"] > m["dff_clock_j"]
        assert isclose(m["m0_ohm_m"], 4.17e-8/(2*(20e-9)**2)/(1 - repair*5/20))
        assert isclose(m["m1_ohm_m"], 3.95e-8/(2*(28.5e-9)**2)/(1 - repair*5/28.5))
        assert isclose(m["row_ohm"], m["row_m"]*m["m0_ohm_m"])
        assert isclose(m["col_ohm"], m["col_m"]*m["m1_ohm_m"])
    previous = {}
    for case in CASES:
        scenario = costs["scenarios"][case]
        all_banks = {**scenario["sram"], **scenario.get("primitives", {}),
                     **{k: b for k, b in scenario.items() if k not in ("sram", "primitives")}}
        for name, bank in all_banks.items():
            assert bank["installed_bits"] >= bank["words"]*bank["width"]
            assert isclose(bank["area_um2"], sum(bank["area_components_um2"].values()))
            assert bank["area_um2"] > bank["area_components_um2"]["cell"]
            assert bank["leakage_uw"] > bank["leakage_components_uw"]["cell"]
            assert isclose(bank["write_fixed_pj"] + bank["write_per_bit_pj"]*bank["write_bits"],
                           bank["write_pj"])
            assert bank["write_fixed_pj"] > 0 and bank["write_per_bit_pj"] > 0
            for event, e in bank["events"].items():
                assert 0 < e["included_capture_clock_pj"] < bank["ungated_internal_clock_pj"]
                assert e["included_capture_clock_pj"] < e["components_pj"]["captures"]
                assert isclose(sum(e["components_pj"].values()), bank[event+"_pj"])
                assert isclose(sum(e["path_ps"].values()), bank[event+"_ps"])
            for key in ("area_um2", "leakage_uw", "read_ps", "write_ps", "read_pj", "write_pj",
                        "split_read_pj", "export_read_pj"):
                x = bank[key]
                assert isfinite(x) and x > 0 and x >= previous.get((name, key), 0), (case, name, key)
                previous[name, key] = x
        order = ["candidate", "optimized_candidate", "candidate_cim"]
        assert [all_banks[n]["events"]["split_read"]["columns"] for n in order] == [51, 32, 8]
        assert [all_banks[n]["events"]["export_read"]["columns"] for n in order] == [51, 19, 19]
        assert all(all_banks[n]["events"]["write"]["columns"] == 51 for n in order)
        assert all_banks["metadata"]["write_bits"] == 32
        assert all_banks["q_cim"]["events"]["read"]["mats"] == 8
        assert all_banks["optimized_key"]["dual"]
        for b in all_banks.values():
            if b["dual"]:
                clock = sum(b["events"][op]["included_capture_clock_pj"] for op in ("read", "write"))
                assert clock <= b["ungated_internal_clock_pj"]*(1 + 1e-12)
    probes = json.loads((out / "sensitivities.json").read_text())
    equal = probes["matched_delivery"]["banks"]
    assert equal["query"]["read_pj"] == equal["optimized_query"]["read_pj"]
    for role, b in probes["ideal_bank_wires"]["banks"].items():
        assert b["events"]["read"]["path_ps"]["wire"] == 0
        assert probes["full_recharge"]["banks"][role]["read_pj"] > b["read_pj"]
        assert probes["literal_barrier"]["banks"][role]["read_ps"] < equal[role]["read_ps"]
    for case in CASES:
        assert 2*probes["short_key"][case]["installed_bits"] == 34*512
        scenario = costs["scenarios"][case]
        digital = scenario["optimized_segmented_candidate"]
        if "primitives" in scenario:
            check_2rw(scenario["primitives"])
        assert digital == scenario["candidate_cim"]
        gated = scenario["selected_candidate_cim"]
        isolated = probes["isolated_candidate_cim"][case]
        assert gated["area_um2"] > digital["area_um2"] and gated["leakage_uw"] > digital["leakage_uw"]
        assert gated["read_pj"] > digital["read_pj"] and gated["write_pj"] > digital["write_pj"]
        assert gated["split_read_ps"] > digital["split_read_ps"]
        assert gated["events"]["export_read"] == digital["events"]["export_read"]
        assert gated["events"]["split_read"]["columns"] == 8
        assert gated["events"]["split_read"]["sense_columns"] == 1
        de, ge, ie = (b["events"]["split_read"]["components_pj"] for b in (digital, gated, isolated))
        assert ge["precharge"] == de["precharge"] == 8*ie["precharge"]
        assert de["sense"] == 8*ge["sense"] == 8*ie["sense"]
        assert all(ge[t] == de[t] for t in ("row", "depth_mux", "data_wire"))
        assert isclose(gated["split_read_pj"] - isolated["split_read_pj"], 7/8*ge["precharge"])
        assert all(gated[t] == isolated[t] for t in ("area_um2", "leakage_uw", "read_pj", "write_pj"))
    print(f"Circuit PASS. {len(raw)} mat configurations, {len(all_banks)} bank cases and {len(CASES)} scenarios.")


def check_2rw(sweep):
    ref, rw = sweep["512x64_1r1w_mux2"], sweep["512x64_2rw_mux2"]
    assert rw["installed_bits"] == 512*64 and rw["post_mux"] == 2
    assert rw["mat_rows"] == 256 and list(rw["mat_columns"]) == [128]
    for section in ("area_components_um2", "leakage_components_uw"):
        for item in ("cell", "decoder", "precharge"):
            assert rw[section][item] == ref[section][item]
        for item in ("sense", "driver", "depth_mux", "write_mask"):
            assert rw[section][item] == 2*ref[section][item]
    for cmd in ("read", "write"):
        assert rw["terminal_probe"][cmd+"_pj"] > rw[cmd+"_pj"] > ref[cmd+"_pj"]
        assert rw[cmd+"_ps"] > ref[cmd+"_ps"]
    for pair in ("RR", "RW", "WW"):
        energy = sum(rw["read_pj"] if c == "R" else rw["write_pj"] for c in pair)
        assert rw["two_active_pj"][pair] == energy
    print("2RW PASS. Duplicated port periphery, mux and concurrent access sums.")


def test_guards():
    with TemporaryDirectory() as d:
        path = Path(d)
        (path / next(iter(LOCK["sha256"]))).write_bytes(b"modified")
        try:
            prepare(path, path)
        except ValueError as exc:
            assert "SHA-256" in str(exc)
        else:
            raise AssertionError("Missing source drift rejection")
    for args in [(32, 64, 1024), (0, 64), (128, 32, 32, 1), (1024, 128, 33)]:
        try:
            primitive(*args)
        except ValueError:
            continue
        raise AssertionError(f"Accepted unsupported geometry {args}")
    print("Guards PASS. Source corruption and unsupported tile specifications rejected.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    seed = Random(0xE137)
    test_guards()
    test_query(seed)
    test_keys()
    test_candidates(seed)
    test_costs(args.out)
