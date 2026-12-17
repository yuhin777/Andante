"""Pair stock and selector controls on E1 cached-prefill inputs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import tvm_ffi
from flashinfer.experimental.sm120_dsa_indexer import _api

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared-baseline"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sm120/kernels/csa"))
from batch import Batch, digest
from sweep import SEED

SAMPLE, SCAN, EXACT, RESIDENT, TAU, FINALIZE, ROWS = (1 << i for i in range(7))
NAMES = {SAMPLE: "sample", SCAN: "scan", EXACT: "exact", RESIDENT: "resident"}


def measure(graphs, prepare, reps):
    """Replay each arm on the original incoming scratch, in alternating order."""
    result = {role: [] for role in graphs}
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for rep in range(-3, reps):
        roles = list(graphs)
        if rep % 2:
            roles.reverse()
        for role in roles:
            prepare(role)
            begin.record()
            graphs[role].replay()
            end.record()
            end.synchronize()
            if rep >= 0:
                result[role].append(begin.elapsed_time(end) * 1000)
    return result


def check_winners(dense, lengths, ids):
    """The smallest winning (score,ID) must outrank every loser, including ties."""
    ties = checksum = 0
    keys = torch.arange(dense.shape[1], device="cuda")
    for first in range(0, len(ids), 64):
        row = slice(first, first + 64)
        index = ids[row].long()
        assert (index[:, 1:] > index[:, :-1]).all() and (index[:, 0] >= 0).all()
        assert (index[:, -1] < lengths[row]).all()
        values = dense[row]
        selected = values.gather(1, index)
        kth = selected.min(1, keepdim=True).values
        cut = torch.where(selected == kth, index, dense.shape[1]).min(1, keepdim=True).values
        visible = keys < lengths[row, None]
        wins = ((values > kth) | ((values == kth) & (keys >= cut))) & visible
        assert (wins.sum(1) == 512).all() and wins.gather(1, index).all()
        ties += int((((values == kth) & (keys < cut) & visible).any(1)).sum())
        checksum += int(torch.where(visible, values.view(torch.int32).long() & 0xffffffff, 0).sum())
    return ties, checksum


class Arguments:
    def run(self, *args):
        self.args = list(args)


def prepare_selection(path, *, single_long=False):
    """Capture identical validated inputs for the scan, forced and pacing runs."""
    point = json.loads(path.read_text())
    if (point["status"], point["rows_per_request"], point["seed"]) != ("ok", 1024, SEED):
        raise ValueError("Expected a validated E1 fixture with 1024 fresh rows")
    if single_long and (point["batch"], point["length"]) != (1, 512 * 1024):
        raise ValueError("This control requires a B1, 512 Ki-token fixture")
    case = Batch(point["batch"], point["length"], SEED, 1024, compact=True)
    assert case.fixture_fingerprints() == point["fixture_sha256"]
    _, weights = case.prepare()
    case.select(weights)
    expected = case.ids.clone()
    assert [digest(x) for x in expected.chunk(case.batch)] == [r["ids_sha256"] for r in point["correctness"]]
    captured = Arguments()
    with patch.object(_api, "_module", return_value=captured):
        case.select(weights)
    return point, case, weights, expected, captured.args


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=13)
    opt = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    stem = opt.point.stem
    opt.output.mkdir(parents=True, exist_ok=True)
    point, case, weights, expected, a = prepare_selection(opt.point)
    starts, ends, tau, counts = a[11:15]
    fb_rows, fb_counts, ids = a[18:21]
    prefix, xs, slots = a[22:25]
    long = a[31]
    scan_rows = a[16].shape[0] if long else case.nr
    stride = case.nkeys
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    modules = {role: tvm_ffi.load_module(str((opt.build / role / "sm120_dsa_indexer.so").resolve()))
               for role in ("stock", "trace", "bypass", "dump", "replay", "read", "stock_sink", "replay_sink")}
    checksum = torch.zeros((4, sms, 64), device="cuda", dtype=torch.int64)
    dense = torch.empty((scan_rows, stride), device="cuda")
    score_time = torch.zeros((4, sms, 8), device="cuda", dtype=torch.int64)
    winner_time = torch.zeros(scan_rows, device="cuda", dtype=torch.int64)

    def run(role, stages, occupancy=False, interval_ns=0):
        mod = modules[role]
        mod.configure(stages, first, stride, checksum.data_ptr(), dense.data_ptr(),
                      score_time.data_ptr(), winner_time.data_ptr(), occupancy, interval_ns)
        mod.run(*a)

    first = 0
    run("stock", ROWS)
    torch.cuda.synchronize()
    report = dict(point=stem, start_utc=started, batch=case.batch, rows=case.nr, keys_per_request=stride,
                  pdl=bool(a[32]), fixture=point["fixture_sha256"], ids_sha256=digest(expected),
                  route="sample/scan/exact" if long else "resident", chunks=[])
    report["input_sha256"] = {name: digest(value) for name, value in (
        ("q", case.q_index), ("weights", weights), ("k", case.k), ("ks", case.ks), ("qs", case.qs))}
    arrays = {}
    for first in range(0, case.nr, scan_rows):
        sl = slice(first, first + scan_rows)
        n = len(expected[sl])
        lengths = ends[sl] - starts[sl]
        active = SCAN if long else RESIDENT
        phases = (SAMPLE, SCAN, EXACT) if long else (RESIDENT,)
        all_stages = SAMPLE | TAU | SCAN | FINALIZE | EXACT if long else RESIDENT
        ids[sl].fill_(-2)
        run("stock", all_stages, first == 0)
        torch.cuda.synchronize()
        assert torch.equal(ids[sl], expected[sl])
        num_fb = int(fb_counts[0]) if long else 0
        fallback = fb_rows[0, :num_fb].clone().long()
        state_done = xs[fallback].clone() if num_fb else None
        if long:
            assert int(fb_counts[1]) == 0
            schedule_prefix = prefix[:n // 2].clone()
            schedule_tau = tau[:n].clone()
            schedule_slots = slots[:n].clone()
            fb_counts_snapshot = fb_counts[:2].clone()
            arrays[f"tau_{first}"] = schedule_tau.cpu().numpy()
            arrays[f"tile_prefix_{first}"] = schedule_prefix.cpu().numpy()
            arrays[f"sample_slots_{first}"] = schedule_slots.cpu().numpy()
            arrays[f"fallback_{first}"] = fallback.cpu().numpy()
            arrays[f"need_ids_{first}"] = xs[fallback, 5].cpu().numpy()
        arrays[f"visible_{first}"] = lengths.cpu().numpy()

        checksum.zero_()
        run("dump", active)
        dumped = int(checksum[active.bit_length()-1].sum())
        ties, dense_sum = check_winners(dense, lengths, expected[sl])
        assert dumped == dense_sum
        ids[sl].fill_(-2)
        run("replay", all_stages)
        torch.cuda.synchronize()
        assert torch.equal(ids[sl], expected[sl]), f"score-stream replay IDs: {stem}/{first}"
        for role in ("stock_sink", "replay_sink"):
            ids[sl].fill_(-2)
            run(role, all_stages)
            assert torch.equal(ids[sl], expected[sl]), f"{role} IDs: {stem}/{first}"
        if long:
            assert torch.equal(schedule_tau, tau[:n])
            assert torch.equal(schedule_prefix, prefix[:n // 2])
            assert int(fb_counts[0]) == num_fb

        query_tiles = ((ends[sl].reshape(-1, 2).amax(1) - (starts[sl][::2] // 128) * 128 + 127) // 128)
        samples = int(schedule_slots.sum()) if long else 0
        scanned = int(query_tiles.sum()) * 2 * 128
        rescan_scores = rescan_padded = 0
        if num_fb:
            passes = 4 + 3 * (state_done[:, 5] != 0).int()
            rescan_scores = int((lengths[fallback].long() * passes).sum())
            exact_tiles = (ends[sl][fallback] - starts[sl][fallback] // 128 * 128 + 127) // 128
            rescan_padded = int((exact_tiles.long() * passes * 128).sum())
        record = dict(first_row=first, rows=n, useful_scores=int(lengths.sum()), scan_tile_lanes=scanned,
                      sample_tile_lanes=samples, rescan_visible_scores=rescan_scores,
                      rescan_tile_lanes=rescan_padded, fallback_rows=num_fb, boundary_tie_rows=ties,
                      visible_sum_u64=dense_sum, intervals_us={})

        for stage in phases:
            phase_name = NAMES[stage]
            if stage == EXACT and num_fb:
                # Snapshot each listed row after the scan finalizer, before exact.
                run("stock", SAMPLE | TAU | SCAN | FINALIZE)
                assert set(fb_rows[0, :num_fb].tolist()) == set(fallback.tolist())
                initial_state = xs[fallback].clone()
            roles = ("stock", "stock_sink", "bypass")
            if stage == active:
                roles += ("replay", "replay_sink", "read")

            def prepare(role):
                if stage == SCAN:
                    counts[:n].zero_()
                elif stage == EXACT and num_fb:
                    fb_rows[0, :num_fb] = fallback.int()
                    fb_counts[:2].copy_(fb_counts_snapshot)
                    if role in ("stock", "stock_sink"):
                        xs[fallback] = initial_state
                        a[16][fallback, :2048] = 0
                        counts[fallback] = 0
                    else:
                        xs[fallback] = state_done

            graphs = {}
            for role in roles:
                prepare(role)
                run(role, stage, first == 0)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run(role, stage)
                graphs[role] = graph
            record["intervals_us"][phase_name] = measure(graphs, prepare, opt.pairs)
            sums = []
            for role in ("read", "bypass", "stock_sink", "replay_sink"):
                checksum.zero_()
                prepare(role)
                run(role, stage)
                sums.append(int(checksum[stage.bit_length()-1].sum()))
            assert len(set(sums)) == 1, sums
            if stage == active:
                assert sums[0] == dense_sum
            record[phase_name + "_sum_u64"] = sums[0]

        if case.batch == 1 and long:
            sweep = {}
            for interval in (0, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072):
                graphs = {}
                for role in ("replay_sink", "read"):
                    counts.zero_()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        run(role, SCAN, interval_ns=interval)
                    graphs[role] = graph
                sweep[interval] = measure(graphs, lambda role: counts.zero_(), opt.pairs)
            record["paced_replay_us"] = sweep

        tail = []
        for _ in range(5):
            winner_time.zero_()
            score_time.zero_()
            ids[sl].fill_(-2)
            run("trace", all_stages)
            torch.cuda.synchronize()
            assert torch.equal(ids[sl], expected[sl])
            assert (winner_time[:n] > 0).all()
            last = int(score_time.max())
            assert last > 0
            delta = (int(winner_time[:n].max()) - last) / 1000
            assert delta >= 0
            tail.append(delta)
        record["last_score_to_last_ids_us"] = tail
        report["chunks"].append(record)
        print(stem, first, n, "validated", flush=True)
    np.savez_compressed(opt.output / f"{stem}-schedule.npz", **arrays)
    report["end_utc"] = datetime.now(timezone.utc).isoformat()
    (opt.output / f"{stem}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
