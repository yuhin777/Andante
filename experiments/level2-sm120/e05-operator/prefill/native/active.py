"""Native graph controls with B active slots and one or two resident banks."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().with_name("package4")))
import capture


COUNTS = (1, 2, 4, 8, 16, 32)
POLICIES = ("serial", "two_stream")


class Request:
    def __init__(self, torch, name, context, index_id, banks, seed_offset):
        from batch import digest
        seed = (713 if name == "csa" else 20261210) + seed_offset + 97 * index_id
        # Retain closures and their private operands throughout graph replay.
        self.fixture = (capture.csa_request(torch, context, seed) if name == "csa"
                        else capture.dsa_request(torch, name, context, seed))
        index, mapping, attention, ids, output, maps, lse, validation = self.fixture
        self.results = [ids, *maps.values(), output] + ([] if lse is None else [lse])
        self.reference = digest(*self.results)
        self.record = dict(slot=index_id // banks, bank=index_id % banks, seed=seed,
                           validation=validation, ids_sha256=digest(ids),
                           output_sha256=digest(output),
                           lse_sha256=None if lse is None else digest(lse),
                           maps_sha256={k: digest(v) for k, v in maps.items()})
        self.producer, _ = capture.graph_for(torch, [index], False, False)
        stages = [mapping, attention] if mapping else [attention]
        self.consumer, _ = capture.graph_for(torch, stages, False, False)
        self.ready, self.consumed = torch.cuda.Event(), torch.cuda.Event()

    def poison(self):
        _, _, _, ids, output, maps, lse, _ = self.fixture
        ids.fill_(-2)
        for name, values in maps.items():
            if not name.startswith("table"):
                values.fill_(-2)
        output.fill_(float("nan"))
        if lse is not None:
            lse.fill_(float("nan"))

    def check(self):
        from batch import digest
        if digest(*self.results) != self.reference:
            raise ValueError(f"Graph replay diverged for request seed {self.record['seed']}")


def replay(cuda, banks, side, repeats):
    """Issue on the current stream and join all consumers there before returning."""
    main = cuda.current_stream()
    for turn in range(repeats):
        for slot, request in enumerate(banks[turn % len(banks)]):
            if side is not None and turn:
                # The slot stays busy until the preceding bank's reader releases it.
                previous = banks[(turn - 1) % len(banks)][slot]
                main.wait_event(previous.consumed)
            request.producer.replay()
            if side is None:
                request.consumer.replay()
            else:
                request.ready.record(main)
                with cuda.stream(side):
                    side.wait_event(request.ready)
                    request.consumer.replay()
                    request.consumed.record(side)
    if side is not None:
        main.wait_stream(side)


def compare(cuda, requests, repeats, device, measure, bank_count=1):
    banks = [requests[i::bank_count] for i in range(bank_count)]
    count = len(banks[0])
    streams = dict(serial=None, two_stream=cuda.Stream())
    for side in streams.values():
        for passes in (1, repeats):
            for request in requests:
                request.poison()
            replay(cuda, banks, side, passes)
            for request in (banks[0] if passes == 1 else requests):
                request.check()
    row = dict(batch=count, resident_requests=len(requests),
               rows_per_window=count * repeats * capture.ROWS,
               verified=list(streams), replay_counts=[1, repeats])
    if measure:
        pairs = [(name, cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
                 for i in range(21) for name in (POLICIES if i % 2 == 0 else POLICIES[::-1])]
        for _, start, end in pairs:
            start.record()
            end.record()
        for side in streams.values():
            replay(cuda, banks, side, 10)
        cuda.synchronize()
        row.update(warmups=10, before=capture.telemetry(device))
        for name, start, end in pairs:
            start.record()
            replay(cuda, banks, streams[name], repeats)
            end.record()
        cuda.synchronize()
        row.update(after=capture.telemetry(device))
        for request in requests:
            request.check()
        for policy in streams:
            samples = [1000 * a.elapsed_time(b) for name, a, b in pairs if name == policy]
            row[policy] = dict(window_us=samples, median_us=statistics.median(samples))
    return row


def sweep(torch, name, context, args, device, hashes):
    gc.collect()
    cuda = torch.cuda
    counts = [n for n in COUNTS if n <= args.max_b]
    banks = 2 if args.alternate else 1
    record = dict(workload=name, context=context, mode=args.mode, device=device,
                  rows=capture.ROWS, repeats=args.repeats, inputs="prepared",
                  seed_offset=args.seed_offset, resident_banks=banks,
                  history_policy="alternate" if args.alternate else "repeat",
                  source_hashes=hashes, compact_csa=name == "csa", replenishment=False,
                  active_counts=counts, requests=[], controls=[])
    requests = []
    peak = resident = 0
    for count in counts:
        target = count * banks
        while len(requests) < target:
            cuda.empty_cache()
            free, total = cuda.mem_get_info()
            # Budget the last validation peak plus all earlier additions at this B.
            required = peak + resident * (target - len(requests) - 1)
            if free < required + total // 10:
                record["capacity_stop"] = dict(next_batch=count, free_bytes=free,
                                               required_bytes=required, resident_bytes=resident,
                                               peak_increment_bytes=peak, reserve_bytes=total // 10)
                return record
            cuda.reset_peak_memory_stats()
            before = cuda.memory_allocated()
            request = Request(torch, name, context, len(requests), banks, args.seed_offset)
            peak = max(peak, cuda.max_memory_allocated() - before)
            resident = max(resident, cuda.memory_allocated() - before)
            requests.append(request)
            record["requests"].append(request.record)
        for key in ("ids_sha256", "output_sha256"):
            if len({req.record[key] for req in requests}) != target:
                raise ValueError(f"Requests unexpectedly share {key}")
        row = compare(cuda, requests, args.repeats, device, args.mode == "measure", banks)
        row.update(allocated_bytes=cuda.memory_allocated(), peak_increment_bytes=peak)
        record["controls"].append(row)
        print(name, context, count, row["verified"], flush=True)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--context", nargs="+", choices=capture.LENGTHS, type=int, default=[131072])
    cli.add_argument("--workload", nargs="+", choices=capture.PROFILES, default=capture.PROFILES)
    cli.add_argument("--mode", choices=("check", "measure"), default="check")
    cli.add_argument("--uuid", help="Required physical RTX 5090 UUID for measurement")
    cli.add_argument("--max-b", choices=COUNTS, type=int, default=2)
    cli.add_argument("--repeats", choices=(2, 8, 32), type=int, default=2)
    cli.add_argument("--seed-offset", type=int, default=0)
    cli.add_argument("--alternate", action="store_true", help="Cycle two private banks per slot")
    args = cli.parse_args()
    if not 0 <= args.seed_offset <= 2**31 - 1:
        cli.error("--seed-offset must be a nonnegative 31-bit integer")
    if not __debug__:
        raise ValueError("The baseline requires Python assertions")
    hashes = capture.sources()
    hashes["active.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one device")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode(args.mode, p.name, (p.major, p.minor), p.multi_processor_count,
                       str(p.uuid), args.uuid)
    torch.backends.cuda.matmul.allow_tf32 = False
    from reference import metadata
    device = metadata()
    device["flashinfer"] = capture.version("flashinfer-python")
    for context in args.context:
        dest = args.output / str(context)
        dest.mkdir(parents=True, exist_ok=True)
        for name in args.workload:
            record = sweep(torch, name, context, args, device, hashes)
            with (dest / (name + ".json")).open("x") as f:
                json.dump(record, f, indent=2, allow_nan=False)
                f.write("\n")


if __name__ == "__main__":
    main()
