"""CPU checks of prepared batch identity, launch order and CUDA event boundaries."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import batched


ARMS = ("serial", "pipeline", "barrier", "batched")


class BatchedTest(unittest.TestCase):
    def test_order(self):
        self.assertEqual(batched.ARMS, ARMS)
        rotations = [ARMS[i:] + ARMS[:i] for i in range(4)]
        cycle = rotations + [r[::-1] for r in rotations]
        self.assertEqual([batched.order(i) for i in range(21)], cycle * 2 + cycle[:5])

    def test_barrier(self):
        for n in (1, 4, 8):
            log = []
            def graph(op, i):
                return Obj(replay=lambda: log.append((op, i)))
            requests = [Obj(producer=graph("index", i), consumer=graph("consume", i)) for i in range(n)]
            batched.barrier(requests)
            self.assertEqual(log, [(op, i) for op in ("index", "consume") for i in range(n)])

    def test_identity(self):
        self.assertEqual(set(batched.MATCH), {
            "workload", "context", "rows", "seed", "contract", "weights_sha256", "inputs_sha256",
            "hidden_sha256", "ids_sha256", "maps_sha256", "output_sha256", "lse_sha256", "results_sha256",
        })
        records = [{key: f"{key}-{i}" for key in batched.MATCH} for i in range(4)]
        batched.confirm_identity([dict(r) for r in records], records)
        with self.assertRaises(ValueError):
            batched.confirm_identity([], [])
        for rows in ([], records[:-1], records[::-1]):
            with self.assertRaises(ValueError):
                batched.confirm_identity(rows, records)
        for key in batched.MATCH:
            rows = [dict(r) for r in records]
            rows[-1][key] = "changed"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                batched.confirm_identity(rows, records)
        for key in ("ids_sha256", "inputs_sha256", "seed"):
            rows = [dict(r) for r in records]
            rows[-1][key] = rows[0][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Duplicate"):
                batched.confirm_identity(rows, rows)

    def simulate(self, name, n, tier, corrupt=None):
        """Exercise the real four launch paths with an event log instead of CUDA."""
        log = []
        main = Obj(wait_stream=lambda s: log.append("join" if s is side else "wrong stream"))
        side = Obj(wait_event=lambda e: log.append(("wait", e.i)))
        labels = iter(("start", "stop"))

        class Event:
            def __init__(self, enable_timing):
                self.label = next(labels) if enable_timing else "untimed"

            def record(self):
                log.append(self.label)

            def synchronize(self):
                log.append("sync " + self.label)

            def elapsed_time(self, stop):
                return 0.125 if (self.label, stop.label) == ("start", "stop") else 0

        cuda = Obj(Event=Event, current_stream=lambda: main, Stream=lambda: side,
                   stream=lambda s: nullcontext(), synchronize=lambda: log.append("sync"),
                   empty_cache=lambda: None, reset_peak_memory_stats=lambda: None,
                   max_memory_allocated=lambda: 1)
        torch = Obj(cuda=cuda, equal=lambda x, y: x.value == y.value)

        def tensor(value):
            t = Obj(value=value, dtype="int", shape=(1,), is_floating_point=lambda: False)
            t.fill_ = lambda v: setattr(t, "value", v)
            return t

        def request(i):
            def graph(op):
                return Obj(replay=lambda: log.append((op, i)))
            record = dict(workload=name, seed=i, inputs_sha256=i, results_sha256=i+10,
                          ids_sha256=i+20, validation=dict(selected_score_bits_sha256=i+30))
            op = Obj(inputs=[tensor(i)], results=[tensor(i+10)], consumer=Obj(out_lse=tensor(i+40)))
            return Obj(record=record, op=op,
                       clear_outputs=lambda: log.append("clear"), verify=lambda: log.append("verify"),
                       serial=graph("serial"), producer=graph("index"), consumer=graph("consume"),
                       ready=Obj(i=i, record=lambda s: log.append(("ready", i if s is main else -1))))

        def batched_tensor(field, base):
            def split(rows):
                self.assertEqual(rows, 1024)
                return [tensor(base + i + int(corrupt == field and i == n-1)) for i in range(n)]
            return Obj(split=split, fill_=lambda _: None)

        class Backend:
            def __init__(self, ops):
                self.inputs = [op.inputs for op in ops]
                self.results = [[tensor(-2)] for _ in ops]
                self.ids = batched_tensor("ids", 20)
                self.flat = name in ("glm", "ax", "mistral")
                if self.flat:
                    self.lse = batched_tensor("lse", 40)

            def index(self, scored=False):
                if scored:
                    return self.ids, batched_tensor("scores", 30)
                log.append("I")

            def mapping(self):
                log.append("M")

            def attention(self):
                log.append("A")
                for i, (t,) in enumerate(self.results):
                    t.fill_(i + 10 + int(corrupt == "results" and i == n-1))

        def capture(_, steps, marked, timing):
            self.assertEqual(marked, timing)
            def replay():
                log.append("probe" if marked else "full")
                for step in steps:
                    step()
            def marker(time):
                return Obj(time=time, elapsed_time=lambda end: end.time - time)
            return Obj(replay=replay), [marker(i) for i in range(4)] if marked else []

        kernel = {"ernie": "_sink_attention", "kimi": "_bf16_attention",
                  "dots_bf": "_bf16_attention"}.get(name, "mla_prefill")
        def profile(activities):
            self.assertEqual(activities, ["CUDA"])
            start = len(log)

            def events():
                self.assertEqual(log[-1], "sync")
                names = [str(item) for item in log[start:-1]]
                if "full" in names:
                    names = ["sm120_dsa_indexer::score_kernel", kernel]
                    if corrupt == "extra":
                        names.append(kernel)
                    if corrupt == "missing":
                        names.pop(0)
                if corrupt == "empty":
                    names = []
                return [Obj(name=kernel, device_type="CPU")] + [Obj(name=s, device_type="CUDA") for s in names]
            return nullcontext(Obj(events=events))

        torch.profiler = Obj(ProfilerActivity=Obj(CUDA="CUDA"), profile=profile)
        backend = "batched_csa" if name == "csa" else "batched_dsa"
        modules = {backend: Obj(**{"BatchedCSA" if name == "csa" else "BatchedDSA": Backend}),
                   "batch": Obj(digest=lambda t: t.value),
                   "capture": Obj(graph_for=capture, telemetry=lambda _: log.append("telemetry"))}
        with patch.dict(sys.modules, modules):
            result = batched.run_case(torch, [request(i) for i in range(n)], tier, "device")
        return result, log

    def test_four_timed_arms(self):
        for name, n in (("csa", 1), ("glm", 4), ("dots_bf", 8), ("ernie", 8)):
            with self.subTest(profile=name, batch=n):
                result, log = self.simulate(name, n, "confirm")
                self.assertTrue(result["verified"] and result["inputs_verified"])
                before, after = [i for i, item in enumerate(log) if item == "telemetry"]
                patterns = dict(serial=[("serial", i) for i in range(n)],
                                pipeline=[(op, i) for i in range(n)
                                          for op in ("index", "ready", "wait", "consume")] + ["join"],
                                barrier=[(op, i) for op in ("index", "consume") for i in range(n)],
                                batched=["full", "I", "M", "A"])
                intervals, samples = [], []
                for i in range(21):
                    for arm in batched.order(i):
                        intervals.extend(["start", *patterns[arm], "stop", "sync stop"])
                        samples.append(dict(pair=i, arm=arm, unmarked_us=125))
                self.assertEqual(log[before+1:after], intervals)
                self.assertEqual(result["samples"], samples)
                self.assertEqual(result["control_traces"],
                                 {arm: list(map(str, patterns[arm])) for arm in ARMS[:-1]})
                self.assertEqual(len(result["launch_trace"]), 2)
                self.assertEqual(log[after:].count("probe"), 21)
                self.assertEqual(result["probes"], [dict(index_us=1000, map_attention_us=2000,
                                                         marked_us=3000)] * 21)

    def test_check_exports_no_timings(self):
        result, _ = self.simulate("csa", 4, "check")
        self.assertEqual(result["samples"], [])
        self.assertEqual(result["probes"], [])

    def test_reject_last_request_corruption(self):
        for field, message in (("ids", "IDs changed"), ("scores", "scores changed"),
                               ("lse", "LSE mismatch"), ("results", "request 7")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.simulate("ax", 8, "confirm", corrupt=field)

    def test_reject_invalid_trace(self):
        for field, message in (("empty", "CUDA kernel trace"), ("missing", "index dispatcher"),
                               ("extra", "attention dispatcher")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.simulate("kimi", 4, "check", corrupt=field)


if __name__ == "__main__":
    unittest.main()
