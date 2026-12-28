"""CPU contract checks for the staged sparse batch capture."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest

import prepared


class Prepared(unittest.TestCase):
    def test_no_preparation(self):
        def record(_, stages, marked, timing):
            self.assertEqual(marked, timing)
            return tuple(stages), list(range(len(stages) + 1)) if marked else []
        op = SimpleNamespace(index="index", mapping="map", attention="attention")
        serial, producer, consumer, marked, events = prepared.graphs(None, op, True, record)
        self.assertEqual(serial, ("index", "map", "attention"))
        self.assertEqual(serial, producer + consumer)
        self.assertEqual(marked, serial)
        self.assertEqual(events, [0, 1, 2, 3])
        self.assertEqual(prepared.graphs(None, op, False, record)[-2:], (None, []))

    def test_no_slot_reuse_and_final_join(self):
        log = []
        main = SimpleNamespace(wait_stream=lambda s: log.append(("join", s is side)))
        side = SimpleNamespace(wait_event=lambda event: log.append(("wait", event.i)))
        cuda = SimpleNamespace(current_stream=lambda: main, stream=lambda s: nullcontext())
        def request(i):
            def graph(op):
                return SimpleNamespace(replay=lambda: log.append((op, i)))
            event = SimpleNamespace(i=i, record=lambda s: log.append(("ready", i if s is main else -1)))
            return SimpleNamespace(serial=graph("serial"), producer=graph("index"),
                                   consumer=graph("consume"), ready=event)
        requests = [request(i) for i in range(8)]
        prepared.submit(cuda, requests, None)
        self.assertEqual(log, [("serial", i) for i in range(8)])
        log.clear()
        prepared.submit(cuda, requests, side)
        self.assertEqual(log, [(step, i) for i in range(8)
                               for step in ("index", "ready", "wait", "consume")] + [("join", True)])

    def test_matrix(self):
        self.assertEqual([prepared.counts(n) for n in prepared.LENGTHS],
                         [[1, 4], [1, 8], [1, 8], [1, 8]])
        self.assertEqual(len(prepared.SHAPES) + 1, 7)
        args = SimpleNamespace(counts=[1, 4], tier="confirm", offset=100000, uuid="test")
        with self.assertRaises(ValueError):
            prepared.benchmark.check_args(args)

    def test_clear_only_outputs(self):
        writes = []
        out = SimpleNamespace(is_floating_point=lambda: False, fill_=writes.append)
        req = prepared.Request.__new__(prepared.Request)
        req.op = SimpleNamespace(inputs=[object()], results=[out], prepared=[object()])
        req.clear_outputs()
        self.assertEqual(writes, [-2])


if __name__ == "__main__":
    unittest.main()
