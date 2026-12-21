"""CPU checks for isolated prepared consumer counter collection."""

from types import SimpleNamespace
from hashlib import sha256
import unittest

import solo_counters as solo


class SoloCounters(unittest.TestCase):
    def test_logical_offers(self):
        for name, total in (("csa", 902037504), ("glm", 1244422144), ("ernie", 10418651136),
                            ("mistral", 1526726656), ("ax", 1526726656),
                            ("kimi", 7470055424), ("dots_bf", 9957277696)):
            row = solo.traffic(name)
            self.assertEqual(row["total_bytes"], total)
            self.assertEqual(row["kv_bytes"], row["visits"] * row["head_passes"] * row["record_bytes"])
            self.assertEqual(row["total_bytes"], row["kv_bytes"] + row["ids_bytes"] + row["main_io_bytes"])

    def test_identity(self):
        row = dict(workload="glm", context=131072, seed=20461210, rows=1024,
                   contract="dsa", hidden_sha256="h", weights_sha256="w",
                   inputs_sha256="i", ids_sha256="j", maps_sha256={"support": "s"},
                   validation={"selected_score_bits_sha256": "b", "backend": "vendor"},
                   output_sha256="o", lse_sha256=None, results_sha256="r")
        self.assertTrue(all(solo.check(row, row).values()))
        for field in row:
            if field in ("results_sha256", "output_sha256", "lse_sha256"):
                self.assertFalse(solo.check(dict(row, **{field: "x"}), row)[field])
            elif field == "validation":
                for key in row[field]:
                    with self.assertRaises(ValueError):
                        solo.check(dict(row, validation=dict(row[field], **{key: "x"})), row)
            else:
                with self.assertRaises(ValueError):
                    solo.check(dict(row, **{field: "x"}), row)

    def test_address_replay(self):
        raw = b"01234567"
        target = dict(workload="glm", seed=42, context=131072, rows=1024, contract="dsa",
                      ids_sha256=sha256(raw).hexdigest(), maps_sha256={"mapped": "m"},
                      validation={"backend": "A"})
        local = dict(target, ids_sha256="generated", inputs_sha256="local")
        path = SimpleNamespace(read_bytes=lambda: raw)
        launch = []
        ids = SimpleNamespace(numel=lambda: 2, copy_=lambda x: launch.append("copy"))
        kv = SimpleNamespace(is_contiguous=lambda: True, shape=(131072, 528), stride=lambda: (528, 1),
                             element_size=lambda: 1, dtype="torch.uint8")
        op = SimpleNamespace(ids=ids, record=local, kv=kv, lse=None, maps={"mapped": "m"},
                             output="out", results=[ids, "m", "out"], mapping=lambda: launch.append("map"),
                             attention=lambda: launch.append("attention"))
        torch = SimpleNamespace(frombuffer=lambda x, dtype: SimpleNamespace(view_as=lambda _: x),
                                int32="int32", isfinite=lambda _: SimpleNamespace(all=lambda: True))
        def digest(*x):
            if len(x) > 1:
                return "new"
            return target["ids_sha256"] if x[0] is ids else x[0]
        with self.assertRaisesRegex(ValueError, "Wrong request-zero"):
            solo.install_addresses(torch, op, digest, target, SimpleNamespace(read_bytes=lambda: raw[::-1]))
        self.assertEqual(launch, [])
        with self.assertRaisesRegex(ValueError, "mapped support"):
            solo.install_addresses(torch, op, digest, dict(target, maps_sha256={}), path)
        self.assertEqual(launch, ["copy", "map"])
        launch.clear()
        solo.install_addresses(torch, op, digest, target, path)
        self.assertEqual(launch, ["copy", "map", "attention"])
        self.assertEqual(local["ids_sha256"], "generated")
        self.assertEqual(op.record["ids_sha256"], target["ids_sha256"])
        self.assertEqual(op.record["inputs_sha256"], "local")
        self.assertEqual(op.record["results_sha256"], "new")
        self.assertNotIn("validation", op.record)

    def test_profile_boundary(self):
        log = []
        runtime = SimpleNamespace(cudaProfilerStart=lambda: log.append("start"),
                                  cudaProfilerStop=lambda: log.append("stop"))
        cuda = SimpleNamespace(cudart=lambda: runtime, synchronize=lambda: log.append("sync"))
        graph = SimpleNamespace(replay=lambda: log.append("replay"))
        def build(torch, stages, marked, timing):
            self.assertEqual(stages, ["map", "attention"])
            self.assertFalse(marked or timing)
            return graph, []
        tensor = SimpleNamespace(is_floating_point=lambda: False, fill_=lambda _: log.append("poison"))
        op = SimpleNamespace(inputs=["inputs"], results=["ids", tensor, tensor],
                             record={"inputs_sha256": "inputs", "results_sha256": "ids"},
                             mapping="map", attention="attention")
        solo.profile(SimpleNamespace(cuda=cuda), op, SimpleNamespace(graph_for=build), lambda x, *_: x)
        self.assertEqual(log, ["poison"] * 2 + ["replay"] * 11 + ["sync", "start", "replay", "sync", "stop"])
        log.clear()
        with self.assertRaisesRegex(ValueError, "Poisoned"):
            solo.profile(SimpleNamespace(cuda=cuda), op, SimpleNamespace(graph_for=build), lambda *_: "bad")
        self.assertNotIn("start", log)


if __name__ == "__main__":
    unittest.main()
