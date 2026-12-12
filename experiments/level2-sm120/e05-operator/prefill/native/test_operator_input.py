"""Offline boundary tests and an optional GPU replay of the staged operator."""

import argparse
import json
from pathlib import Path
import sys
import unittest

from operator_input import make_request


class TestInputs(unittest.TestCase):
    def test_invalid_input(self):
        for args in [("other", 131072, 713), ("glm", 1024, 713),
                     ("csa", 131072, -1), ("ernie", 262144, True)]:
            with self.assertRaises(ValueError):
                make_request(None, *args)


def smoke(output, lengths, workloads):
    sys.path.insert(0, str(Path(__file__).resolve().with_name("package4")))
    import capture
    import torch
    from batch import digest
    from reference import metadata

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5080"
    output.mkdir(parents=True, exist_ok=True)
    device, sources = metadata(), capture.sources()
    for length in lengths:
        for name in workloads:
            seed = 713 if name == "csa" else 20261210
            records = []
            for i in range(2):
                print("Validating", name, length, i, flush=True)
                req = make_request(torch, name, length, seed + i * 97)
                record = req.record
                if i:
                    assert records[0]["weights_sha256"] == record["weights_sha256"]
                    assert records[0]["inputs_sha256"] != record["inputs_sha256"]
                    assert records[0]["ids_sha256"] != record["ids_sha256"]
                graph, _ = capture.graph_for(
                    torch, [req.prepare, req.index, req.mapping, req.attention], False, False)
                req.poison()
                assert digest(*req.inputs) != record["inputs_sha256"]
                graph.replay()
                torch.cuda.synchronize()
                assert digest(*req.inputs) == record["inputs_sha256"]
                assert digest(*req.results) == record["results_sha256"]
                records.append(record)
                del graph, req
            with (output / f"{length}-{name}.json").open("x") as f:
                json.dump(dict(device=device, sources=sources, records=records, graph_replay=True),
                          f, indent=2, allow_nan=False)
            print("Passed", name, length, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu-output", type=Path)
    cli.add_argument("--context", type=int, nargs="+", default=[131072])
    cli.add_argument("--workload", nargs="+", default=["csa", "glm", "ernie", "kimi", "mistral"])
    args = cli.parse_args()
    if args.gpu_output:
        smoke(args.gpu_output, args.context, args.workload)
    else:
        unittest.main(argv=[sys.argv[0]])
