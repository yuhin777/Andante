"""Profile twelve fixed-role launches from the E2 stress fixture."""
import ctypes as C
import json
from pathlib import Path

import numpy as np
import torch

from measure import HERE, PTR, checked, prepare_fixture, sha, stress_reference, warm


@torch.inference_mode()
def main():
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    fixture = prepare_fixture()
    reference = stress_reference(fixture, sms)
    previous = json.loads((HERE / "results/run.json").read_text())
    hashes = {k: sha(fixture[k]) for k in ("compressed", "slots")}
    assert all(v == previous["production"]["operands"][k] for k, v in hashes.items())
    library = C.CDLL(str(HERE / "build/stress.so"))
    occupancy = C.c_int()
    checked(library.stress_configure(C.byref(occupancy)))
    assert occupancy.value == 1
    library.stress_launch.argtypes = [C.c_int] * 4 + [PTR] * 5
    records = torch.empty(sms, 3, 6, device="cuda", dtype=torch.int64)
    values = torch.empty(sms, 3, 32, device="cuda", dtype=torch.int32)

    def launch(kind, nmma, mask):
        checked(library.stress_launch(sms, kind, nmma, mask, fixture["compressed"].data_ptr(),
                                      fixture["slots"].data_ptr(), records.data_ptr(), values.data_ptr(),
                                      torch.cuda.current_stream().cuda_stream))

    launches = []
    for kind, name in enumerate(("topk", "gather")):
        for nmma in (1, 2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch(kind, nmma, 3)
            warm(graph, 4)
            for mask in (1, 2, 3):
                graph.replay()
                values.fill_(-7)
                records.zero_()
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                launch(kind, nmma, mask)
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
                data = values.cpu().numpy().view(np.uint32)
                if mask & 1:
                    np.testing.assert_array_equal(data[:, 0], reference[kind])
                if mask & 2:
                    assert (data[:, 1:nmma+1] == 16 * 4 * 4096).all()
                roles = ([0] if mask & 1 else []) + (list(range(1, nmma + 1)) if mask & 2 else [])
                trace = records.cpu().numpy()[:, roles, :]
                assert len(set(trace[:, 0, 0])) == sms and np.all(trace[:, :, 0] == trace[:, :1, 0])
                assert np.all(trace[:, :, 3].min(axis=1) > trace[:, :, 2].max(axis=1))
                launches.append(dict(id=len(launches), workload=name, mma_warps=nmma,
                                     mask=mask, verified_sms=sms))
    Path("diagnostics/launches.json").write_text(json.dumps(
        dict(operands_sha256=hashes, launches=launches), indent=2) + "\n")


if __name__ == "__main__":
    main()
