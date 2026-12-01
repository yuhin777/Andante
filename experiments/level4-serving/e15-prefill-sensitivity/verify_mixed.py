"""Check P and D against complete upstream traces built from filtered requests.

Run from the simulator checkout with one argument, an empty output directory.
The three-request replay exercises nonempty KV history and mixed iterations.
"""
from copy import copy
import os
from pathlib import Path
import sys

from mixed import component_times, record_dispatch_config
from replay import TARGET, main


def verify():
    output = Path(sys.argv[1]).resolve()
    sys.path.insert(0, os.getcwd())
    from serving import __main__ as serving
    record_dispatch_config(serving)
    generate = serving.generate_trace
    checked = 0

    def checked_trace(batch, *args, **kwargs):
        nonlocal checked
        data = generate(batch, *args, **kwargs)
        if batch.num_prefill and batch.num_decode:
            for side in ("prefill", "decode"):
                only_prefill = side == "prefill"
                rows = [(r, q, k) for r, q, k in zip(batch.requests, batch.q_list, batch.k_list)
                        if (q > 1) == only_prefill]
                view = copy(batch)
                view.requests, view.q_list, view.k_list = map(list, zip(*rows))
                view.prefill_q_list = view.q_list if only_prefill else []
                view.prefill_k_list = view.k_list if only_prefill else []
                view.decode_k_list = [] if only_prefill else view.k_list
                view.num_prefill = len(view.prefill_q_list)
                view.num_decode = len(view.decode_k_list)
                view.total_len = sum(view.q_list)
                view.kv_len = sum(view.decode_k_list)
                serving._pad_dp_round({0: (view, 0)}, {0: {"cudagraph": batch.e15_dispatch}})
                isolated = generate(view, *args, **kwargs)
                expected = component_times(batch, side)
                target = [(r[0], int(r[1])) for r in isolated.rows if r[0] in TARGET]
                if target != [(name, expected[name]) for name in TARGET] * 16:
                    raise ValueError(f"{side} projection differs from the upstream trace")
                checked += 1
        return data

    serving.generate_trace = checked_trace
    sys.argv = ["replay", "131072", "stock", str(output), "--count", "3", "--paws-arrivals"]
    main()
    if not checked:
        raise ValueError("No mixed iterations")
    print(f"Verified {checked} isolated sub-batch traces.")


if __name__ == "__main__":
    verify()
