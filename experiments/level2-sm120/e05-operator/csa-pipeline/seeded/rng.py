"""Use the archived RTX 5090 launch geometry for E1 fixture draws only."""
import ctypes as ct
from contextlib import contextmanager
from unittest.mock import patch

import torch


@contextmanager
def e1_rng(library):
    if library is None:
        yield
        return
    draw = ct.CDLL(str(library.resolve())).draw
    draw.argtypes = (ct.c_void_p, ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_void_p)
    draw.restype = ct.c_int

    def randn(*shape, dtype, device, generator):
        if device != "cuda" or dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Only E1 contiguous CUDA normal draws are supported")
        out = torch.empty(*shape, device=device, dtype=torch.float32)
        if not 0 < out.numel() < 2**30:
            raise ValueError("Unsupported E1 draw size")
        offset = generator.get_offset()
        advance = draw(out.data_ptr(), out.numel(), generator.initial_seed(), offset,
                       torch.cuda.current_stream().cuda_stream)
        if advance < 0:
            raise RuntimeError("E1 Philox kernel launch failed")
        generator.set_offset(offset + advance)
        return out.to(dtype)

    with patch.object(torch, "randn", randn):
        yield
