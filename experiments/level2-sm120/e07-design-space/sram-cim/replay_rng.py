"""Generate E5 random fixtures using the archived RTX 5090 normal-draw geometry."""

from contextlib import contextmanager
import ctypes as ct
from functools import cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch


@cache
def _kernel():
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "replay_rng.so"
        subprocess.run(["nvcc", "-std=c++17", "-O2", "-arch=sm_120", "-shared",
                        "-Xcompiler=-fPIC", Path(__file__).with_suffix(".cu"), "-o", lib],
                       check=True)
        draw = ct.CDLL(str(lib)).fixture_normal
    draw.argtypes = (ct.c_void_p, ct.c_int64, ct.c_bool, ct.c_float, ct.c_float,
                     ct.c_uint64, ct.c_uint64, ct.c_int, ct.c_int, ct.c_void_p)
    draw.restype = ct.c_int
    return draw


def _geometry(n):
    # PyTorch 2.11 DistributionTemplates.h, calc_execution_policy for float4.
    threads = 256
    blocks = min((n + threads - 1) // threads, 170 * (1536 // threads))
    increment = 4 * ((n - 1) // (4 * blocks * threads) + 1)
    return blocks, threads, increment


@contextmanager
def fixture_rng(torch):
    """Scope the CUDA draw helpers to serial E5 setup with private generators.

    No device properties change. The small sink and page-table draws have the
    same native launch geometry on both GPUs. Never use this for timing.
    """
    native_normal = torch.Tensor.normal_
    native_randn = torch.randn

    def normal_(out, mean=0., std=1., *, generator=None):
        if not out.is_cuda:
            return native_normal(out, mean, std, generator=generator)
        if (generator is None or generator.device.type != "cuda"
                or generator.device.index not in (None, out.device.index) or not out.is_contiguous()
                or out.dtype not in (torch.float32, torch.bfloat16) or std < 0
                or out.requires_grad or out.numel() * out.element_size() >= 2**31):
            raise ValueError("Expected an E5 contiguous normal draw with a private CUDA generator")
        if not out.numel():
            return out
        blocks, threads, increment = _geometry(out.numel())
        with torch.cuda.device(out.device):
            offset = generator.get_offset()
            error = _kernel()(out.data_ptr(), out.numel(), out.dtype == torch.bfloat16,
                              mean, std, generator.initial_seed(), offset, blocks, threads,
                              torch.cuda.current_stream().cuda_stream)
            if error:
                raise RuntimeError(f"CUDA fixture normal launch failed with error {error}")
            generator.set_offset(offset + increment)
        return out

    def randn(*size, generator=None, **kwargs):
        if generator is None or generator.device.type != "cuda":
            return native_randn(*size, generator=generator, **kwargs)
        return normal_(torch.empty(*size, **kwargs), generator=generator)

    with patch.object(torch, "randn", randn), patch.object(torch.Tensor, "normal_", normal_):
        yield
