"""Check the pinned operator's CUDA launch multiset independently of elapsed time."""

from hashlib import sha256
import json

BACKENDS = {
    "csa": "FlashInfer SparseMLASm120Wrapper, DSV4 FP8, base-2 LSE",
    "glm": "native FlashInfer SparseMLASm120Wrapper, GLM53_NOPE, auto prefill kernel",
    "ernie": "E01 Triton with sink",
    "kimi": ("published SGLang sparse_mla_prefill, git 371db3c1e15260ebc39ac9b74c71bf67fc28300d, "
             "blob d6c626afe791cfb26b7307637450331d1d8b8202; base path union=0, 3 call(s) of 32 heads, "
             "SM120 tile (N,warps,stages)=(32,4,2), full-pass resource failures=[]; "
             "input and output head-layout copies included for partitioned calls"),
    "mistral": "native FlashInfer SparseMLASm120Wrapper, DSV3.2, auto prefill kernel",
}

BACKENDS["ax"] = BACKENDS["mistral"]
BACKENDS["dots_bf"] = BACKENDS["kimi"].replace("3 call(s)", "4 call(s)")
PARTITIONS = {"kimi": 3, "dots_bf": 4}

# Retain template arguments that distinguish the model family and the head count.
ATTENTION = {
    "csa": "void sparse_mla_prefill_mg_dual_kernel<(ModelType)1, (QkComputeMode)1, 64, 0, 0, 2>",
    "glm": "void sparse_mla_prefill_swapab_kernel<(ModelType)3, 64>",
    "ernie": "sparse_mla_kernel",
    "kimi": "_sparse_mla_prefill_kernel",
    "mistral": "void sparse_mla_prefill_swapab_kernel<(ModelType)0, 64>",
}
ATTENTION["ax"] = ATTENTION["mistral"]
ATTENTION["dots_bf"] = ATTENTION["kimi"]
INDEX = "flashinfer::sm120_dsa_indexer::"


def attention(model, backend, names, *, prepared=False):
    expected = BACKENDS[model]
    if prepared and model == "ernie":
        expected = "E01 Triton sparse MLA with sink"
    elif prepared and model == "mistral":
        expected += " (Mistral matched MXFP4 inputs)"
    if backend != expected:
        raise ValueError(f"Unexpected {model} attention backend")
    calls = sorted(k for k in names if "mla" in k.lower())
    symbol = ATTENTION[model]
    if len(calls) != PARTITIONS.get(model, 1) or any(
            not (k == symbol or k.startswith(symbol + "(")) for k in calls):
        raise ValueError(f"Unexpected {model} attention kernel or launch count: {calls}")
    return calls


def index(model, length, names):
    # FlashInfer 4f3c43c, _api._routes and csrc/binding.cu. Explicit causal
    # offsets enable every resident class up to the key bound. Classes 2 and
    # 3 both use two slots and therefore have identical CUDA names.
    heads = 64 if model in ("csa", "ernie", "ax", "dots_bf") else 32
    bound = length // 4 if model in ("csa", "glm") else length
    expected = [INDEX + "rows_kernel"]
    modes = [(3, 4), (3, 2)]
    if bound > 32768:
        modes.append((3, 2))
    if bound > 49152:
        # One 1024-row chunk. Its per-row reductions stay unfused on both boards.
        expected.extend((INDEX + "tau_kernel", INDEX + "finalize_kernel"))
        modes.extend((mode, 4) for mode in (0, 1, 2))
    expected.extend(f"void {INDEX}score_kernel<{heads}, ({INDEX}Mode){mode}, true, {slots}>"
                    for mode, slots in modes)
    calls = sorted(k for k in names if "sm120_dsa_indexer::" in k)
    actual = [k.split(">(", 1)[0] + ">" if ">(" in k else k.split("(", 1)[0] for k in calls]
    if actual != sorted(expected):
        raise ValueError(f"Unexpected {model} index kernels or launch counts: {actual}")
    return calls


def dispatch(record):
    info = record["dispatch"]
    if info["status"] != "recorded":
        raise ValueError("Dispatch unavailable")
    model = record["workload"]
    names = info["kernels"]
    backend = record["requests"][0]["validation"]["backend"]
    if any(r["validation"]["backend"] != backend for r in record["requests"]):
        raise ValueError("Attention backend changed across requests")
    calls = attention(model, backend, names) + index(model, record["context"], names)
    return sha256(json.dumps(calls).encode()).hexdigest()
