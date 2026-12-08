"""Read launch geometry and compiled resources without profiling or replaying a CUDA graph."""
import subprocess

from cuda.bindings import driver as cu
import torch


def call(result):
    rc, *values = result
    if rc != cu.CUresult.CUDA_SUCCESS:
        raise ValueError(f"CUDA graph inspection failed: {rc}")
    return values[0] if len(values)==1 else values


def launches(case, *, full=False):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        if full:
            case.full()
        else:
            case.prepare()
    handle = cu.CUgraph(graph.raw_cuda_graph())
    _, count = call(cu.cuGraphGetNodes(handle))
    nodes, n = call(cu.cuGraphGetNodes(handle, count))
    if n != count:
        raise ValueError("unstable graph node count")
    # The fixture has one non-branching capture stream. Reject a fork.
    following = {}
    for node in nodes:
        prior, _, length = call(cu.cuGraphNodeGetDependencies(node, count))
        parent = int(prior[0]) if length else None
        if length > 1 or parent in following:
            raise ValueError("expected a single dependency chain")
        following[parent] = node
    records, cursor = [], None
    while following:
        node = following.pop(cursor)
        cursor = int(node)
        kind = call(cu.cuGraphNodeGetType(node))
        if kind == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET:
            a = call(cu.cuGraphMemsetNodeGetParams(node))
            if a.value != 0:
                raise ValueError("unsupported nonzero graph fill")
            records.append(dict(kernel="memset", size=a.width*a.height*a.elementSize))
            continue
        if kind != cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            raise ValueError(f"unmodeled CUDA graph operation {kind}")
        a = call(cu.cuGraphKernelNodeGetParams(node))
        symbol = call(cu.cuFuncGetName(a.func)).decode()
        name = subprocess.check_output(["c++filt", symbol], text=True).strip()
        short = name.replace("(anonymous namespace)::", "").split("(")[0].split("<")[0].split()[-1].split("::")[-1]

        def attr(key):
            return call(cu.cuFuncGetAttribute(getattr(cu.CUfunction_attribute,
                                                      "CU_FUNC_ATTRIBUTE_"+key), a.func))
        records.append(dict(kernel=short, symbol=name,
                            gx=a.gridDimX, gy=a.gridDimY, gz=a.gridDimZ,
                            threads=a.blockDimX*a.blockDimY*a.blockDimZ,
                            regs=attr("NUM_REGS"), smem=attr("SHARED_SIZE_BYTES")+a.sharedMemBytes,
                            local=attr("LOCAL_SIZE_BYTES")))
    return records
