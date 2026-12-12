"""Recurring prepared-native to PR56 contiguous operand layout conversion."""


def conversion(torch, op):
    """Return capture-safe writes, an untimed byte oracle and payload metadata."""
    q, qs, k, ks, weights = op.inputs[:5]
    rows, heads = weights.shape
    groups = op.record["workload"] in ("glm", "csa")
    ratio = 4 if groups else 1
    count = rows // ratio
    if (rows != 1024 or heads not in (32, 64) or len(k) * ratio != op.record["context"]
            or len(k) % 16 or weights.dtype != torch.float32
            or q.shape != (rows, heads, 64) or qs.shape != (rows, heads, 4)
            or k.shape != (len(k), 64) or ks.shape != (len(k), 4)
            or any(x.dtype != torch.uint8 for x in (q, qs, k, ks))
            or any(not x.is_contiguous() or x.device != q.device for x in op.inputs[:5])):
        raise ValueError("Expected aligned, contiguous prepared MXFP4 suffix inputs")

    # Allocate just the destination span of an aligned append. A resident
    # canonical prefix would precede this span and receives no writes here.
    queries = q.new_empty((rows * heads // 16, 9, 128))
    tail = k.new_empty((count // 16, 1088))
    if q.is_cuda and (queries.data_ptr() % 128 or tail.data_ptr() % 32):
        raise ValueError("Unaligned canonical operand allocation")
    copies = (
        (queries[:, :8], q.view(-1, 8, 128)),
        (queries[:, 8, :64], qs.view(-1, 64)),
        (queries[:, 8, 64:], weights.view(torch.uint8).view(-1, 64)),
        (tail[:, :1024], k[-count:].view(-1, 1024)),
        (tail[:, 1024:], ks[-count:].view(-1, 64)),
    )

    def write():
        for dst, src in copies:
            dst.copy_(src)

    def poison():
        queries.fill_(255)
        tail.fill_(255)

    write.poison = poison

    def verify():
        # Reconstruct every block independently on the host from consecutive
        # source vectors. Include FP32 weight bits without numeric conversion.
        def raw(x):
            return x.detach().view(torch.uint8).cpu().numpy().tobytes()

        def check(output, values, scales, signed=None):
            data, exp = raw(values), raw(scales)
            w = raw(signed) if signed is not None else b""
            expected = bytearray()
            for i in range(len(data) // 1024):
                expected.extend(data[1024*i:1024*(i+1)])
                expected.extend(exp[64*i:64*(i+1)])
                expected.extend(w[64*i:64*(i+1)])
            if raw(output) != expected:
                raise ValueError("Canonical block bytes differ from the prepared operands")

        check(queries, q, qs, weights)
        check(tail, k[-count:], ks[-count:])

    total = queries.numel() + tail.numel()
    metadata = dict(scope="B1 contiguous Q and appended K only, native packed sources",
                    implementation="five preallocated byte copies", rows=rows, heads=heads,
                    query_bytes=queries.numel(), append_bytes=tail.numel(), appended_keys=count,
                    history_bytes=0, map_bytes=0, requantize=False,
                    logical_read_bytes=total, logical_write_bytes=total)
    return write, verify, metadata
