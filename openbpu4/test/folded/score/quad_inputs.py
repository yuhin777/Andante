"""Restore frozen E12 operands and rank streams for the paired scorer test."""
import gzip
from hashlib import sha256
import struct

PROFILES = {
    "csa": ("ob4-v2-c12-3333ps-ict32-1214a", 6144),
    "dots3": ("ob4-v2-c12-dots3-ict32-1214a", 14336),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def hashes(buf):
    return {name: h for h, name in (line.split(None, 1) for line in buf.decode().splitlines())}


class Evidence:
    def __init__(self, root, name, proof):
        self.name = name
        path, self.keys = PROFILES[name]
        self.base = root / path
        blob = (self.base / "transfer.sha256").read_bytes()
        require(path == proof["path"], "wrong E12 run")
        require(sha256(blob).hexdigest() == proof["files"]["transfer.sha256"], "E12 manifest")
        self.manifest = hashes(blob)
        self.samples = hashes(self.read("mixed/samples.sha256"))
        self.inputs = hashes(self.read("inputs.sha256"))
        self.packed_sha256 = proof["packed_sha256"]

    def read(self, name):
        data = (self.base / "evidence" / name).read_bytes()
        require(sha256(data).hexdigest() == self.manifest["./" + name], name)
        return data

    def raw(self, name):
        data = gzip.decompress(self.read("mixed/" + name + ".gz"))
        require(sha256(data).hexdigest() == self.samples[name], "raw " + name)
        return data

    def requests(self):
        image = restore_dots(self) if self.name == "dots3" else None
        inputs = [csa(j, self.keys) if image is None else dots(image, j, self.keys)
                  for j in range(2)]
        packed = b"".join(struct.pack("<4I", *limits) + b"".join(q + k)
                          for q, k, limits in inputs)
        require(sha256(packed).hexdigest() == self.packed_sha256, "input identity")
        return inputs


def xorshift(seed):
    while True:
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        yield seed


def csa(req, n):
    # E12's independent plane generator makes no intervening RNG calls
    # on the stream used for keys and queries.
    rng = xorshift(0x56b362ed ^ (0x97531caf * req & 0xffffffff))

    def vec(query):
        codes = (0, 2, 4, 5, 8, 10, 12, 13)
        payload, scales = bytearray(), bytearray()
        for _ in range(4):
            scales.append(127 + (next(rng) & 1))
            for _ in range(16):
                payload.append(codes[next(rng) & 7] | codes[next(rng) & 7] << 4)
        weight = ((next(rng) % 20001) - 10000) / 2347 if query else 1.
        return bytes(payload + scales) + struct.pack("<f", weight)

    keys = [vec(False) for _ in range(n)]
    return [vec(True) for _ in range(256)], keys, [n-1] * 3 + [n]


def restore_dots(ev):
    # Replay writes only IDs and Main output. Restore both poison ranges
    # and require the original frozen input digest before observing Q or K.
    data = bytearray(ev.raw("output.bin"))
    require(len(data) == 2 * 0x2000000, "dots3 arena")
    for offset in (0, 0x2000000):
        for base, size in ((0x160000, 4*2048*4), (0x1400000, 4*128*1024)):
            data[offset+base:offset+base+size] = bytes([0xa5]) * size
    require(sha256(data).hexdigest() == ev.inputs["input.bin"], "dots3 restored input")
    return data


def dots(image, req, n):
    def vec(i, query):
        block = req * 0x2000000 + (0x1000 if query else 0x10000)
        block += (1152 if query else 1088) * (i // 16)
        j = block + 32 * (i % 16)
        s = block + 1024 + 4 * (i % 16)
        w = image[s+64:s+68] if query else struct.pack("<f", 1.)
        return bytes(image[j:j+32] + image[j+512:j+544] + image[s:s+4] + w)

    return ([vec(i, True) for i in range(256)], [vec(i, False) for i in range(n)],
            [n-3, n-2, n-1, n])
