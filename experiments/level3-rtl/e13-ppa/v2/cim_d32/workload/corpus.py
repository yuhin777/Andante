"""Small host-only reconstruction of the C12 Folded operands."""
from hashlib import sha256
import gzip
import struct

PROFILES = {"csa": ("ob4-v2-c12-3333ps-ict32-1214a",6144),
            "dots3": ("ob4-v2-c12-dots3-ict32-1214a",14336)}
HALF = (0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def hashes(buf):
    return {name: h for h,name in (x.split(None,1) for x in buf.decode().splitlines())}


class Evidence:
    def __init__(self, root, name):
        path, self.keys = PROFILES[name]
        self.base = root/path
        blob = (self.base/'transfer.sha256').read_bytes()
        self.manifest = hashes(blob)
        self.used = {"transfer.sha256":digest(blob)}
        self.samples = hashes(self.read("mixed/samples.sha256"))
        self.inputs = hashes(self.read("inputs.sha256"))

    def read(self, name):
        data = (self.base/'evidence'/name).read_bytes()
        self.used[name] = digest(data)
        require(self.used[name] == self.manifest["./"+name], name)
        return data

    def raw(self, name):
        data = gzip.decompress(self.read("mixed/"+name+".gz"))
        require(digest(data)==self.samples[name], "raw "+name)
        return data


def xorshift(seed):
    while True:
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        yield seed


def csa(req, n):
    # Same independent plane generator as E12. There are no RNG calls in
    # attention_inputs on this stream between generating keys and queries.
    rng = xorshift(0x56b362ed ^ (0x97531caf * req & 0xffffffff))
    def vec(query):
        codes = (0,2,4,5,8,10,12,13)
        payload, scales = bytearray(), bytearray()
        for _ in range(4):
            scales.append(127 + (next(rng)&1))
            for _ in range(16):
                payload.append(codes[next(rng)&7] | codes[next(rng)&7]<<4)
        weight = ((next(rng)%20001)-10000)/2347 if query else 1.
        return bytes(payload+scales)+struct.pack("<f",weight)
    keys = [vec(False) for _ in range(n)]
    return [vec(True) for _ in range(256)], keys, [n-1]*3+[n]


def restore_dots(ev):
    # Replay writes only IDs and Main output. Restore both poison ranges
    # and require the original frozen input digest before observing Q or K.
    data = bytearray(ev.raw('output.bin'))
    require(len(data)==2*0x2000000, 'dots3 arena')
    for offset in (0,0x2000000):
        for base,size in ((0x160000,4*2048*4),(0x1400000,4*128*1024)):
            data[offset+base:offset+base+size] = bytes([0xa5])*size
    require(digest(data)==ev.inputs['input.bin'], 'dots3 restored input')
    return data


def dots(image,req,n):
    def vec(i,query):
        block = req*0x2000000 + (0x1000 if query else 0x10000)
        block += (1152 if query else 1088)*(i//16)
        j = block + 32*(i%16)
        s = block + 1024 + 4*(i%16)
        w = image[s+64:s+68] if query else struct.pack('<f',1.)
        return bytes(image[j:j+32]+image[j+512:j+544]+image[s:s+4]+w)
    return ([vec(i,True) for i in range(256)], [vec(i,False) for i in range(n)],
            [n-3,n-2,n-1,n])


def order(heads):
    return [(slot&1,(slot//16)*8+(slot&6)+int(not slot&8))
            for slot in range(2*heads)]


def vector(word):
    return [HALF[x] for b in word for x in (b&15,b>>4)]


def token(q,k,qs,ks,live):
    terms = [x*y if live else 0 for x,y in zip(vector(q),vector(k))]
    p0,p1 = sum(terms[:16]),sum(terms[16:])
    return (f"{q[::-1].hex()} {k[::-1].hex()} {qs:02x} {ks:02x} "
            f"{int(live)} {int(any(terms))} {p0&8191:04x} {p1&8191:04x}\n")


def traces(e12, out):
    # Sixteen actual windows of one key each across A/B, both cores and
    # both histories. Keep causal no-op slots to avoid density bias.
    with (out/'tokens.hex').open("w") as f:
        for case in PROFILES:
            ev = Evidence(e12,case)
            mask = restore_dots(ev) if case=='dots3' else None
            for req in (0,1):
                q,k,bounds = csa(req,ev.keys) if case=='csa' else dots(mask,req,ev.keys)
                for c in (0,1):
                    for key in (0,len(k)-1):
                        for row,h in order(64):
                            idx = 2*c+row
                            a,b = q[64*idx+h],k[key]
                            for s in range(4):
                                span = slice(16*s,16*s+16)
                                f.write(token(a[span],b[span],a[64+s],b[64+s],key<bounds[idx]))
        for a in range(16):
            for b in range(16):
                f.write(token(bytes([17*a])*16,bytes([17*b])*16,127,127,True))
