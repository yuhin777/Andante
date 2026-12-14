#!/usr/bin/env python3
"""Recheck a retained matrix using observed native scores and the CPU tile contract."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

from report import read, require

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'test/openbpu4_andante'))
import folded
import mxfp4_contract as ref


def samples(folder, names):
    hashes = {file: digest for digest, file in
              (line.split() for line in (folder/'samples.sha256').read_text().splitlines())}
    result = {}
    for name in names:
        filename = name + '.bin'
        data = gzip.decompress((folder/(filename+'.gz')).read_bytes())
        require(sha256(data).hexdigest() == hashes[filename], filename)
        result[name] = data
    return result


def verify(folder, profile, length, requests):
    a = samples(folder/'native', ['ids0', 'ids1', 'output'])
    b = samples(folder/'serial', ['ranks0', 'ranks1', 'output'])
    native, serial = a['output'], b['output']
    require(len(native) == len(serial) == 32 << 20, 'wrong DDR size')
    ranks = [iter(struct.iter_unpack('<I', b[f'ranks{i}'])) for i in range(2)]
    local = [iter(struct.iter_unpack('<i', a[f'ids{i}'])) for i in range(2)]
    tiles = folded.request(profile, length)
    h, k = ref.PROFILES[profile]
    launches, _ = read(folder/'serial.log')
    counts = Counter()
    digest = sha256()
    for request in range(requests):
        start = request << 24
        base = ref.DDR + start
        costs = [0, 0]
        for t, tile in enumerate(tiles):
            address = start + 128*t
            desc = serial[address:address+128]
            require(desc == native[address:address+128], 'descriptor mismatch')
            require(folded.validate(desc, 16, t, len(serial)) == tile, 'profile mismatch')
            expect = folded.descriptor(tile, t, base+0x1000, base+0x20000, base+0x460000,
                                       max(x.groups for x in tiles))
            require(desc == expect, 'base, extent or bound mismatch')
            scores = [struct.unpack_from(f'<{bound}f', native, start+0x260000+(2*t+r)*131072)
                      for r, bound in enumerate(tile.bounds)]
            for key in range(max(tile.bounds)):
                for values in scores:
                    if key < len(values):
                        require(next(ranks[t%2])[0] == ref.rank(values[key]), 'score mismatch')
                        counts['live_scores'] += 1
            winners, merges = folded.select(tile, scores)
            for group, row, size, final in merges:
                costs[t%2] += folded.merge_clocks(size)
                counts['final_merges' if final else 'nonfinal_merges'] += 1
            for r, row_ids in enumerate(winners):
                row = 2*t+r
                returned = list(struct.unpack_from(f'<{k}i', serial, start+0x460000+4*k*row))
                observed = [next(local[r])[0] for _ in range(k)]
                require(returned == observed == row_ids, 'ID mismatch')
                n = length - 15 + row
                visits = list(ref.visits(profile, n, returned))
                expected = {'glm': 2048+n%4, 'csa': 640, 'ernie': 2176,
                            'kimi': 2048, 'mistral': 2048}[profile]
                require(len(visits) == len(set(visits)) == expected, 'logical visit count')
                require(all(0 <= index < (n//4 if pool == 'compressed' else n)
                            for pool, index in visits), 'causal visit')
                counts['logical_visits'] += len(visits)
                counts['rows'] += 1
                digest.update(json.dumps(visits, separators=(',', ':')).encode())
        observed = [hart['merge'] for hart in launches['scan'+'AB'[request]]['hart']]
        require(observed == costs, ('merge clocks', observed, costs))
        counts['merge_core_cycles'] += sum(costs)
    require(all(next(stream, None) is None for stream in ranks+local), 'extra observation')
    return dict(profile=profile, tokens=length, heads=h, k=k,
                logical_visit_sha256=digest.hexdigest(), **counts)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    for label, n, scope, name, _, _ in json.loads((out/'cases.json').read_text()):
        result = verify(out/label, name.lower(), n, 1 if scope == 'index' else 2)
        print(json.dumps(result), flush=True)
