"""Replay final online softmax state, then check SMEM samples for one schedule.

The two FP32 words per head are RTL observations. The natural-log LSE is
calculated offline from those words, without changing the measured kernel.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
OB4 = HERE.parents[4] / 'openbpu4'
CSV = 'request,row,head,peak_bits,denominator_bits'
FAMILIES = dict(fp8={'glm', 'axk2', 'mistral'}, token={'dots3', 'kimi', 'ernie'})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def preserve(path, data):
    if path.exists():
        require(path.read_bytes() == data, f'Conflicting evidence at {path}')
    else:
        with path.open('xb') as f:
            f.write(data)


def receipt(path, data):
    preserve(path, (json.dumps(data, sort_keys=True, indent=2)+'\n').encode())


def shape(case):
    family, model, history, batch, heads = (case/'shape').read_text().split()
    require(model in FAMILIES[family], 'Expected a token or FP8 case')
    return dict(family=family, model=model, history=int(history), batch=int(batch), heads=int(heads))


# Append a reader to the original generated fixture. The small replay uses
# the exact prepared bytes and ordered oracle winners without regenerating
# the random input, rerunning the Indexer or saving the internal dot traces.
REPLAY = r'''
void replay(const fs::path& root) {
    static_assert(lanes == 8 && rows == 4);
    require(std::fegetround() == FE_TONEAREST, "unexpected rounding mode");
    const auto selected = read(root/"expected/ids.bin");
    require(selected.size() == size_t(requests)*rows*k*4, "wrong ID oracle size");
    const auto result = root/"expected/attention.bin";
    require(fs::file_size(root/"input.bin") == mem_bytes && fs::file_size(result) == mem_bytes,
            "wrong prepared or expected image size");
    std::ifstream source(root/"input.bin",std::ios::binary), outputs(result,std::ios::binary);
    Bytes mem(REQUEST_BYTES), expected(rows*ROW_STRIDE);
    Core core;
    Reference ref;
    Row row;
    row.ids.resize(k);
    std::cout << "request,row,head,peak_bits,denominator_bits\n";
    for (unsigned j=0; j<requests; ++j) {
        require(bool(source.read(reinterpret_cast<char*>(mem.data()),mem.size())), "short input");
        ref.request = j;
        for (unsigned r=0; r<rows; ++r) {
            std::memcpy(row.ids.data(),selected.data()+(j*rows+r)*k*4,k*4);
            for (unsigned i=0; i<k; ++i)
                require(row.ids[i] < INDEX_KEYS(HISTORY-rows+r+1) && (!i || row.ids[i-1] < row.ids[i]),
                        "invalid ordered IDs");
#ifdef QUERY_WIDTH
            ref.attention<false>(core,mem.data(),row,r);
#else
            for (unsigned b=0; b<HEAD_BATCHES; ++b)
                ref.attention(core,mem.data(),row,r,b);
#endif
        }
        outputs.seekg(size_t(j)*REQUEST_BYTES+OUTPUT);
        require(bool(outputs.read(reinterpret_cast<char*>(expected.data()),expected.size())),
                "short BF16 reference");
        require(!std::memcmp(expected.data(),mem.data()+OUTPUT,expected.size()),
                "replayed BF16 output or inactive head differs from original");
    }
    require(!ref.misses && ref.elements == requests*rows*HEAD_BATCHES*lanes*512,
            "incomplete CPU replay or dense FP32 tolerance failure");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) return 2;
        replay(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


def instrument(inputs, cfg):
    fp8 = cfg['family'] == 'fp8'
    src = inputs if fp8 else inputs/'src'
    cpp = src/'fixture.cpp'
    text = cpp.read_text()
    require(text.count('void selftest()') == 1, 'Review fixture boundary')
    text = text.split('void selftest()')[0]
    flags = [f'-I{inputs}', f'-I{src}']
    files = [cpp, inputs/'layout.h']
    if fp8:
        header = HERE.parent/'fp8/reference.h'
        require(text.count('#include "reference.h"') == 1, 'Review FP8 fixture')
        text = text.replace('#include "reference.h"', header.read_text().removeprefix('#pragma once'))
        # This host consumes selected IDs directly. Avoid an unused n x H64 dot buffer.
        text = text.replace('std::vector<Fragments> dots = std::vector<Fragments>(n);',
                            'std::vector<Fragments> dots;')
        flags += [f'-I{header.parent}', f'-I{OB4}']
        files += [header]
    else:
        flags += [f'-I{OB4}/sim/dots3', '-DOB4_BOARD=1']
    # Probe the same values used by the output division. Keep the original
    # online maximum, FP32 reduction tree, alpha update and ERNIE sink intact.
    probe = r'const float inv = 1\.f\s*/\s*std::max\(denom\[h\],\s*1\.f\);'
    require(text.count('struct Reference {') == 1 and len(re.findall(probe, text)) == 1,
            'Review normalizer probe')
    text = text.replace('struct Reference {', 'struct Reference {\n    unsigned request = 0;')
    head = 'b' if fp8 else 'batch'
    capture = f"""std::cout << request << ',' << r << ',' << ({head}*lanes+h) << ','
                          << bits(peak[h]) << ',' << bits(denom[h]) << '\\n';
            """
    text = re.sub(probe, lambda m: capture+m[0], text)
    guard = f"""
static_assert(HISTORY == {cfg['history']} && REQUEST_COUNT == {cfg['batch']} &&
              HEAD_BATCHES*8 == {cfg['heads']});
"""
    if fp8:
        guard += f"static_assert(GLM == {int(cfg['model']=='glm')} && MISTRAL == {int(cfg['model']=='mistral')});\n"
    else:
        guard += f"static_assert(WINDOW == {128 if cfg['model']=='ernie' else 0});\n"
    return text + guard + REPLAY, flags, files


def export(case, cfg):
    inputs, ev = case/'input', case/'evidence'
    ev.mkdir(exist_ok=True)
    text, flags, files = instrument(inputs, cfg)
    reference = ev/'normalizer.csv'
    with tempfile.TemporaryDirectory() as tmp:
        source, exe = Path(tmp)/'export.cpp', Path(tmp)/'oracle'
        source.write_text(text)
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O3', '-ffp-contract=off',
                        '-pthread', *flags, source, '-o', exe], check=True)
        data = subprocess.check_output([exe, inputs])
    require(data.startswith((CSV+'\n').encode()) and
            len(data.splitlines()) == 1+4*cfg['batch']*cfg['heads'], 'Incomplete normalizer export')
    files += [inputs/'input.bin', inputs/'expected/attention.bin', inputs/'expected/ids.bin']
    hashes = {str(p.relative_to(inputs) if inputs in p.parents else p.relative_to(HERE.parent)):
              sha(p) for p in files}
    manifest = case/'input.sha256'
    if manifest.exists():
        frozen = {name: digest for digest, name in (r.split() for r in manifest.read_text().splitlines())}
        for key in ('input.bin', 'layout.h'):
            require(hashes[key] == frozen[key], f'Changed {key}')
    preserve(reference, data)
    receipt(ev/'normalizer.json', dict(shape=cfg, files=hashes, reference_sha256=sha(reference),
                                      source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                      sink=cfg['model']=='ernie', bf16_rows_verified=4*cfg['batch']))
    print(f"PASS CPU {cfg['model']} {len(data.splitlines())-1} normalizers and all BF16 rows")


def samples(path, mode, cfg):
    image = 'one_'+mode
    states = [{}, {}]
    marks = [[], []]
    joins, totals = [], []
    with path.open() as log:
        for line in log:
            if line.startswith('NORM '):
                c, tick, *bits = map(int, line.split()[1:])
                require(c in (0, 1) and tick not in states[c] and len(bits) == 16 and
                        all(0 <= w < (1 << 32) for w in bits), f'Malformed sample {line}')
                states[c][tick] = bits
            elif line.startswith('PC '):
                _, label, hart, tick, symbol, *tail = line.split()
                if symbol in ('csa_attention', 'csa_output', 'csa_row_done'):
                    require(label == image and hart in ('0', '1') and tail[-2] == '0',
                            f'Unexpected PC marker {line}')
                    marks[int(hart)].append((int(tick), symbol))
            elif line.startswith('JOIN '):
                joins.append(line.split()[1])
            elif line.startswith('TOTAL '):
                totals.append(line.split()[1])
    require(joins == [image] and totals == [mode], 'Wrong or incomplete launch')
    observed = {}
    groups = cfg['heads']//8
    sequence = ['csa_attention'] + ['csa_output']*groups + ['csa_row_done']
    for c in range(2):
        require([s for _, s in marks[c]] == sequence*(2*cfg['batch']) and
                all(a[0] < b[0] for a, b in zip(marks[c], marks[c][1:])),
                f'Invalid row boundaries on hart {c}')
        ticks = [t for t, s in marks[c] if s == 'csa_output']
        require(ticks == list(states[c]), f'Samples do not match output PCs on hart {c}')
        for i, tick in enumerate(ticks):
            req, local = divmod(i//groups, 2)
            row = c+2*local if mode == 'native' else 2*c+local
            data = states[c][tick]
            for h in range(8):
                observed[req, row, 8*(i%groups)+h] = (c, tick, data[h], data[8+h])
    return observed


def fp32(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def verify(case, mode, cfg):
    ev = case/'evidence'
    source = ev/'normalizer.csv'
    meta = json.loads((ev/'normalizer.json').read_text())
    require(meta['shape'] == cfg and meta['reference_sha256'] == sha(source),
            'Different CPU oracle or shape')
    oracle = {}
    with source.open() as stream:
        rows = csv.reader(stream)
        require(next(rows) == CSV.split(','), 'Wrong CPU columns')
        for row in rows:
            j, r, h, p, d = map(int, row)
            require((j, r, h) not in oracle, 'Duplicate CPU normalizer')
            oracle[j, r, h] = (p, d)
    path = ev/f'{mode}.log'
    observed = samples(path, mode, cfg)
    require(observed.keys() == oracle.keys() and len(oracle) == 4*cfg['batch']*cfg['heads'],
            'Incomplete normalizer coverage')
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(CSV.split(',')+['hart', 'tick', 'peak', 'denominator', 'derived_lse_ln'])
    for key in sorted(oracle):
        c, tick, p, d = observed[key]
        for field, actual, expected in zip(('peak', 'denominator'), (p, d), oracle[key]):
            require(actual == expected,
                    f'{mode} (request,row,head)={key} {field} RTL={actual:#010x} CPU={expected:#010x}')
        peak, denom = fp32(p), fp32(d)
        require(math.isfinite(peak) and math.isfinite(denom) and denom > 0,
                f'Invalid softmax state at {key}')
        writer.writerow([*key, p, d, c, tick, peak, denom, peak+math.log(denom)])
    dest = ev/f'{mode}.lse.csv'
    preserve(dest, out.getvalue().encode())
    receipt(ev/f'{mode}.norm.json', dict(shape=cfg, mode=mode, heads_checked=len(oracle),
            fp32_words_checked=2*len(oracle), bit_mismatches=0, log_sha256=sha(path),
            source_sha256=sha(source), rows_sha256=sha(dest), sink=meta['sink'],
            sampling='Warp 0 at csa_output issue, final FP32 state in SMEM',
            derived_lse_ln='Offline binary64 peak + ln(denominator) from the matched FP32 pair'))
    print(f"PASS {mode} {len(oracle)} heads, {2*len(oracle)} exact FP32 words, offline LSE in {dest}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('mode', choices=('native', 'serial', 'mixed', 'export'))
    args = parser.parse_args()
    case = args.case.resolve()
    if args.mode == 'export':
        export(case, shape(case))
    else:
        verify(case, args.mode, shape(case))
