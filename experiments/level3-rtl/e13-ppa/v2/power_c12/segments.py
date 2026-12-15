"""Check fresh bounded pre-edge captures against a frozen aggregate. Never subdivide counts."""
import argparse
import csv
from pathlib import Path

from activity import Window, require, saif, sha, stitch
from bind import PERIOD, SLOT, RAW, certificates, helpers, histories, read, save, taps
from eligibility import source_pins


def emit(folder, manifest, widths, expected, output):
    """Bounded TSVs are new experimental inputs. Their time ordering needs replay provenance."""
    with (folder/'pins.tsv').open() as f:
        layout = {r['pin']:(r['source'], bool(int(r['inverted']))) for r in csv.DictReader(f,delimiter='\t')}
    records = read(manifest)
    require(len(records) >= 2 and not output.exists(), 'Fresh bounded traces required')
    parts = []
    for rec in records:
        path = manifest.parent/rec['file']
        w = Window(rec['ticks'],rec['core_ps'],rec['slot_ps'],rec['start'])
        require(w.core_ps == PERIOD and w.slot_ps == SLOT, 'Service drift')
        held = histories(path,w,widths,rec['sha256'])
        bits = {pin:(held[name].invert(w.ticks) if inv else held[name])
                for pin,(name,inv) in layout.items()}
        parts.append((w,bits))
    require(stitch(parts) == expected, 'Segment totals disagree with full trace')
    output.mkdir()
    prev = None
    for i, ((w,bits),rec) in enumerate(zip(parts,records)):
        path = output/f'{i}.saif'
        path.write_text(saif(w,bits,prev))
        rec['saif_sha256'] = sha(path)
        rec['incoming_tc'] = sum(prev[k] != b.first for k,b in bits.items()) if prev else 0
        prev = {k:b.last for k,b in bits.items()}
    save(output/'joins.json',dict(qualified_for_power=False,segments=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('results','bindings','manifest','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('arm',choices=RAW)
    args = parser.parse_args()
    helpers(args.results.resolve())
    folder = args.bindings/args.arm
    _,w,bits = source_pins(args.results.resolve(),folder,args.arm)
    replay = args.results.resolve().parents[1]/'e12-kernel-performance/results/ob4-v2-c12-3333ps-ict32-1214a'
    widths = taps(replay,certificates(args.results.resolve())[2],int(args.arm == 'andante'))
    emit(folder,args.manifest,widths,(w,bits),args.output)
