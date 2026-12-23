"""Pass the per-warp request base in a7 without changing the scoring loops."""
from pathlib import Path
import re
import sys


def relocate(text):
    if re.search(r'\ba7\b', text):
        raise ValueError('Native producer now uses the request base register')
    text = text.replace('.equ ddr, (DDR_BASE + REQUEST*REQUEST_BYTES)\n', '')
    for reg, offset in (('s2', 'INDEX_K + 1024'), ('t1', 'INDEX_Q'), ('t1', 'INDEX_K')):
        old = f'li {reg}, (ddr + {offset})'
        if text.count(old) != 1:
            raise ValueError(f'Unexpected Native address {old}')
        text = text.replace(old, f'li {reg}, ({offset})\n    add {reg}, {reg}, a7')
    if re.search(r'\bddr\b|\bREQUEST\b', text):
        raise ValueError('Unconverted constant request address')
    return text


if __name__ == '__main__':
    source, dest = map(Path, sys.argv[1:])
    dest.write_text(relocate(source.read_text()))
