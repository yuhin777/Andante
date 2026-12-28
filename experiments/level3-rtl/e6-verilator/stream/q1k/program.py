"""Rebase shared Main arrays while retaining a tile-local query, ID list and result."""

import re
import runpy
import subprocess
import sys
from pathlib import Path

from source import OB4, STREAM, edit

layout, out = map(Path, sys.argv[1:])
k = OB4 / 'kernels'
stream = STREAM
defs = dict(re.findall(r'^#define\s+(\w+)\s+(\S+)', layout.read_text(), re.MULTILINE))


def absolute(src, reg, field):
    return edit(
        src, f'    li {reg}, {field}\n    add {reg}, {reg}, s0', f'    li {reg}, (DDR_BASE + {field})'
    )


join = (stream / 'one/join.S').read_text()
join = edit(join, r'    li t0, (DDR_BASE + (\j)*REQUEST_BYTES + 512)', '    addi t0, s0, 512')
(out / 'join.S').write_text(join)
scalar = (k / 'common/scalar.inc').read_text()
if defs['Q1K_CSA'] == '1':
    body = (k / 'csa/attention.S').read_text()
    body = edit(body, '#include "../common/scalar.inc"', '#include "scalar.inc"')
    (out / 'scalar.inc').write_text(absolute(scalar, 't0', 'SINK'))
    body = edit(
        body,
        r"""    li t0, \offset
    add t0, s0, t0""",
        r"""    .if \slot == 4
    li t0, \offset
    add t0, s0, t0
    .else
    li t0, (DDR_BASE + \offset)
    .endif""",
    )
    body = edit(body, '    li a4, 8', '    li a4, LOCAL_PAGES')
    for field in ('LOCAL', 'GLOBAL'):
        body = edit(body, f'li s6, {field}_MAP', f'li s6, (DDR_BASE + {field}_MAP)')
        body = edit(body, f'li s8, {field}_KV', f'li s8, (DDR_BASE + {field}_KV)', 2)
    body = edit(body, '    add s6, s6, s0\n', '')
    body = edit(body, '    add s8, s8, s0\n', '', 2)
    causal = 'a0'
elif defs['Q1K_FP8'] == '1':
    runpy.run_path(str(stream / 'fp8/generate.py'))['program'](out)
    # The E8 generator also emits a static boot shell, superseded by boot.S.
    (out / 'main.S').unlink()
    body = (stream / 'fp8/attention.S').read_text()
    body = absolute(body, 's5', 'GLOBAL_MAP')
    body = absolute(body, 's6', 'GLOBAL_KV')
    causal = 's4'
elif defs['Q1K_TOKEN'] == '1':
    source = out / 'attention.S'
    source.write_text((k / 'dots3/attention.S').read_text())
    changes = (stream / 'token/stream.patch').read_text()
    changes = changes[changes.index('--- a/attention.S') : changes.index('--- a/prepare.h')]
    subprocess.run(['patch', '-F', '0', '-p1'], input=changes, text=True, cwd=out, check=True)
    macros = ''.join(re.findall(r'^\.macro .*?^\.endm\n', scalar, re.MULTILINE | re.DOTALL))
    (out / 'common.inc').write_text(macros)
    body = source.read_text()
    body = absolute(body, 't0', 'GLOBAL_KV')
    body = absolute(body, 's5', 'GLOBAL_MAP')
    body = absolute(body, 't0', 'SINK')
    causal = 's4'
else:
    raise ValueError('Unknown family')
body = edit(
    body,
    f'    li {causal}, (HISTORY-SUFFIX_ROWS+1)',
    f"""    li {causal}, (HISTORY-Q_ROWS+1-(DDR_BASE >> 19))
    srli t0, s0, 19
    add {causal}, {causal}, t0""",
)
(out / 'attention.S').write_text(body)
