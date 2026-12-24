"""Adapt the E8 FP8 and BF16 CPU fixtures for one shared causal request."""

import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

from source import HERE, OB4, STREAM, edit, section

SIM = OB4 / 'sim/dots3'


def sources(fp8):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        if fp8:
            runpy.run_path(str(STREAM / 'fp8/generate.py'))['fixture'](path, True)
            prep = (path / 'prep.inc').read_text() + (STREAM / 'fp8/prepare.h').read_text()
        else:
            for name in ('main.S', 'attention.S'):
                shutil.copyfile(OB4 / 'kernels/dots3' / name, path / name)
            for name in ('prepare.h', 'fixture.cpp'):
                shutil.copyfile(SIM / name, path / name)
            subprocess.run(
                ['patch', '-s', '-F', '0', '-p1', '-i', STREAM / 'token/stream.patch'], check=True, cwd=path
            )
            prep = (path / 'prepare.h').read_text()
        return prep, (path / 'fixture.cpp').read_text()


def preparation(src, fp8):
    src = src[src.index('namespace prep {') :].replace('#pragma once', '')
    src = edit(
        src, 'constexpr unsigned old = HISTORY - SUFFIX_ROWS;', 'constexpr unsigned old = HISTORY - Q_ROWS;'
    )
    src = edit(
        src, section(src, 'Rows project(', 'void norm('), (HERE / 'cpu/projection.inc').read_text() + '\n'
    )
    src = edit(src, section(src, 'template<class F> void for_requests(', 'void generate('), '')
    src = edit(src, 'return QUERY + r*QUERY_STRIDE', 'return q1k::pos(r,QUERY,QUERY_STRIDE)')
    src = edit(src, '    for_requests([&](unsigned j) {', '    {')
    src = edit(src, 'Random init(713 + 97*j);', 'Random init(713);')
    src = edit(src, 'for (unsigned r = 0; r < SUFFIX_ROWS; ++r)', 'for (unsigned r = 0; r < R; ++r)')
    src = edit(src, 'auto& row = inputs[SUFFIX_ROWS*j+r];', 'auto& row = inputs[r];')
    src = edit(
        src,
        section(src, '        for (unsigned tile = 0; tile < SUFFIX_ROWS/2; ++tile) {', '    });\n'),
        '',
    )
    src = edit(src, '\n    });\n', '\n    }\n')
    if fp8:
        src = edit(src, 'old + (i%SUFFIX_ROWS) + 1', 'old + i + 1')
        src = edit(
            src,
            'pack(m + INDEX_K, INDEX_KEYS(old), pooled);',
            'pack(m + INDEX_K, INDEX_KEYS(old)+j, pooled);',
        )
        src = edit(
            src,
            'const unsigned r = i%SUFFIX_ROWS, t = old+r;',
            'const unsigned r = i%SUFFIX_ROWS, t = old+i;',
        )
        src = edit(src, 'const unsigned r = i%SUFFIX_ROWS;', 'const unsigned r = i;')
    else:
        src = edit(
            src,
            'const unsigned r = i % SUFFIX_ROWS, t = old + r;',
            'const unsigned r = i % SUFFIX_ROWS, t = old + i;',
        )
        src = edit(src, 'const unsigned r = i % SUFFIX_ROWS;', 'const unsigned r = i;')
    for offset in [
        ' + REQUEST_BYTES*j',
        ' + j*REQUEST_BYTES',
        ' + (i / SUFFIX_ROWS)*REQUEST_BYTES',
        ' + (i/SUFFIX_ROWS)*REQUEST_BYTES',
    ]:
        src = src.replace('mem.data()' + offset, 'mem.data()')
    src = edit(src, 'pack(m + INDEX_Q, r*INDEX_HEADS+h', 'pack(m + q1k::tile(i) + INDEX_Q, r*INDEX_HEADS+h')
    assert 'REQUEST_BYTES' not in src
    src = '\n'.join(line for line in src.splitlines() if not line.lstrip().startswith('//')) + '\n'
    return src


def token_attention(src):
    body = section(src, '    void attention(Core& core,', '            if (OB4_BOARD) continue;')
    body = edit(
        body,
        '    void attention(Core& core, uint8_t* m, const Row& row, unsigned r, unsigned batch) {',
        'void attention(uint8_t* m, const Row& row, unsigned r) {',
    )
    body = edit(
        body,
        '        float peak[lanes]',
        '    for (unsigned batch=0; batch<HEAD_BATCHES; ++batch) {\n        float peak[lanes]',
    )
    body += """
        }
        for(unsigned h=0;h<lanes;++h) {
"""
    body += section(
        src, '            const float inv = 1.f / std::max(denom[h]', '                const auto diff = '
    )
    body += """
                require(std::isfinite(expand(value)),"nonfinite attention output");
            }
        }
    }
}
"""
    body = edit(body, 'm + OUTPUT + ROW_STRIDE*r', 'm + q1k::pos(r,OUTPUT,ROW_STRIDE)')
    return '\n'.join(s for s in body.splitlines() if 'trace.' not in s and 'Tile trace;' not in s) + '\n'


def fp8_attention():
    src = (STREAM / 'fp8/reference.h').read_text()
    body = section(src, 'Stream support(', 'void addresses(')
    body = edit(body, 'HISTORY - SUFFIX_ROWS + 1 + r', 'HISTORY - Q_ROWS + 1 + r')
    body += section(src, 'struct Token {', 'struct Tile {')
    body += section(src, '    void attention(Core& core,', '                auto record = ')
    body = edit(
        body,
        '    void attention(Core& core, uint8_t* m, const Row& row, unsigned r) {',
        'void attention(uint8_t* m, const Row& row, unsigned r) {',
    )
    body += """
            }
            for(unsigned h=0;h<lanes;++h) {
"""
    body += section(
        src,
        '                const float inv = 1.f/std::max(denom[h]',
        '                    auto error = std::abs',
    )
    body += """
                    require(std::isfinite(expand(value)),"nonfinite attention output");
                }
            }
        }
}
"""
    body = edit(body, 'm + OUTPUT + r*ROW_STRIDE', 'm + q1k::pos(r,OUTPUT,ROW_STRIDE)')
    body = edit(body, 'float scale[4]{}, dense[QUERY_WIDTH]{};', 'float scale[4]{};')
    return (
        '\n'.join(s for s in body.splitlines() if not any(v in s for v in ('tr.', 'Tile tr;', 'v.dense[')))
        + '\n'
    )


def family(profile):
    fp8 = profile in ('glm', 'mistral', 'axk2')
    prep, src = sources(fp8)
    code = """#include "common.h"
#include "attention_ref.h"
#include "arithmetic.h"
#if Q1K_FP8
static void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
#include "k32_ref.h"
#endif
"""
    code += preparation(prep, fp8)
    code += """
namespace {
using csa_attn::detail::load;
using csa_attn::detail::store;
using csa_attn::detail::dot16;
using csa_attn::detail::bf16;
using csa_attn::detail::expand;
using Stream=std::vector<uint32_t>;
constexpr unsigned lanes=8,k=INDEX_TOPK,n=INDEX_KEYS(HISTORY),rows=Q_ROWS,heads=INDEX_HEADS;
static_assert(INDEX_K+HISTORY*68<=LOCAL_MAP && GLOBAL_MAP+HISTORY*4<=SINK);
static_assert(SINK+MAIN_HEADS*4<=GLOBAL_KV && MAIN_HEADS==8*HEAD_BATCHES);
struct Row { Stream ids; };
void require(bool ok,const char* why) {
    if(!ok) throw std::runtime_error(why);
}
"""
    code += section(src, 'Vector unpack(', 'uint32_t rank_code(')
    end = '#include "reference.h"' if fp8 else 'struct Tile {'
    code += section(src, 'float exponential(', end)
    code += fp8_attention() if fp8 else token_attention(src)
    return code + (HERE / 'cpu/mxfp4.inc').read_text()
