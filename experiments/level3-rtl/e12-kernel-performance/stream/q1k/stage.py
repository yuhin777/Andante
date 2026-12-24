"""Stage a standalone Linux CPU fixture generator from an OB4 checkout."""

import argparse
import shutil
from pathlib import Path

from layout import PROFILES, layout
from source import HERE, OB4, edit, section

SIM = OB4 / 'sim'
REF = OB4 / 'test/kernel/reference'


def csa():
    src = (SIM / 'fixture.cpp').read_text()
    cons = (REF / 'consumer_ref.h').read_text()
    pre = """#include "common.h"
#include "attention_ref.h"
#define SINK_ONLY 0
#define TIES 0
namespace {
using namespace csa_attn::detail;
using Vector=std::array<int8_t,128>;
using Ids=q1k::Winners;
constexpr unsigned rows=Q_ROWS,heads=INDEX_HEADS,max_keys=INDEX_KEYS(HISTORY);
static_assert(LOCAL_BYTES+LOCAL_KV<=GLOBAL_KV && LOCAL_PAGES>=18);
inline void check(bool x,const char* msg){if(!x) q1k::require(false,msg);}
#include "k32_ref.h"
"""
    prep = section(src, 'struct Rng {', 'void descriptors(') + section(
        src, 'unsigned query_offset(', 'using Dot ='
    )
    prep = edit(prep, 'return QUERY + ROW_STRIDE*row', 'return q1k::pos(row,QUERY,ROW_STRIDE)')
    prep = edit(prep, 'local ? 8u : GLOBAL_PAGES', 'local ? LOCAL_PAGES : GLOBAL_PAGES')
    prep = edit(prep, '(5*p + 3 + req)&7', '(5*p + 3 + req)&(LOCAL_PAGES-1)')
    body = section(cons, 'constexpr float log2e', '// Count reads')
    body += section(cons, 'void check_batch(', '        if (SINK_ONLY)')
    body += section(
        cons,
        '        for (unsigned d = 0; d < 512; ++d) {\n            const auto value',
        '            double sum = 0, mag = 0;',
    )
    body += '        }\n    }\n}\n'
    body = edit(body, 'unsigned req, unsigned batch,', 'unsigned batch,')
    body = edit(body, ', std::vector<Tile>& tiles', '')
    body = body.replace(
        section(body, '    const unsigned b = batch % 2;', '    for (unsigned h = 0; h < 8;'), ''
    )
    body = body.replace(
        section(body, '                double dense = 0;', '            }\n            const float alpha'),
        '',
    )
    body = (
        '\n'.join(
            s
            for s in body.splitlines()
            if not any(k in s for k in ('tile.', 'auto& tile', 'double exact[', 'exact[640]'))
        )
        + '\n'
    )
    body = edit(body, 'm + LSE + r*256', 'm + q1k::pos(r,LSE,256)')
    body = edit(body, 'm + OUTPUT + r*ROW_STRIDE', 'm + q1k::pos(r,OUTPUT,ROW_STRIDE)')
    return pre + prep + body + (HERE / 'cpu/csa.inc').read_text()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile', choices=PROFILES)
    p.add_argument('history', type=int)
    p.add_argument('out', type=Path)
    p.add_argument('--tiles', type=int, default=256)
    a = p.parse_args()
    head = layout(a.profile, a.history, a.tiles)
    if a.profile == 'csa':
        src = csa()
    else:
        from families import family

        src = family(a.profile)
    a.out.mkdir(parents=True)
    (a.out / 'layout.h').write_text(head)
    (a.out / 'oracle.cpp').write_text(
        src
        + """
int main(int argc,char**argv) try {
    return q1k::run(argc,argv,setup,oracle);
} catch(const std::exception& e) {
    std::cerr<<"FAIL "<<e.what()<<std::endl;
    return 1;
}
"""
    )
    if a.profile != 'csa':
        shutil.copy2(SIM.parent / 'test/folded/score/arithmetic.h', a.out)
    for name in ('common.h', 'selftest.cpp'):
        shutil.copy2(HERE / 'cpu' / name, a.out)
    for name in ('attention_ref.h', 'attention.h', 'stable_exp.h', 'k32_ref.h'):
        shutil.copy2(REF / name, a.out)


if __name__ == '__main__':
    main()
