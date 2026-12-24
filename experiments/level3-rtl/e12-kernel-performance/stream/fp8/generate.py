"""Specialize the fixed E12 launch shell, arithmetic macros and ordered index oracle."""
import math
import os
from pathlib import Path
import struct
import sys

here = Path(__file__).resolve().parent
ob4 = here.parents[4] / "openbpu4"


def edit(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected a unique source fragment {old!r}")
    return source.replace(old, new)


def program(out):
    shell = (ob4 / "kernels/dots3/main.S").read_text()
    shell = edit(shell, "    lane a2\n    slli t0, s11, SCORE_LOG2", """
#if GLM
    srli a1, a1, 2
#endif
    lane a2
#if CSA_SMEM_SCORES
    li a0, (0x08000000 + LOCAL_SCORE_OFFSET)
#else
    slli t0, s11, SCORE_LOG2""")
    shell = edit(shell, "    add a0, a0, t0\n.endm", "    add a0, a0, t0\n#endif\n.endm")
    shell = edit(shell, "li t2, 128", "li t2, (INDEX_TOPK/16)")
    shell = edit(shell, "SUFFIX_ROWS*128 << 16) | (64 << 6",
                 "SUFFIX_ROWS*INDEX_TOPK/16 << 16) | (INDEX_TOPK/32 << 6")
    shell = edit(shell, "slli t1, s11, 13", "slli t1, s11, LIST_SHIFT")
    shell = edit(shell, "(DDR_BASE + REQUEST_BYTES)", "(ddr + REQUEST_BYTES)")
    if shell.count("(INDEX_TOPK/32)") != 2:
        raise ValueError("missing issuer tile count")
    shell = shell.replace("(INDEX_TOPK/32)", "(TILES*HEAD_BATCHES)")
    (out / "main.S").write_text(shell)
    scalar = (ob4 / "kernels/common/scalar.inc").read_text()
    macros = scalar[scalar.index(".macro init_exp"):scalar.index("csa_softmax:")]
    macros += scalar[scalar.index(".macro bf16_pair"):scalar.index("csa_output:")]
    (out / "common.inc").write_text(macros)
    attn = (ob4 / "kernels/dots3/attention.S").read_text()
    softmax = attn[attn.index("csa_softmax:"):attn.index("csa_pack:")]
    softmax = edit(softmax, "0x3d93cd3a", "SCALE_BITS").replace("li t0, 32", "li t0, 64")
    softmax = softmax.replace("1/sqrt(192)", "per-profile")
    (out / "softmax.inc").write_text(softmax)
    output = attn[attn.index("csa_output:"):attn.index("    op 1, 7, zero, zero")]
    output = edit(output, "    slli t0, s1, 17               // 128 heads of 1024 bytes",
                  "    slli t0, s1, 16\n    slli t1, gp, 13\n    add t0, t0, t1")
    (out / "output.inc").write_text(output)


def fixture(out, board=False):
    src = (ob4 / "sim/dots3/fixture.cpp").read_text()
    src = src.replace("../../kernels/dots3/", "").replace("../../test/", "test/")
    src = edit(src, '#include "prepare.h"', '''#include <random>
static void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
#include "test/kernel/reference/k32_ref.h"
#include "prep.inc"
#include "prepare.h"''')
    src = edit(src, "n = HISTORY", "n = INDEX_KEYS(HISTORY)")
    src = edit(src, "constexpr unsigned mem_bytes = requests * REQUEST_BYTES;",
               "constexpr size_t mem_bytes = size_t(requests) * REQUEST_BYTES;")
    src = src[:src.index("static_assert(rows == 4")] + src[src.index("static_assert(rows/2"):]
    src = edit(src, "GLOBAL_MAP + 4*n", "GLOBAL_MAP + 4*HISTORY")
    src = src[:src.index("static_assert(0x4800")] + src[src.index("void require"):]
    src = edit(src, "native_copies, folded_copies;", "native_copies, folded_copies, loads, scores;")
    src = edit(src, 'put("loads", {});', 'put("loads", loads);\n        put("scores", scores);')
    src = src.replace("n-rows+r+1", "INDEX_KEYS(HISTORY-rows+r+1)")
    src = src[:src.index("void addresses(")] + src[src.index("float exponential("):]
    src = src[:src.index("struct Tile {")] + '#include "reference.h"\n' + src[src.index("void selftest()"):]
    src = src[:src.index("    std::vector<float> scores(n, -4.f)")] + "    check_k32();\n" + src[src.index("    require(bits(exponential"):]
    src = edit(src, "32768 && selected.size() == 16384",
               "requests*rows*HEAD_BATCHES*lanes*512 && selected.size() == requests*rows*k")
    src = edit(src, "    for (unsigned j = 0; j < requests; ++j)", """
#if CSA_SMEM_SCORES
    if (!native)
#endif
    for (unsigned j = 0; j < requests; ++j)""")
    src = edit(src, 'trace("copies", true);', '''trace("copies", true);
#if CSA_SMEM_SCORES
        if (native) trace("scores", false);
#endif''')
    src = src.replace("dots3", "FP8-KV").replace("all K16 boundaries", "all K16 and K32 boundaries")
    if board:
        # Consume the same exact arithmetic but omit invisible per-dot streams.
        src = edit(src, "#include <random>", "#include <random>\n#include <future>\n#define FP8_BOARD 1")
        src = edit(src, "std::vector<Fragments> dots = std::vector<Fragments>(n);", "")
        src = edit(src, "out.dots[t][h] = {lo, hi};", "")
        src = src[:src.index("void index_traces(")] + src[src.index("float exponential("):]
        src = src[:src.index("void prepare(")] + '#include "board.h"\n' + src[src.index("} // namespace\n\nint main"):]
        src = src[:src.index("        else if (argc == 5")] + (
            '        else throw std::invalid_argument("board fixture selftest | prepare INPUT");\n'
            + src[src.index("    } catch (const std::exception"):])
    (out / "fixture.cpp").write_text(src)
    prep = (ob4 / "sim/dots3/prepare.h").read_text()
    prep = prep[prep.index("namespace prep {"):prep.index("constexpr unsigned q_offset")]
    prep = edit(prep, "hidden = 5120, rank = 1024, nope = 128, rope = 64",
                """hidden = GLM ? 4096 : MISTRAL ? 6144 : 7168, rank = 1536,
                   nope = GLM ? 256 : MISTRAL ? 64 : 128, rope = 64""")
    prep = edit(prep, "    rotate(x, position);", "    if (!GLM) rotate(x, position);")
    (out / "prep.inc").write_text(prep + "} // namespace prep\n")


def extended_layout(profile, length, requests):
    """Return one independent arena with four power-of-two score rows."""
    # Keep existing input, program and oracle digests for replayed shapes.
    if length <= {"glm": 163840, "mistral": 40960, "axk2": 32768}[profile]:
        return {}
    groups = length // 4 if profile == "glm" else length
    shift = (4 * groups - 1).bit_length()
    scores = 0x10000 + groups * 68
    ids = scores + (4 << shift)
    token_map = ids + 0x10000
    kv = token_map + 4 * length
    end = kv + length * (528 if profile == "glm" else 656)
    mib = 1 << 20
    arena = ((end + mib - 1) // mib + 1) * mib
    if requests * arena > 1 << 32:
        raise ValueError("independent request images exceed the DDR aperture")
    return dict(FP8_EXTENDED_LAYOUT=1, SCORES=hex(scores), SCORE_LOG2=shift,
                INDEX_IDS=hex(ids), GLOBAL_MAP=hex(token_map), GLOBAL_KV=hex(kv),
                REQUEST_BYTES=hex(arena), QUERY=hex(arena - mib), OUTPUT=hex(arena - mib // 2))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    profile = sys.argv[2]
    length, requests, active = map(int, sys.argv[3:])
    if profile not in ("glm", "mistral", "axk2"):
        raise ValueError("unknown FP8 profile")
    if not (1 <= requests <= 26 and 8 <= active <= 64 and active % 8 == 0):
        raise ValueError("need 1..26 requests and 1..8 M8 batches")
    limit = 1048576
    if not (2304 <= length <= limit and length % 256 == 0):
        raise ValueError(f"need 2304..{limit} tokens, multiple of 256")
    scaled = 1 / math.sqrt(dict(glm=256, mistral=128, axk2=192)[profile])
    scale = struct.unpack("<I", struct.pack("<f", scaled))[0]
    values = dict(HISTORY=length, REQUEST_COUNT=requests, HEAD_BATCHES=active // 8,
                  INDEX_HEADS=64 if profile == "axk2" else 32, SCALE_BITS=hex(scale),
                  GLM=int(profile == "glm"), MISTRAL=int(profile == "mistral"))
    values.update(extended_layout(profile, length, requests))
    if length > 131072 or "FP8_EXTENDED_LAYOUT" in values:
        # Keep the combined C++ aperture unsigned for products above 2 GiB.
        values["REQUEST_COUNT"] = f"{requests}u"
    defs = "".join(f"#define {k} {v}\n" for k, v in values.items())
    (out / "layout.h").write_text("#pragma once\n" + defs + (here / "layout.h").read_text())
    program(out)
    board = os.environ.get("OB4_BOARD", "0")
    if board not in ("0", "1"):
        raise ValueError("OB4_BOARD must be 0 or 1")
    fixture(out, board == "1")
