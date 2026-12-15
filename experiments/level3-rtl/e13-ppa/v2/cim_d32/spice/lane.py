"""Generate isolated 8T read-port experiments at a common 7-wire local cut.

Q/K here are Q code and K's *decoded* two-bit significand. Sidebands are
Q[3:1]. No analog sum is used. A dual-discharge bit is a digital OR.
"""
from pathlib import Path
from cards import cards, device

NAMES = ("ll", "lh", "hl", "hh", "e0", "e1", "sg")
MODES = ("ordinary", "near", "footer", "split", "clamp", "six", "sixnear")
# First screen uses a common load. Second uses LSB-first mapped worst pin sums.
PIN_FF = (3.1726, 1.1602, 0.9566, 1.5189, 3.1581, 1.9145, 0.9720)
RAILS = ("store", "driver", "read", "logic", "key")
VDD = .7


RAW = ("frac", "e0", "e1", "sg")
RAW_FF = (1.13827, 1.07750, 2.68742, .97203)


def outputs(mode):
    return RAW if mode in ("raw", "raw6") else NAMES


def expected(q, b, mode):
    if mode in ("raw", "raw6"):
        return tuple((q >> i) & 1 if b else 0 for i in range(4))
    f, h = q & 1, int(bool(q & 6))
    side = q >> 1 if mode in ("ordinary", "six") or b else 0
    return (f & b, f & (b >> 1), h & b, h & (b >> 1),
            side & 1, (side >> 1) & 1, side >> 2)


def deck(mode, q, b, corner="TT", temp=25, rows=16, cap=.04, pin=False,
         full=False, prior=False, step=3, idle=10, length=20, solver="gear",
         midcap=.01, repeat=False, old=None):
    assert mode in MODES + ("raw", "raw6", "sense") and rows >= 2 and 0 <= q < 16 and 0 <= b < 4
    six = mode in ("six", "sixnear", "raw6")
    assert solver in ("gear", "trap")
    lines = ["E2M1 read and partial products", cards(corner),
             f".temp {temp}", f".options reltol=.001 abstol=1e-10 method={solver} itl4=60 vntol=1e-5"]
    for rail in RAILS:
        lines.append(f"V{rail} {rail} 0 {VDD}")
    lines.extend(["Vpc pc_b 0 pulse(.7 0 300p 15p 15p 800p 3333p)",
                  "Vwl sel_b 0 pulse(.7 0 450p 15p 15p 500p 3333p)"])
    n = 0

    def fet(d, g, s, rail, p=False, fins=1, sram=False):
        nonlocal n
        n += 1
        dev = device(d, g, s, rail if p else "0", p, fins, "sram" if sram else "rvt")
        lines.append(f"N{n} " + dev.replace("l=20n", f"l={length}n"))

    def inv(out, g, rail="logic", size=1):
        fet(out, g, rail, rail, True, size)
        fet(out, g, "0", rail, False, size)

    def nor(out, u, v):
        fet(out, u, "0", "logic")
        fet(out, v, "0", "logic")
        fet(out + "t", v, "logic", "logic", True, 2)
        fet(out, u, out + "t", "logic", True, 2)

    def nand(out, u, v):
        fet(out, u, "logic", "logic", True)
        fet(out, v, "logic", "logic", True)
        fet(out, u, out + "t", "logic", False, 2)
        fet(out + "t", v, "0", "logic", False, 2)

    # Drive K locally, with an optional 11 -> b transition while precharged.
    for j in range(2):
        low = not (b >> j & 1)
        pattern = "pwl(0 0 125p 0 140p .7)" if low and prior else str(.7 * low)
        lines.append(f"Vk{j} ik{j} 0 {pattern}")
        inv(f"k{j}", f"ik{j}", "key", 2)
        inv(f"kb{j}", f"k{j}", "key", 2)
    inv("pc", "pc_b", "driver", 4)
    # Ideal upstream zero suppression is granted to all optimized ports.
    inv("wl", "sel_b" if b or mode in ("ordinary", "six") else "driver", "driver", 4)
    lines.append("Cwl wl 0 0.3f")
    lines.append("Cpc pc 0 0.3f")
    for r in range(rows):
        if not (full or r == rows - 1):
            continue
        data = q if r == rows - 1 else idle ^ (15 if r % 2 else 0)
        for i in range(4):
            x = f"q{r}_{i}"
            v = .7 if (data >> i) & 1 else 0
            lines.append(f".ic v({x})={v} v({x}b)={.7-v}")
            for a, c in ((x, x + "b"), (x + "b", x)):
                fet(a, c, "store", "store", True, 1, True)
                fet(a, c, "0", "store", False, 2, True)
                if not six:
                    fet("store", "0", a, "store", False, 1, True)

    # Each RBL is a distributed ladder, with the selected cell at the far end.
    # The virtual source of each conditional port also runs along the column.
    probes = ["pc", "wl"]

    def port(name, bits, k=None):
        line = "bl" + name
        probes.append(line)
        lines.append(f".ic v({line})=.7")
        if six:
            assert len(bits) == 1 and k is None
            # BLB discharges on a stored one. Both wires are charged and
            # both access transistors see the selected WL. No ideal SA.
            i = bits[0]
            for c in ("", "b"):
                wire = line if c else line + "d"
                if not c:
                    probes.append(wire)
                    lines.append(f".ic v({wire})=.7")
                fet(wire, "pc", "read", "read", True, 2)
                for r in range(rows):
                    suffix = f"_{r}"
                    prev = f"_{r-1}" if r else ""
                    lines.append(f"R{wire}{r} {wire}{prev} {wire}{suffix} 6")
                    lines.append(f"C{wire}{r} {wire}{suffix} 0 {cap}f")
                    cell = f"q{r}_{i}{c}"
                    if r != rows - 1 and not full:
                        bit = ((idle >> i) & 1) ^ (r & 1) ^ bool(c)
                        cell = "store" if bit else "0"
                    fet(wire + suffix, "wl" if r == rows - 1 else "0", cell,
                        "store", False, 1, True)
            return line
        fet(line, "pc", "read", "read", True, 2)
        if k is not None:
            probes.append("vs" + name)
            lines.append(f".ic v(vs{name})=0")
            if mode == "clamp":
                fet(line, f"k{k}", "read", "read", True, 2)
            fet("vs" + name, f"k{k}", "0", "read", False, 3)
        for r in range(rows):
            suffix = f"_{r}"
            prev = f"_{r-1}" if r else ""
            for wire in [line] + (["vs" + name] if k is not None else []):
                lines.append(f"R{wire}{r} {wire}{prev} {wire}{suffix} 6")
                lines.append(f"C{wire}{r} {wire}{suffix} 0 {cap}f")
            for i in bits:
                x = f"q{r}_{i}"
                gate = x if full or r == rows - 1 else (
                    "store" if ((idle >> i) & 1) ^ (r & 1) else "0")
                mid = f"m{name}{suffix}_{i}"
                lines.append(f".ic v({mid})=0")
                if midcap:
                    lines.append(f"C{mid} {mid} 0 {midcap}f")
                fet(line + suffix, "wl" if r == rows - 1 else "0", mid, "read")
                fet(mid, gate, "vs" + name + suffix if k is not None else "0", "read")
        return line

    for idx, name in enumerate(NAMES[4:], start=1):
        inv(name, port(name, [idx]))
    if mode in ("footer", "clamp"):
        for j, out in enumerate(NAMES[:4]):
            inv(out, port(out, [1, 2] if j >= 2 else [0], j % 2))
    else:
        fbl = port("f", [0])
        if mode == "sense":
            # AOI21 does not require altered storage. Price it as a nearby
            # digital alternative even if placed inside the memory boundary.
            for j, out in enumerate(NAMES[:2]):
                nor(out, fbl, f"kb{j}")
            for j, out in enumerate(NAMES[2:4]):
                fet(out, f"kb{j}", "0", "logic")
                fet(out, "ble0", out + "n", "logic", False, 2)
                fet(out + "n", "ble1", "0", "logic", False, 2)
                fet(out, f"kb{j}", out + "p", "logic", True, 2)
                fet(out + "p", "ble0", "logic", "logic", True, 2)
                fet(out + "p", "ble1", "logic", "logic", True, 2)
        elif mode in ("raw", "raw6"):
            inv("frac", fbl)
        elif mode in ("ordinary", "six"):
            inv("frac", fbl)
            nor("hb", "e0", "e1")
            inv("high", "hb")
            for j, out in enumerate(NAMES[:4]):
                nand(out + "b", "high" if j >= 2 else "frac", f"k{j%2}")
                inv(out, out + "b")
        else:
            # Near logic consumes the same raw read. Split uses one dual-stack
            # RBL for the implicit bit shared by both local product gates.
            if mode in ("near", "sixnear"):
                nor("hb", "e0", "e1")
                hbl = "hb"
            else:
                hbl = port("h", [1, 2])
            for j, out in enumerate(NAMES[:4]):
                nor(out, hbl if j >= 2 else fbl, f"kb{j%2}")
    # A complementary transmission-gate latch isolates the dynamic read
    # before precharge. Include feedback, two inverters and both local clocks.
    rails = RAILS
    terms = outputs(mode)
    if old is not None:
        assert not repeat and not prior
        rails += ("latch", "pulse")
        lines += ["Vlatch latch 0 .7", "Vpulse pulse 0 .7",
                  "Vclock clock 0 pulse(0 .7 690p 15p 15p 165p 3333p)"]
        inv("phib", "clock", "pulse", 5)
        inv("phi", "phib", "pulse", 5)
        lines += ["Cphi phi 0 .3f", "Cphib phib 0 .3f"]
        prev = expected(*old, mode)
        for j, name in enumerate(terms):
            inp, out, back = "l"+name, "y"+name, "n"+name
            for node, g1, g2 in ((name, "phi", "phib"), (out, "phib", "phi")):
                fet(inp, g1, node, "latch")
                fet(inp, g2, node, "latch", True)
            inv(back, inp, "latch")
            inv(out, back, "latch")
            v = prev[j] * VDD
            lines.append(f".ic v({inp})={v} v({out})={v} v({back})={VDD-v}")
        probes.extend(["phi", "phib", *terms])
        terms = tuple("y"+t for t in terms)
    loads = RAW_FF if mode in ("raw", "raw6") else PIN_FF
    for j, out in enumerate(terms):
        lines.append(f"Cout{j} {out} 0 {loads[j] if pin else .5}f")
    stop = 5133 if repeat else 1800
    vectors = [f"v({v})" for v in (*terms, *probes, *(f"q{rows-1}_{i}{x}" for i in range(4) for x in ("", "b")))]
    vectors += [f"i(v{rail})" for rail in rails]
    lines += [".control", f"pre_osdi {Path.cwd()}/bsimcmg.osdi",
              "set wr_singlescale", "set wr_vecnames", "set numdgt=10",
              f"tran {step}p {stop}p 0 {step}p", "wrdata sample " + " ".join(vectors),
              "quit", ".endc", ".end"]
    return "\n".join(lines) + "\n"
