"""Trace selected pins on the unique-instance, no-expression buffered cluster netlist."""
from collections import defaultdict
import hashlib
import re

TOP = "openbpu4_cluster_top"
INVERTERS = ("INVxp67_ASAP7_75t_R", "INVx1_ASAP7_75t_R")
MARK = b"__ob4_root_iso_"
DDR = b"__ob4_ddr_"
HEADER = re.compile(rb"^module ([^\s(]+)", re.M)
META = re.compile(rb"^  (?:assign|input|output|inout|wire \[).*$|"
                  rb"^  (?:\\\S+|OB4RAM_\w+) +\S+ +\(\n(?:    \.\w+\(.*\),?\n)+  \);", re.M)
CELL = re.compile(rb"^  (\w+_ASAP7_75t_R) +(\S+) +\(\n((?:    \.\w+\(.*\),?\n)+)  \);", re.M)
PIN = re.compile(r"\.(\w+)\((.*)\)")
NAME = re.compile(r"(\w[\w$]*|\\\S+)(?: *\[(\d+)(?::(\d+))?\])?")


def require(test, message):
    if not test:
        raise ValueError(message)


def owner(kind):
    if kind == TOP:
        return ""
    head, mark, path = kind.partition("$" + TOP + ".")
    require(mark and head and path, "Unrecognized specialized module " + kind)
    return path


def pieces(graph, expected):
    """Stream complete cell instances and preserve every byte for collapse checks."""
    h = hashlib.sha256()
    scope, buf = None, b""
    with graph.open("rb") as f:
        while True:
            chunk = f.read(4 << 20)
            h.update(chunk)
            buf += chunk
            if chunk:
                last = buf.rfind(b"\n  );\n")
                if last < 0:
                    continue
                part, buf = buf[:last+6], buf[last+6:]
            else:
                part, buf = buf, b""
            require(MARK not in part and DDR not in part, "Isolation prefix collision")
            start = 0
            for match in HEADER.finditer(part):
                if start < match.start():
                    yield scope, part[start:match.start()]
                scope = owner(match[1].decode())
                start = match.start()
            if start < len(part):
                yield scope, part[start:]
            if not chunk:
                break
    require(h.hexdigest() == expected, "Different uncompressed graph")


def expand(scope, expr, widths):
    """Resolve the Yosys MSB-first concatenations and slices. Keep escaped names distinct."""
    expr = expr.strip()
    if expr.startswith("{"):
        require(expr.endswith("}"), expr)
        return [x for item in expr[1:-1].split(",") for x in expand(scope, item, widths)]
    if "'" in expr:
        require(re.fullmatch(r"\d+'b[01xz]+", expr), expr)
        return [None] * int(expr.split("'")[0])
    m = NAME.fullmatch(expr)
    require(m, "Unsupported net " + expr)
    base, hi, lo = m.groups()
    if hi:
        hi, lo = int(hi), int(lo or hi)
    elif (scope, base) in widths:
        hi, lo = widths[scope, base]
    else:
        return [(scope, base)]
    require(hi >= lo, "Review packed order")
    sep = " " if base.startswith("\\") else ""
    return [(scope, base + sep + f"[{k}]") for k in range(hi, lo-1, -1)]


def scalar(scope, expr, widths):
    """Normalize scalar concatenations and single-bit part selects on primitive pins."""
    net = expr.rstrip()
    if net.startswith("{") or ":" in net:
        bits = expand(scope, net, widths)
        require(len(bits) == 1, "Non-scalar primitive pin")
        if bits[0] is not None:
            return bits[0][1]
    return net


def trace(graph, expected, references, endpoints):
    """Follow only wire equivalences. Never join across gates, constants or memories."""
    requested = defaultdict(set)
    for scope, cell, pin in references:
        requested[scope].add(cell.encode())
    widths, ports, tapped = {}, {}, {}
    children, modules, equations, macros = set(), set(), [], []
    for scope, part in pieces(graph, expected):
        if scope is None:
            continue
        if HEADER.match(part):
            require(scope not in modules, "Repeated definition " + scope)
            modules.add(scope)
        if scope in requested:
            for match in CELL.finditer(part):
                if match[2] in requested[scope]:
                    inst = match[2].decode()
                    require((scope, inst) not in tapped, "Duplicate cell " + inst)
                    tapped[scope, inst] = dict(PIN.findall(match[3].decode()))
        for row in META.finditer(part):
            line = row[0].decode()
            if line.startswith(("  input ", "  output ", "  wire ")):
                role, name = line.strip()[:-1].split(" ", 1)
                if name.startswith("["):
                    bounds, name = name.split(" ", 1)
                    widths[scope, name.rstrip()] = tuple(map(int, bounds[1:-1].split(":")))
                if role != "wire":
                    ports[scope, name.rstrip()] = role
            elif line.startswith("  assign "):
                lhs, rhs = line[9:-1].split(" = ")
                equations.append((scope, lhs, scope, rhs))
            elif line.startswith("  \\"):
                kind, inst = line.split()[:2]
                child = owner(kind)
                path = ".".join(x for x in (scope, inst.lstrip("\\")) if x)
                require(child == path and child not in children, "Review child " + child)
                children.add(child)
                equations.extend((child, p, scope, net) for p, net in PIN.findall(line) if net)
            elif line.startswith("  OB4RAM"):
                macros.extend((scope, net) for _, net in PIN.findall(line) if net)
            else:
                raise ValueError("Unsupported declaration " + line[:80])
    require(modules == children | {""}, "Unexpected module sharing or omissions")
    parent, connected, excluded = {}, set(), set()

    def root(key):
        while key in parent:
            up = parent[key]
            if up in parent:
                parent[key] = parent[up]
            key = parent[key]
        return key

    for a, lhs, b, rhs in equations:
        if a != b:
            require((a, lhs) in ports, f"Unknown child port {a} {lhs}")
        x, y = expand(a, lhs, widths), expand(b, rhs, widths)
        require(len(x) == len(y), "Bit width mismatch " + lhs[:80])
        for i, j in zip(x, y):
            if i is None or j is None:
                excluded.update(t for t in (i, j) if t is not None)
                continue
            connected.update((i, j))
            i, j = root(i), root(j)
            if i != j:
                parent[i] = j
    for scope, net in macros:
        excluded.update(expand(scope, net, widths))
    tied_or_macro = {root(k) for k in excluded if k}
    for scope, name in ports:
        if not scope:
            excluded.update(expand(scope, name, widths))
    blocked = {root(k) for k in excluded if k}
    groups = defaultdict(list)
    for (scope, cell, pin), observations in references.items():
        require(pin in tapped.get((scope, cell), {}), f"Unresolved primitive {scope}/{cell}/{pin}")
        key = root((scope, scalar(scope, tapped[scope, cell][pin], widths)))
        groups[key].extend(observations)
    ddr = {}
    if endpoints:
        require(ports["", "ddr_bytes_i"] == "input" and widths["", "ddr_bytes_i"] == (63, 0),
                "Expected a 64-bit DDR size input")
        for i in range(64):
            key = root(("", f"ddr_bytes_i[{i}]"))
            require(key not in tied_or_macro, "Unexpected DDR receiver on a macro or literal")
            require(key not in groups, "DDR bit is also an electrical target")
            groups[key] = []
            ddr[key] = i
    ddr_connections = defaultdict(set)
    aliases = defaultdict(dict)
    for bit in connected | groups.keys():
        key = root(bit)
        if key in groups:
            aliases[bit[0]][bit[1]] = key
            if key in ddr:
                ddr_connections[key].add(bit)
    del connected, parent
    pins = defaultdict(list)
    for scope, part in pieces(graph, expected):
        if scope not in aliases:
            continue
        names = aliases[scope]
        for match in CELL.finditer(part):
            for port, net in PIN.findall(match[3].decode()):
                name = scalar(scope, net, widths)
                if name in names:
                    key = names[name]
                    pins[key].append((scope, match[2].decode(), match[1].decode(), port, net))
    direct = {}
    for key, bit in ddr.items():
        net = f"ddr_bytes_i[{bit}]"
        cores = {s for s, _ in endpoints[bit]}
        require(len(cores) == 2 and all(cores), "Expected independent DDR branches")
        require(ddr_connections[key] == {(s, net) for s in cores | {""}}, "DDR alias mismatch")
        require(len(pins[key]) == 2 and {p[:2] for p in pins[key]} == endpoints[bit] and
                all(p[2:] == ("DFFHQNx1_ASAP7_75t_R", "D", net) for p in pins[key]),
                "Unexpected DDR receiver")
        direct[bit] = pins[key]
    return [(key, key in blocked, groups[key], pins[key]) for key in sorted(groups) if key not in ddr], direct


def ddr_logic(bits):
    """Preserve untouched bus bits as aliases, delaying both branches of a failing bit."""
    lines = ["  wire [63:0] __ob4_ddr_held;"]
    for i in sorted(bits):
        lines.append(f"  wire __ob4_ddr_mid_{i};")
    for i in range(64):
        src, dst = f"ddr_bytes_i[{i}]", f"__ob4_ddr_held[{i}]"
        if i not in bits:
            lines.append(f"  assign {dst} = {src};")
            continue
        mid = f"__ob4_ddr_mid_{i}"
        for cell, name, a, y in ((INVERTERS[0], "inv", src, mid), (INVERTERS[1], "out", mid, dst)):
            lines.append(f"  {cell} __ob4_ddr_{name}_{i} (\n    .A({a}),\n    .Y({y})\n  );")
    return ("\n".join(lines) + "\n").encode()


def isolate(graph, dest, expected, sites, buffer, hold_ddr):
    """Patch only selected primitive outputs. Independently collapse the saved bytes."""
    by_scope = defaultdict(dict)
    for ordinal, site in enumerate(sites):
        scope, inst, kind, pin, net = site
        require(pin == "Y" and NAME.fullmatch(net.rstrip()) and inst not in by_scope[scope],
                "Ambiguous isolation site")
        by_scope[scope][inst] = (ordinal, kind, net)
    done, reverse = set(), []
    counts = [0, 0]
    require(set(hold_ddr) <= set(range(64)), "Invalid DDR bit")
    with dest.open("xb") as out:
        for scope, part in pieces(graph, expected):
            changes = []
            if hold_ddr and scope == "":
                # Add logic only after all top-level declarations (including the PI list).
                if not counts[0]:
                    instance = re.search(rb"^  (?:\\\S+|\w+_ASAP7_75t_R|OB4RAM_\w+) +\S+ +\($",
                                         part, re.M)
                    if instance:
                        changes.append((instance.start(), b"", ddr_logic(hold_ddr)))
                        counts[0] += 1
                for m in re.finditer(rb"^    \.ddr_bytes_i\(ddr_bytes_i\)", part, re.M):
                    changes.append((m.start(), m[0], b"    .ddr_bytes_i(__ob4_ddr_held)"))
                    counts[1] += 1
            if scope in by_scope:
                for m in CELL.finditer(part):
                    inst = m[2].decode()
                    if inst not in by_scope[scope]:
                        continue
                    number, kind, net = by_scope[scope][inst]
                    token = f".Y({net})".encode()
                    require(number not in done and kind == m[1].decode() and m[0].count(token) == 1,
                            f"Stale site {scope}/{inst}")
                    label = MARK + str(number).encode()
                    wire = label + b"_n"
                    body = (b"  wire " + wire + b";\n" + m[0].replace(token, b".Y(" + wire + b")") +
                            b"\n  " + buffer.encode() + b" " + label + b" (\n    .A(" + wire + b"),\n    " +
                            token + b"\n  );")
                    done.add(number)
                    changes.append((m.start(), m[0], body))
            last = 0
            for pos, original, replacement in sorted(changes):
                require(pos >= last, "Overlapping graph edits")
                out.write(part[last:pos])
                reverse.append((out.tell(), replacement, original))
                out.write(replacement)
                last = pos + len(original)
            out.write(part[last:])
    require(len(done) == len(sites), "Incomplete patch")
    require(not hold_ddr or counts == [1, 2], "Missing DDR binding")
    original, changed = hashlib.sha256(), hashlib.sha256()
    with dest.open("rb") as f:
        for position, replacement, old in reverse:
            require(position >= f.tell(), "Overlapping patches")
            while f.tell() < position:
                data = f.read(min(position - f.tell(), 4 << 20))
                require(data, "Truncated graph")
                changed.update(data)
                original.update(data)
            require(f.read(len(replacement)) == replacement, "Changed patch")
            changed.update(replacement)
            original.update(old)
        while chunk := f.read(4 << 20):
            original.update(chunk)
            changed.update(chunk)
    require(original.hexdigest() == expected, "Collapse did not reproduce source")
    return dict(netlist_sha256=changed.hexdigest(), collapsed_sha256=original.hexdigest())
