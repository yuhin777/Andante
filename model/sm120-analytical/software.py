"""Untimed SM120 H64 cached-prefill work, based on FlashInfer 4f3c43c.

All counts are grid totals. See software.md for code locations, bounds on
input-dependent paths and where algorithmic operations replace SASS counts.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from phases import native_h64
from gather import PhysicalGather
import selection
from schema import Node, Traffic, Unsupported


def ceildiv(n, d):
    return (n + d - 1) // d


def _mem(tag, size, unique=None, write=False, offset=0):
    return Traffic(tag, size, size if unique is None else min(size, unique), write, offset,
                   mergeable=not write and tag in ("k", "ks", "local_cache", "compressed_cache"))


def _out(tag, size, unique=None, offset=0):
    return _mem(tag, size, unique, True, offset)


def _emit(nodes, name, stage, ctas, work, traffic, *, deps=(), **options):
    deps = (nodes[-1].name,) if nodes else deps
    nodes.append(Node(name, stage, deps, ctas, work=dict(work),
                      traffic=tuple(t for t in traffic if t.size), **options))


# M (as a function of total queries), K, N. CUTLASS names list N before M
# because the contiguous result width is the first column-major dimension.
def gemm_shapes(n):
    return {
        "q_a": (n, 4096, 1024), "q_b": (n, 1024, 64*512),
        "kv": (n, 4096, 512), "index_q": (n, 1024, 64*128),
        "q_hadamard": (n*64, 128, 128), "head_projection": (n, 4096, 64),
        "kv_compress": (n, 4096, 2048), "key_compress": (n, 4096, 512),
        "key_hadamard": (n//4, 128, 128),
    }


def validate_gemm(launches, n):
    shapes = gemm_shapes(n)
    if not isinstance(launches, dict) or launches.keys() != shapes.keys():
        raise Unsupported("expected one launch descriptor per preparation GEMM")
    fields = {"rows", "tile_m", "tile_n", "tile_k", "depth", "gx", "gy", "gz",
              "threads", "regs", "smem", "reduce_ctas", "reduce_threads", "reduce_regs",
              "reduce_smem"}
    for name, (m, k, d) in shapes.items():
        a = launches[name]
        if (not isinstance(a, dict) or a.keys() - {"zero_bytes"} != fields or
                any(type(v) is not int or v < 0 for v in a.values())):
            raise Unsupported(f"{name} requires a closed, integer-only launch descriptor")
        tm, tn, tk = a["tile_m"], a["tile_n"], a["tile_k"]
        if (a["rows"] != m or not min(tm, tn, tk, a["depth"], a["gz"]) or
                tm % 16 or tn % 8 or tk % 16 or k % tk or a["gz"] > k//tk or
                a["gx"]*a["gy"] != ceildiv(m, tm)*ceildiv(d, tn)):
            raise Unsupported(f"{name} grid does not cover its matrix")
        if "zero_bytes" in a and (a["zero_bytes"] != 4*a["gx"]*a["gy"]
                                  or a["gz"] <= 1 or a["reduce_ctas"]):
            raise Unsupported("expected one serial split-K semaphore per output tile")
        if a["reduce_ctas"]:
            if a["gz"] < 2:
                raise Unsupported("a reduction requires multiple K slices")
        elif any(a["reduce_"+field] for field in ("regs", "smem", "threads")):
            raise Unsupported("stray split-K reducer metadata")
        for prefix in ("", "reduce_") if a["reduce_ctas"] else ("",):
            t = a[prefix+"threads"]
            if (t % 32 or not 32 <= t <= 1024 or not 1 <= a[prefix+"regs"] <= 255
                    or a[prefix+"smem"] > 99*1024):
                raise Unsupported(f"invalid CTA resources for {name}")


def _check(w):
    if any(type(n) is not int or n <= 0 for n in (w.batch, w.rows, w.length)):
        raise Unsupported("positive integer batch, appended rows and final length required")
    if type(w.seed) is not int or not 0 <= w.seed < 2**63:
        raise Unsupported("expected a nonnegative 63-bit seed")
    if any(type(x) is not int or x < 1 for x in (w.tile, w.slots, w.panels)):
        raise Unsupported("integer tile, slot and panel counts required")
    if w.length <= w.rows or w.length % 4 or w.rows % 4:
        raise Unsupported("cached and appended token counts must be positive multiples of four")
    if max(w.total, w.batch * (w.length // 4)) >= 2**31:
        raise Unsupported("cumulative query and key offsets must fit int32")
    if w.gemm is not None:
        validate_gemm(w.gemm, w.total)
    if w.locality not in ("random", "linear"):
        raise Unsupported("unknown KV locality")
    if w.addresses is not None and len(w.addresses) != w.total:
        raise Unsupported("expected one physical address list per row")
    for field in (w.candidates, w.fallback):
        if field is not None and not isinstance(field, dict):
            raise Unsupported("row metadata must be a dictionary")
        for r, count in (field or {}).items():
            if type(r) is not int or not 0 <= r < w.total or type(count) is not int:
                raise Unsupported("invalid row or counter")
            if _visible(w, r | 1) <= 49152:
                raise Unsupported("resident pairs cannot have SCAN counters or EXACT work")
    for r, count in (w.candidates or {}).items():
        if not 0 <= count <= _visible(w, r):
            raise Unsupported("candidate count outside visible key range")
        if (count < 512 or count > 8192) != (r in (w.fallback or {})):
            raise Unsupported("candidate count disagrees with EXACT queue")
    if any(v not in (4, 7) for v in (w.fallback or {}).values()):
        raise Unsupported("EXACT needs four score passes or seven with tied-ID selection")


def prepare(w, hw):
    """Prepared.run and Batch.prepare, in single-stream program order."""
    _check(w)
    out = []
    n = w.total

    def grid(name, ctas, work, traffic, **kwargs):
        _emit(out, name, "prepare", ctas, work, traffic, **kwargs)

    def gemm(name, src, dst, m, k, d, tm, tn, *, fp32=False, weight=None):
        # A BF16 MMA covers 16*8 output cells and a depth of 16.
        a = w.gemm[name] if w.gemm is not None else None
        if a:
            tm, tn, tk = a["tile_m"], a["tile_n"], a["tile_k"]
            threads, regs, smem = a["threads"], a["regs"], a["smem"]
            stages, splits = a["depth"], a["gz"]
        else:
            threads = 256 if tm * tn > 16384 else 128
            stages, tk, splits = 2, 32, 1
            regs = tm * tn // threads + 32
            smem = stages * tk * (tm + tn) * 2
        gm, gn = ceildiv(m, tm), ceildiv(d, tn)
        ab = 2 * (m * k * gn + k * d * gm)
        c = m * d * (4 if fp32 else 2)
        mma = gm * gn * tm * tn * k // 2048
        # Splitting K partitions the same dot products. Without a distinct
        # reduction grid assume chained partial updates of the result tile.
        reduction = a and a["reduce_ctas"]
        work = dict(bf16=mma, shared=2*ab, other=ceildiv(ab+c*splits, 16*32))
        traffic = [_mem(src, 2*m*k*gn, 2*m*k),
                   _mem(weight or name+"_matrix", 2*k*d*gm, 2*k*d)]
        adds = ceildiv((splits-1)*m*d, 32)
        if reduction:
            traffic.append(_out("gemm_partials", c*splits))
        else:
            traffic.append(_out(dst, c*splits, c))
            if splits > 1:
                traffic.append(_mem(dst, c*(splits-1), c))
                work.update(ffma=adds)
        if a and a.get("zero_bytes"):
            grid(name+"_zero", 1, {}, [_out("semaphores", a["zero_bytes"])],
                 engine="control", sectors_per_warp=ceildiv(a["zero_bytes"], 32))
            traffic.extend([_mem("semaphores", gm*gn*splits*4, gm*gn*4),
                            _out("semaphores", gm*gn*splits*4, gm*gn*4)])
        grid(name, gm*gn*splits, work, traffic, threads=threads, regs=regs, smem=smem,
             depth=stages, sectors_per_warp=16 if a else 4,
             stats={"gemm_macs": m*k*d, "padded_macs": mma*2048,
                                  "captured_gemms": int(a is not None),
                                  "split_gemms": int(splits > 1)})
        if reduction:
            grid(name+"_reduce", reduction,
                 dict(ffma=adds, other=ceildiv(c*(splits+1), 16*32)),
                 [_mem("gemm_partials", c*splits), _out(dst, c)],
                 threads=a["reduce_threads"], regs=a["reduce_regs"], smem=a["reduce_smem"])

    def vector(name, count, width, work, traffic):
        grid(name, count, {k: ceildiv(v * count, 32) for k, v in work.items()},
             traffic, threads=128, regs=32, smem=4 * ceildiv(width, 32))

    def rotate(name, src, dst, count, d, rows, norm=True):
        # tl.gather partner, two angle streams, and optional weighted RMS.
        # Two partner elements share each angle. At width 512 the four
        # scalar angle loads in each warp revisit the same 32 FP32 words.
        # At width 128 each of the two loads covers 16 FP32 words.
        if d not in (128, 512):
            raise Unsupported("no compiled rotation layout for this width")
        angle_bytes = 4 * (4*32 if d == 512 else 2*16) * 4
        traffic = [_mem(src, count * d * 2), _mem("angles_" + str(rows),
                   count * angle_bytes, rows * 32 * 8), _out(dst, count * d * 2)]
        if norm:
            traffic.append(_mem("gain_" + str(d), count * d * 4, d * 4))
        vector(name, count, d, dict(ffma=3*d + (4*d + 2 if norm else 0),
                                    sfu=int(norm), shuffle=d, reduce=d * int(norm),
                                    imad=d, other=2*d), traffic)

    gemm("q_a", "hidden", "latent_raw", n, 4096, 1024, 128, 128)
    vector("norm", n, 1024, dict(ffma=3*1024+2, sfu=1, reduce=1024),
           [_mem("latent_raw", n*2048), _out("latent", n*2048)])
    gemm("q_b", "latent", "q_raw", n, 1024, 64*512, 128, 256)
    rotate("q_rope", "q_raw", "query", n*64, 512, w.rows)
    gemm("kv", "hidden", "kv_raw", n, 4096, 512, 128, 64)
    rotate("kv_rope", "kv_raw", "local", n, 512, w.rows)
    gemm("index_q", "latent", "iq_raw", n, 1024, 64*128, 128, 256)
    rotate("index_rope", "iq_raw", "iq_rot", n*64, 128, w.rows, False)
    gemm("q_hadamard", "iq_rot", "iq_trans", n*64, 128, 128, 256, 128, weight="hadamard")
    gemm("head_projection", "hidden", "head_raw", n, 4096, 64, 128, 64)
    grid("scale", ceildiv(n, 16), dict(ffma=n*2),
         [_mem("head_raw", n*128), _out("scaled", n*128)], threads=128)
    grid("cast", ceildiv(n, 8), dict(other=n*2),
         [_mem("scaled", n*128), _out("weights", n*256)], threads=128)
    for label, d, dst in (("kv", 512, "extra"), ("key", 128, "ik_rot")):
        x = label + "_projected"
        gemm(label + "_compress", "hidden", x, n, 4096, 4*d, 128,
             128 if d == 512 else 64, fp32=True)
        # Eight overlapping inputs and two streams (value, gate). First group
        # uses four cached projections. The last group's future half is unused.
        items = (n // 4) * d
        prev = w.batch * 4 * d * 2 * 4
        vector(label + "_pool", items // 32, 256,
               dict(ffma=32*(8*5 + 7*3 + 1), sfu=32*8, reduce=3*256),
               [_mem(x, items*64 - prev), _mem(label + "_previous", prev),
                _mem(label + "_bias", items*32, 4*2*d*4), _out(label + "_pooled", items*2)])
        rotate(label + "_compressed_rope", label + "_pooled", dst, n//4, d, w.rows//4)
    gemm("key_hadamard", "ik_rot", "ik_trans", n//4, 128, 128, 64, 64, weight="hadamard")
    for label, src, count in (("q", "iq_trans", n*64), ("k", "ik_trans", n//4)):
        first = 0 if label == "q" else (w.length-w.rows)//4
        if label == "q":
            writes = [_out("q_index", count*64), _out("qs", count*4)]
        elif w.design.startswith("P"):
            pitch = ceildiv(ceildiv(w.length//4, 16)*1088, 128)*128
            writes = [_out("packed_key", w.rows//4*68, offset=b*pitch + (first//16)*1088)
                      for b in range(w.batch)]
        else:
            writes = [_out(tag, w.rows//4*width, offset=(b*(w.length//4)+first)*width)
                      for b in range(w.batch) for tag, width in (("k", 64), ("ks", 4))]
        vector("pack_" + label, count, 128, dict(ffma=2*128+4*4, reduce=128, sfu=8,
               other=64), [_mem(src, count*256), *writes])
    for name, src, count in (("local", "local", n), ("compressed", "extra", n//4)):
        vector("append_" + name, count, 512, dict(ffma=2*512+4*8, reduce=512, sfu=16,
               imad=512, other=512), [_mem(src, count*1024),
               _mem(name+"_pages", count*4, 4*w.batch*ceildiv(count//w.batch+63, 64)),
               _out(name+"_cache", count*584)])
    return out


def _visible(w, row):
    return (w.length - w.rows + row % w.rows + 1) // 4


@dataclass(frozen=True)
class Pair:
    row: int
    lo: int
    hi: int
    start: int
    tiles: int

    @property
    def base(self):
        return self.start // 128 * 128

    @property
    def sample(self):
        t = self.tiles
        return min(t, 64, max(min(32, max(8, t//8)), ceildiv(t, 16)))


def _pairs(w, first, count):
    for row in range(first, first + count, 2):
        start = (row // w.rows) * (w.length // 4)
        lo, hi = _visible(w, row), _visible(w, row+1)
        yield Pair(row, lo, hi, start, ceildiv(start % 128 + hi, 128))


def _splits(rows, keys, sms):
    units = max(1, rows // 256)
    best, cost = 1, ceildiv(units, sms)
    for s in range(2, min(4*sms//units + 1, ceildiv(keys, 128)//8) + 1):
        new = ceildiv(units*s, sms)/s
        if new < 0.97 * cost:  # binding.cu choose_kv_splits
            best, cost = s, new
    return best


@lru_cache(maxsize=512)
def _sample_offsets(tiles, samples):
    return tuple((i * tiles // samples) * 16 for i in range(samples*8))


def _union(intervals):
    """Length of a union of half-open byte or token intervals."""
    total = end = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def _score(w, hw, pairs, mode, grid, *, spill=False, unit=1, splits=1):
    """Return work, traffic, diagnostics and the longest CTA's tensor demand."""
    exact = mode == "exact"
    sample = mode == "sample"
    lanes = keys = pieces = valid = 0
    ranges, sample_ranges, cta = [], {}, Counter()
    total_keys = w.batch * (w.length//4)
    for p in pairs:
        t = p.sample if sample else p.tiles
        lanes += t*128*(1 if exact else 2)
        if sample:
            group = (p.base, p.tiles, t)
            if group not in sample_ranges:
                intervals = [(p.base+i, min(total_keys, p.base+i+16))
                             for i in _sample_offsets(p.tiles, t)]
                ranges.extend(intervals)
                sample_ranges[group] = sum(b-a for a, b in intervals)
            keys += sample_ranges[group]
            pieces += ceildiv(t, unit)
            for i in range(0, t, unit):
                cta[((p.row//2)*(64//unit) + i//unit) % grid] += min(unit, t-i)
            # Unaligned segment boundaries can mask several 16-key boxes.
            for n in (p.lo, p.hi):
                start = p.start - p.base
                end = start+n
                valid += _sample_valid(p.tiles, t, start, end)
        else:
            limit = min(total_keys, p.base+t*128)
            ranges.append((p.base, limit))
            keys += limit-p.base
            valid += p.hi if exact else p.lo+p.hi
            if exact:
                span = ceildiv(t, splits)
                for s in range(ceildiv(t, span)):
                    cta[(pieces+s) % grid] += min(span, t-s*span)
                pieces += splits
            elif mode == "resident":
                cta[(w.total//2-1-p.row//2) % grid] += t
                pieces += 1
    if mode == "scan" and pairs:
        # At each stream-K boundary the next CTA reloads Q unless that
        # boundary is also a change of query pair.
        per = ceildiv(lanes//256, grid)
        pos = 0
        for p in pairs:
            pieces += (pos+p.tiles-1)//per - pos//per + 1
            pos += p.tiles
        cta[0] = per
    max_tiles = max(cta.values(), default=0)
    diag = {mode+"_lanes": lanes, mode+"_tiles": lanes//(128 if exact else 256),
            mode+"_valid": valid, mode+"_pieces": pieces}
    if not pairs:
        return Counter(), [], diag, 0
    first = min(p.row for p in pairs)
    if spill:
        # The dense read control applies the validity test before loading.
        # Distinct rows have a fixed pitch, even for a masked tail. In the
        # fully associative model number each row's sampled sectors first.
        # Both full passes still access the complete row. The 16-key boxes
        # are sector aligned. Only the last visible box can end mid-sector.
        spans = []
        for p in pairs:
            for row, n in ((p.row, p.hi),) if exact else ((p.row, p.lo), (p.row+1, p.hi)):
                if sample:
                    lo = p.start - p.base
                    n = _sample_valid(p.tiles, p.sample, lo, lo+n)
                if n:
                    spans.append(_mem("spill", n*4, offset=row*w.length))
        return Counter(imad=ceildiv(lanes, 32), other=ceildiv(valid, 32)), spans, diag, 0
    distinct = _union(ranges)
    first_key = min(a for a, _ in ranges)
    query_pairs = len({p.row//2 for p in pairs})
    traffic = [_mem("k", keys*64, distinct*64, offset=first_key*64),
               _mem("ks", keys*4, distinct*4, offset=first_key*4)]
    for tag, width in (("q_index", 4096), ("weights", 256), ("qs", 256)):
        traffic.append(_mem(tag, pieces*2*width, query_pairs*2*width, offset=(first & ~1)*width))
    # Eight independent head fragments, two k64 steps, eight math warps.
    # Per score: 64 ReLUs, 32 MUL, 32 FMA, 32 ADD and two rounds
    # of shuffle-add across the four cooperating lanes.
    work = Counter(fp4=lanes, ffma=lanes*168//32, shuffle=lanes*8//32,
                   imad=lanes//32, other=pieces*3 + diag[mode+"_tiles"]*(8 if sample else 2))
    # Q fragments retained across a piece except for unbalanced EXACT.
    q_read = lanes//128*4352 if exact else pieces*8704
    work["shared"] = (pieces*9216 + 8*q_read + 2*diag[mode+"_tiles"]*128*
                      (64 if sample else 68) + lanes*64*4//16)
    diag["k64_mma"] = lanes
    diag["reduction_shuffles"] = work["shuffle"]
    diag["visible_scores"] = valid if mode in ("resident", "scan") else 0
    return work, traffic, diag, max_tiles*(128 if exact else 256)/hw["fp4_rate"]


@lru_cache(maxsize=8192)
def _sample_valid(tiles, samples, start, end):
    offsets = _sample_offsets(tiles, samples)
    return sum(max(0, min(i+16, end)-max(start, i)) for i in offsets)


def _radix(work, rows, count):
    # Four 8-bit passes, with a 256-bin clear and warp-0 prefix each time.
    updates = count + 3*rows
    work.update(imad=4*ceildiv(3*count + rows*256, 32), shuffle=4*5*rows,
                other=ceildiv(count,32)+3*rows,
                shared=4*(4*count + rows*256*8)+8*updates, barriers=12*rows)


def _finish(work, traffic, vis, count, first, threads):
    """Finalize ordinary (no cutoff tie) candidate lists or EXACT output."""
    rows = len(vis)
    words = sum(ceildiv(n, 32) for n in vis if n <= 8192*32)
    sort = sum(n > 8192*32 for n in vis)
    _radix(work, rows, count)
    work.update(imad=ceildiv(4*count + 4*words + rows*512*4 + sort*45*512, 32),
                shared=count*16 + words*16 + rows*512*16, barriers=rows*3 + (rows-sort)*5,
                shuffle=ceildiv(count, 32) + (rows-sort)*5*(threads//32+1) + sort*45*16)
    traffic.extend([_mem("candidates", count*8), _out("ids", rows*2048, offset=first*2048)])


def _index(w, hw, deps, *, spill=False):
    out = []
    sms = int(hw["sms"])
    n, bound = w.total, w.length//4
    regular = dict(threads=384, regs=168, smem=72304, depth=5)
    metadata = ceildiv(n, 256) if bound > 16384 else 0
    _emit(out, "rows", "index", ceildiv(n, 256),
          dict(imad=ceildiv(n*((w.batch-1).bit_length()+8), 32),
               reduce=metadata*8, shared=64*metadata, barriers=metadata),
          [_mem("offsets", n*(24+4*(w.batch-1).bit_length()), 16*w.batch+8),
           _out("row_ranges", 8*n), _out("classes", 4*metadata)], deps=deps, threads=256, regs=26, smem=1024)

    def score(mode, pairs, grid, **kwargs):
        work, traffic, stats, floor = _score(w, hw, pairs, mode, grid, spill=spill, **kwargs)
        traffic.append(_mem("row_ranges", len(pairs)*16, n*8))
        return work, traffic, stats, dict(floor=floor, qk=bool(pairs) and not spill,
                                        prologue=hw["l2_latency"] if pairs and not spill else 0)

    resident = defaultdict(list)
    for p in _pairs(w, 0, n):
        if p.hi <= 49152:
            resident[(p.hi-1)//16384].append(p)
    for i in range(min(3, ceildiv(bound, 16384))):
        pairs = resident[i]
        grid = min(n//2, sms)
        name = "resident_" + str(i+1)
        work, traffic, stats, options = score("resident", pairs, grid)
        traffic.append(_mem("classes", grid*metadata*4, metadata*4))
        if metadata:
            work.update(barriers=grid, reduce=grid*ceildiv(metadata, 32))
        if pairs:
            lengths = [v for p in pairs for v in (p.lo, p.hi)]
            slots = 4 if i == 0 else 2
            stride = min(ceildiv(bound, 32)*32, (i+1)*16384)
            scratch = grid*slots*2*stride*4
            active = [v for v in lengths if v > 512]
            sample = first_loads = second_loads = sweep_sectors = 0
            for length in active:
                sampled, a, b, unique = selection.sectors(length)
                sample += sampled
                first_loads += a
                second_loads += b
                sweep_sectors += unique
            words = sum(ceildiv(v, 32) for v in active)
            sweeps = sum(active)*2
            # Ordinary resident path: two sweeps and a direct cut-bin rank.
            # Optional repeated narrowing or a large tied list needs more data.
            work.update(imad=ceildiv(2*sum(lengths)+4*sweeps+words*4+2*sample, 32),
                        shuffle=len(active)*5, shared=8*2048*len(active)+8*sample,
                        other=ceildiv(sum(lengths) + sweeps + sample, 32))
            traffic.extend([_out("scratch", sum(lengths)*4, scratch),
                            Traffic("scratch", sample*32, min(sample*32, scratch), scattered=True),
                            _mem("scratch", sweep_sectors*2*32, min(scratch, sweep_sectors*32)),
                            _out("bitmap", words*4, grid*11*stride//8),
                            _mem("bitmap", words*4, grid*11*stride//8),
                            _out("ids", len(lengths)*2048, offset=pairs[0].row*2048)])
            duration, stall = selection.resident(hw, pairs, n, grid, slots, spill)
            options["floor"] = max(options["floor"], duration)
            stats.update(resident_rows=len(lengths), resident_sweep_keys=sweeps,
                         resident_sample_sectors=sample,
                         resident_sweep_references=first_loads+second_loads,
                         resident_sweep_sectors=2*sweep_sectors,
                         resident_slot_stalls=stall)
        _emit(out, name, "index", grid, work, traffic, stats=stats, **options, threads=384,
              regs=168, smem=88688, depth=5)

    if bound <= 49152:
        return out
    for first in range(0, n, 4096):
        size = min(4096, n-first)
        fused = size <= sms
        short = first//4096
        pairs = [p for p in _pairs(w, first, size) if p.hi > 49152]
        rows = [p.row+j for p in pairs for j in range(2)]
        flags = [r for r in rows if r in (w.fallback or {})]
        unit = 4 if size//2*16 >= 2*sms else 1
        grid = min(sms, size//2*(64//unit))
        work, traffic, stats, options = score("sample", pairs, grid, unit=unit)
        slots = stats["sample_lanes"]
        traffic += [_out("sample", slots*4), _out("slots", len(rows)*4)]
        work.update(other=slots//32)
        _emit(out, f"sample_{short}", "index", grid, work, traffic, stats=stats,
              **regular, **options)
        work = Counter(imad=ceildiv(slots*3+size*4, 32), shared=slots*4, barriers=len(rows)*3)
        _radix(work, len(rows), slots)
        tau_grid = grid if fused else size+1
        threads = 384 if fused else 1024
        row_slots = [0]*size
        for pair in pairs:
            i = pair.row-first
            row_slots[i:i+2] = [pair.sample*128]*2
        paths, chunks = selection.tau_paths(hw, row_slots, tau_grid, fused)
        valid_updates = len(rows)*threads
        work.update(shuffle=chunks*5*(threads//32+1), barriers=chunks*4+int(fused),
                    other=valid_updates//32, shared=8*valid_updates)
        _emit(out, f"tau_{short}", "index", tau_grid, work,
              [_mem("sample", slots*4), _mem("slots", len(rows)*4), _mem("row_ranges", size*8),
               _mem("row_ranges",size*8), _out("prefix", size*2),
               _out("threshold", len(rows)*4), _out("queue_count", 8)],
              floor=max(paths) if fused else 0, cta_cycles=paths,
              stats=dict(tau_prefix_chunks=chunks, tau_valid_updates=valid_updates,
                         tau_bin_updates_min=slots+3*len(rows), tau_bin_updates_max=4*slots),
              launch=not fused, serial=hw["grid_sync"] if fused else 0,
              **(regular if fused else dict(threads=1024, regs=39, smem=34816)))

        count = {r: (w.candidates or {}).get(r, 0 if r in (w.fallback or {}) else 1024)
                 for r in rows}
        staged = sum(min(8192, c) for c in count.values())
        work, traffic, stats, options = score("scan", pairs, sms)
        work.update(imad=ceildiv(stats["scan_lanes"]*2 + staged*4, 32),
                    shared=staged*16, other=ceildiv(staged, 32))
        traffic += [_mem("threshold", len(rows)*4), _mem("prefix", size*2),
                    _out("candidates", staged*8), _out("candidate_counts", len(rows)*4)]
        stats.update(scan_rows=len(rows), scan_candidates=sum(count.values()))
        _emit(out, f"scan_{short}", "index", sms, work, traffic, stats=stats,
              **regular, **options)

        ordinary = [r for r in rows if r not in (w.fallback or {})]
        work = Counter(imad=ceildiv(size, 32))
        traffic = [_mem("candidate_counts", len(rows)*4), _out("queue", len(flags)*4),
                   _out("queue_count", len(flags)*4, 4), _out("hist", len(flags)*8192)]
        _finish(work, traffic, [_visible(w, r) for r in ordinary],
                sum(count[r] for r in ordinary), ordinary[0] if ordinary else first, threads)
        _emit(out, f"finalize_{short}", "index", sms if fused else size, work, traffic,
              launch=not fused, serial=hw["grid_sync"] if fused else 0,
              floor=max((selection.radix(hw, count[r], 384 if fused else 1024,
                                         finalize=True, visible=_visible(w,r))
                         for r in ordinary), default=0),
              **(regular if fused else dict(threads=1024, regs=64, smem=71680)))
        exact = dict(regular, regs=110)
        _emit(out, f"exact_{short}", "index", sms, dict(imad=sms),
              [_mem("queue_count", sms*4, 4)], stats={"fallback_rows": len(flags)}, **exact)
        if not flags:
            continue
        splits = _splits(size, w.batch*bound, sms)
        for phase in range(7):
            active = [r for r in flags if not 3 <= phase < 6 or w.fallback[r] == 7]
            items = []
            for r in active:
                start = (r//w.rows)*bound
                visible = _visible(w, r)
                items.append(Pair(r, 0, visible, start, ceildiv(start%128 + visible, 128)))
            work, traffic, stats, options = score("exact", items, sms,
                                                   splits=splits)
            # WorkIter still emits a Q work unit for an inactive ID digit.
            if not spill and len(flags) > len(active):
                skipped = len(flags)-len(active)
                for tag, width in (("q_index", 4096), ("weights", 256), ("qs", 256)):
                    traffic.append(_mem(tag, skipped*splits*2*width, skipped*2*width))
                work.update(shared=skipped*splits*9216, other=skipped*splits*3)
            work.update(barriers=sms, imad=ceildiv(4*stats["exact_lanes"], 32))
            traffic.append(_mem("queue", len(flags)*splits*4, len(flags)*4))
            if phase < 6:
                work.update(shared=2*8192*splits*len(active), reduce=8*len(active))
                traffic += [_mem("hist", len(active)*8192), _out("hist", len(active)*8192)]
            else:
                traffic.append(_out("candidates", len(flags)*512*8))
            # All seven iterations cross a cooperative grid rendezvous, even
            # skipped ID digits. Active histogram passes have a last-split
            # path through three fences, a ticket, a global read and prefix.
            serial = hw["grid_sync"]
            if active and phase < 6:
                batches = ceildiv(len(active)*splits, sms)
                bins, refs, owner, unmerged = selection.exact_prefix(hw)
                work.update(other=8*8*len(active), imad=8*7*len(active))
                stats.update(exact_prefix_owners=len(active),
                             exact_prefix_unique_sectors=bins*len(active),
                             exact_prefix_references=refs*len(active),
                             exact_prefix_critical_cycles=owner,
                             exact_prefix_unmerged_cycles=unmerged)
                serial += batches*(hw["fence"] + hw["counter_latency"] + 3*hw["barrier"])
                serial += (2*hw["fence"] + owner + hw["prefix_latency"]
                           + 2*hw["barrier"] + (7+7)*hw["imad_latency"])
            _emit(out, f"exact_{short}_phase_{phase}", "index", sms, work, traffic,
                  stats=stats, launch=False, serial=serial, **exact, **options)
        work = Counter()
        traffic = []
        _finish(work, traffic, [_visible(w, r) for r in flags], len(flags)*512, flags[0], 384)
        _emit(out, f"exact_{short}_finalize", "index", sms, work, traffic,
              floor=max(selection.radix(hw, 512, 384, finalize=True, visible=_visible(w,r))
                        for r in flags)*ceildiv(len(flags), sms), launch=False, **exact)
    return out


def select_spill(w, hw, deps):
    """P1 selection reads the dedicated producer's dense row-major FP32 spill."""
    _check(w)
    return _index(w, hw, deps, spill=True)


def _footprint(w, indices):
    local, linear, sampled = defaultdict(list), defaultdict(list), defaultdict(float)
    physical = defaultdict(set)
    main = extra = tiles = 0
    stride = ceildiv(w.length//4, 64)*64
    for r in sorted(indices):
        b, j = divmod(r, w.rows)
        end = w.length-w.rows+j+1
        n, window = end//4, min(end, 128)
        k = min(n, 512)
        main += window
        extra += k
        tiles += ceildiv(window, 64) + ceildiv(k, 64)
        local[b].append((end-window, end))
        if w.addresses is not None:
            slots = w.addresses[r]
            if (len(slots) != k or len(set(slots)) != k or
                    any(type(v) is not int or not b*stride <= v < (b+1)*stride for v in slots)):
                raise Unsupported("expected distinct physical winners in the request's KV pool")
            physical[b].update(slots)
        elif w.locality == "linear":
            linear[b].append((n-k, n))
        else:
            # Expected size of union with a new uniform k-subset. Previously
            # visible keys form a subset of the new row's causal prefix.
            sampled[b] += (n-sampled[b])*k/n
    return (main, extra, tiles, sum(map(_union, local.values())),
            sum(map(len, physical.values())) + sum(map(_union, linear.values())) +
            round(sum(sampled.values())))


def _row_traffic(indices, tag, width, write=False, repeats=1):
    # A remap changes enumeration order, not the location of any tensor.
    ranges = []
    for r in sorted(indices):
        if ranges and ranges[-1][1] == r:
            ranges[-1][1] += 1
        else:
            ranges.append([r, r+1])
    return [_mem(tag, (b-a)*width*repeats, (b-a)*width, write, a*width) for a, b in ranges]


def consume(w, hw, first, rows, deps, prefix, mode, *, indices=None, ctas=None):
    """Run the consumer on a contiguous grid, remapped rows or resident CTAs."""
    persistent = mode == "persistent"
    if mode not in ("native", "remap", "persistent"):
        raise Unsupported("unsupported attention schedule")
    if w.panels not in (1, 2) or (not persistent and w.panels != 2):
        raise Unsupported("native dual MG uses exactly two panels")
    if indices is None:
        indices = range(first, first+rows)
    if (rows < 1 or len(indices) != rows or len(set(indices)) != rows or
            min(indices) < 0 or max(indices) >= w.total):
        raise Unsupported("consumer requires distinct rows inside the batch")
    if mode == "native" and tuple(indices) != tuple(range(first, first+rows)):
        raise Unsupported("native consumer requires a contiguous slice")
    if persistent and (not ctas or not ctas <= rows <= w.tile*ctas):
        raise Unsupported("persistent consumer needs the number of resident tiles")
    main, extra, tiles, main_set, extra_set = _footprint(w, indices)
    graph = []

    def matrix(tag, width, **kw):
        return _row_traffic(indices, tag, width, **kw)

    def add(name, category, grid, work, traffic, **kw):
        _emit(graph, prefix+name, category, grid, work, traffic,
              deps=deps, launch=not persistent, **kw)

    if mode == "remap":
        add("row_order", "count_and_map", ceildiv(rows, 128),
            dict(imad=ceildiv(rows*3, 32)), [_out(prefix+"order", rows*4)], threads=128)
    allocation = 36480 + 30728*w.panels
    if persistent:
        allocation = ceildiv(ceildiv(allocation, 128)*128 + 128, 256)*256
    map_opts = (dict(threads=384, regs=168, smem=allocation) if persistent
                else dict(threads=128, regs=34))
    fused = w.design != "B0" and not persistent
    if not fused:
        add("count_ids", "count_and_map", ctas if persistent else rows,
            dict(imad=rows*16, reduce=rows*17, barriers=rows, shared=rows*32),
            matrix("ids", 2048) + matrix("count", 4, write=True),
            **(map_opts if persistent else dict(threads=128, regs=13, smem=16)))
    # B1 obtains the length analytically from the causal prefix. Each row
    # still reads all 512 logical IDs and writes both fixed-width lists.
    traffic = matrix("ids", 2048) + matrix("count", 4, write=fused)
    requests = len({r//w.rows for r in indices})
    for name, count, bound in (("local", main, w.length), ("compressed", extra, w.length//4)):
        traffic += [_mem(name+"_pages", count*4, requests*ceildiv(bound, 64)*4)]
    traffic += matrix("mapped", 640*4, write=True) + matrix("lens", 4, write=True)
    if mode == "remap":
        traffic.append(_mem(prefix+"order", rows*4))
    add("fused_map" if fused else "map_batch", "count_and_map", ctas if persistent else rows,
        dict(imad=rows*(6*20 + 4 + 3*int(fused)), other=rows*40), traffic, **map_opts)

    # Dual MG repeats each valid gather for two 32-head passes. Native XV
    # rereads the 128 rotary bytes. The persistent CTA retains them locally.
    panels = 2*tiles
    traffic = matrix("query", 65536) + matrix("out", 65536, write=True)
    traffic += matrix("lse", 256, write=True) + [_mem("sinks", rows*256, 256)]
    traffic += matrix("count", 4, repeats=2) + matrix("lens", 4, repeats=2)
    traffic += [_mem("mapped", (main+extra)*4*4, (main+extra)*4, offset=first*2560)]
    for tag, entries, unique in (("local_cache", main, main_set),
                                 ("compressed_cache", extra, extra_set)):
        if tag == "compressed_cache" and w.addresses is not None:
            traffic.append(PhysicalGather(w.addresses, tuple(indices), persistent,
                                          extra, extra_set, w.tile, w.rows))
        else:
            traffic += [_mem(tag, entries*2*(584 if persistent else 712), unique*584)]
    if mode == "remap":
        traffic += [_mem(prefix+"order", rows*8, rows*4)]
    qk = panels*32*64*512//2048
    xv_rope = panels*32*64*64//2048
    xv_fp8 = panels*32*64*448//4096
    padding = panels*64 - 2*(main+extra)
    if padding and not persistent:
        traffic.append(_mem("attention_zero", padding*712, 584))
    work, floor, phase_stats = native_h64(hw, rows, panels,
                                          persistent_depth=w.panels if persistent else 0,
                                          persistent_ctas=ctas if persistent else None)
    add("attention", "attention", ctas if persistent else 2*rows, work, traffic,
        threads=384, regs=168, smem=allocation, depth=w.panels,
        floor=floor, stats=dict(**phase_stats, attention_rows=rows, attention_panels=panels,
                   local_entries=main, compressed_entries=extra,
                   unique_compressed=extra_set, qk_bf16=qk, pv_bf16=xv_rope, pv_fp8=xv_fp8,
                   address_rows=rows if w.addresses is not None else 0))
    return graph


def build(w, hw):
    """Construct the stock B0 or fused-count B1 grid DAG."""
    if w.design not in ("B0", "B1") or w.mode != "native":
        raise Unsupported("software requires B0 or B1 and native scheduling")
    graph = prepare(w, hw)
    if w.total <= 64:
        raise Unsupported("native split-K decode at <=64 total queries is outside the prefill model")
    graph.extend(_index(w, hw, (graph[-1].name,)))
    graph.extend(consume(w, hw, 0, w.total, (graph[-1].name,), "", "native"))
    return graph
