"""Enumerate H64, Top-512 CSA work for FlashInfer 4f3c43c on SM120.

The sources are experimental/sm120_dsa_indexer/{_api.py,csrc/binding.cu,
csrc/sm120_dsa_indexer.cuh}. A lane is one scored (query, compressed Key)
pair, before masking. The initial scan includes work on the resident route.
"""

from collections.abc import Mapping


TILE = 128
CLASS_KEYS = 16384
CLASS_COUNT = 3
CHUNK_ROWS = 4096


def _ceil(n, d):
    return (n + d - 1) // d


def _sample_tiles(tiles):
    # sample_count: _target(512) = 1024, kSampleRank = 64.
    coverage = min(32, max(8, tiles // 8))
    return min(tiles, 64, max(coverage, _ceil(64 * tiles, 1024)))


def dispatch(batch: int, rows: int, length: int, *,
             fallback_passes: Mapping[int, int] | None = None,
             pdl: bool = True, sms: int = 170) -> dict:
    """Count indexer work and ordered grids for equal-sized cached requests.

    Each request appends rows queries to reach length raw tokens. Fallback
    keys are zero-based batch-global query indices. Use four passes for three
    score digits and collection, seven if the tie requires three ID digits.
    Absent entries assume no fallback. Shape alone cannot predict this list.

    PDL permits early launch. Each grid waits on the preceding grid before
    touching its results. Grid counts do not predict exposed launch latency.
    """
    if any(type(n) is not int or n <= 0 for n in (batch, rows, length, sms)):
        raise ValueError("batch, rows, length and sms must be positive integers")
    if length <= rows or length % 4 or rows % 4:
        raise ValueError("cached and appended tokens must be positive multiples of four")
    if type(pdl) is not bool:
        raise ValueError("pdl must be a boolean")
    total = batch * rows
    keys = length // 4
    if max(total, batch * keys) >= 2**31:
        raise ValueError("cumulative query and Key offsets must fit signed int32")
    fallback = {} if fallback_passes is None else fallback_passes
    for row, passes in fallback.items():
        if type(row) is not int or not 0 <= row < total:
            raise ValueError("fallback row outside the batch")
        if type(passes) is not int or passes not in (4, 7):
            raise ValueError("EXACT requires four or seven passes per listed row")

    # _routes uses the upper bound per request. With explicit causal offsets
    # every class through that bound launches once, even if its mask is empty.
    classes = min(CLASS_COUNT, _ceil(keys, CLASS_KEYS))
    long = keys > CLASS_COUNT * CLASS_KEYS
    resident_lanes = [0] * classes
    launches = []

    def launch(stage, ctas, cooperative=False, **fields):
        launches.append(dict(stage=stage, ctas=ctas, cooperative=cooperative, **fields))

    launch("rows", _ceil(total, 256))
    for i in range(classes):
        launch("resident", min(total // 2, sms), class_index=i, slots=4 if i == 0 else 2)

    chunks = []
    step = CHUNK_ROWS if long else total
    for first in range(0, total, step):
        n = min(step, total - first)
        visible = scanned = sampled = repeated = repeated_visible = flagged = 0
        for row in range(first, first + n, 2):
            # rows_row and unit_tiles: two queries share the union of their
            # ranges. TMA aligns the absolute start, including prior requests.
            request, local = divmod(row, rows)
            head = request * keys % TILE
            lo = (length - rows + local + 1) // 4
            hi = (length - rows + local + 2) // 4
            visible += lo + hi
            tiles = _ceil(head + hi, TILE)
            lanes = 2 * TILE * tiles
            scanned += lanes
            if hi <= CLASS_COUNT * CLASS_KEYS:
                resident_lanes[(hi - 1) // CLASS_KEYS] += lanes
                if row in fallback or row + 1 in fallback:
                    raise ValueError("resident blocks cannot enter EXACT")
                continue
            sampled += 2 * TILE * _sample_tiles(tiles)
            # EXACT recomputes just the listed row of a pair.
            for index, count in ((row, lo), (row + 1, hi)):
                if index in fallback:
                    passes = fallback[index]
                    flagged += 1
                    repeated_visible += passes * count
                    repeated += passes * TILE * _ceil(head + count, TILE)

        chunks.append(dict(first_row=first, rows=n, useful_scores=visible,
                           scan_tile_lanes=scanned, sample_tile_lanes=sampled,
                           rescan_tile_lanes=repeated, rescan_visible_scores=repeated_visible,
                           fallback_rows=flagged))
        if long:
            # binding.cu scan_chunk. Small grids fuse threshold and selection
            # behind grid barriers. SCAN and EXACT always launch one CTA per SM.
            fused = n <= sms
            blocks = n // 2
            unit_tiles = 4 if blocks * 16 >= 2 * sms else 1
            launch("sample", min(sms, blocks * (64 // unit_tiles)), fused, first_row=first)
            if not fused:
                launch("tau", n + 1, first_row=first)
            launch("scan", sms, fused, first_row=first)
            if not fused:
                launch("finalize", n, first_row=first)
            launch("exact", sms, True, first_row=first)

    return dict(route="long" if long else "resident", resident_classes=classes,
                resident_tile_lanes=resident_lanes, pdl=pdl, launches=launches,
                launched_ctas=sum(grid["ctas"] for grid in launches), chunks=chunks,
                visible_scores=sum(c["useful_scores"] for c in chunks),
                scan_tile_lanes=sum(c["scan_tile_lanes"] for c in chunks),
                sample_tile_lanes=sum(c["sample_tile_lanes"] for c in chunks),
                rescan_tile_lanes=sum(c["rescan_tile_lanes"] for c in chunks),
                rescan_visible_scores=sum(c["rescan_visible_scores"] for c in chunks),
                fallback_rows=len(fallback))
