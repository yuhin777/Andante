"""Slow cycle reference for the Andante Key path. No imports from the predictor."""


def cycles(rows, slots, visible, credits, latency, selector=1664, *, cold=None, streaming=True):
    """Run one cycle at a time with explicit sector receipts and pipeline events."""
    first_blocks = {
        4: (1, 9, 17, 25), 5: (1, 20, 7, 26, 13), 6: (1, 17, 6, 22, 11, 27),
        7: (1, 10, 19, 28, 5, 14, 23), 8: (4, 32, 8, 28, 12, 24, 16, 20),
    }
    frame = 64 * rows
    nkeys = max(visible, default=0)
    groups = (nkeys + 15) // 16
    start = min(groups, slots)
    stats = dict(admissions=[], peak_fifo=0, peak_pending=0, requests=0, writes=0,
                 groups=groups, misses=0, first_misses=0, grants=0, results=0, ranks=0,
                 first_grant=0, last_result=0, regular=0, finals=0, cycles=0)
    receipts, requests, pending, fifo = {}, [], {}, []
    stage_reads, grants, results, ranks = {}, {}, {}, {}
    stores = set()
    retry = False
    t = issued = staged = complete = drain = busy = 0
    if groups:
        longest_delay = max(latency, cold or 0) if isinstance(latency, int) else max(latency)
        watchdog = groups * (4 * frame + 34 * (longest_delay + 20)) + 2 * frame
        while True:
            if t > watchdog:
                raise RuntimeError("independent reader failed to drain")
            if t % frame == 0:
                if complete >= start and staged < groups:
                    if staged in receipts and not receipts[staged]:
                        retry = False
                        stats["admissions"].append(t)
                        for line in range(9):
                            stage_reads[t + 22 + 16 * line] = line
                        for row in range(rows):
                            s = t + frame + 64 * row
                            for part in range(4):
                                for grant in range(4):
                                    e = s + 8 * part + 16 * grant
                                    grants[e] = grants.get(e, 0) + 1
                            if row < len(visible) and visible[row] > 16 * staged:
                                ranks[s + 144] = row, staged
                        drain = t + frame * 2 + 80
                    else:
                        stats["misses"] += 1
                        stats["first_misses"] += int(not retry)
                        retry = True
                if issued < groups and issued - staged < slots:
                    count = min(16, nkeys - 16 * issued)
                    fields = list(range(count * 2)) + list(range(32, 32 + (count + 7) // 8))
                    receipts[issued] = set(fields)
                    requests.extend((issued, field) for field in fields)
                    issued += 1
            read = stage_reads.pop(t, None)
            if read == 8:
                del receipts[staged]
                staged += 1
            if t in grants:
                if not stats["grants"]:
                    stats["first_grant"] = t
                results[t + 25] = grants.pop(t)
                stats["grants"] += results[t + 25]
            if t in results:
                stats["results"] += results.pop(t)
                stats["last_result"] = t
            write = ranks.pop(t, None)
            if write is not None:
                row, group = write
                stats["ranks"] += 1
                if not streaming:
                    stores.update((t + 4, t + 5))
                else:
                    if 16 * (group + 1) >= visible[row]:
                        stats["finals"] += 1
                    elif (group + 1 - first_blocks[rows][row]) % 32 == 0:
                        if t < busy:
                            raise RuntimeError("rank spare exhausted")
                        stats["regular"] += 1
                        busy = t + selector
            allowed = len(pending) < credits
            if fifo and t % 16 in (0, 6, 8) and read is None and write is None:
                group, field = fifo.pop(0)
                receipts[group].remove(field)
                stats["writes"] += 1
                if not receipts[group]:
                    complete += 1
            elif pending and len(fifo) < 8:
                due, token = min(pending)
                if due <= t:
                    fifo.append(pending.pop((due, token)))
                    stats["peak_fifo"] = max(len(fifo), stats["peak_fifo"])
            if requests and allowed and t not in stores:
                token = stats["requests"]
                job = requests.pop(0)
                if isinstance(latency, int):
                    delay = (cold or latency) if job[0] < start else latency
                else:
                    delay = latency[token]
                pending[t + delay, token] = job
                stats["requests"] += 1
                stats["peak_pending"] = max(len(pending), stats["peak_pending"])
            if staged == groups and t == drain:
                if requests or fifo or pending or receipts or grants or results or ranks:
                    raise RuntimeError("unretired data at final drain")
                stats["cycles"] = max(t, busy) + stats["finals"] * selector
                break
            t += 1
    stats["admissions"] = tuple(stats["admissions"])
    return stats
