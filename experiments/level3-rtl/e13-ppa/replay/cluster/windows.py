"""Derive half-open sample windows from a continuous ACT-B cluster capture."""

import json
from pathlib import Path
import re

# ACT-B format 1 records four reset samples before the host tick counter starts.
RESET = 4
WORDS = 4096
ARMS = {
    "U": ("native", "resident", ["nativeA", "nativeB"]),
    "O": ("andante", "mixed", ["scanA", "mixed", "attendB"]),
}
JOIN = (
    "start done status_end preload_bytes read_bytes write_bytes ar_denied aw_denied "
    "w_denied r_pending b_pending tma0 tma1 l1r0 l1r1 l1w0 l1w1 idx0 idx1 fold0 fold1 "
    "l2_write l2_hit l2_alloc l2_join l2_install l2_fill l2_read_full l2_write_full"
).split()
MARKS = ["host", "clear", "preload", "preload", "run", "done"]


def require(ok, detail):
    if not ok:
        raise ValueError(f"Invalid ACT-B capture ({detail})")


def _launch(label, rows, join, ledger):
    for row, tag in zip(rows, MARKS, strict=True):
        require(row[0] == tag and row[3] == label, f"{label} expected {tag}")
        require(int(row[1]) == int(row[2]) + RESET, f"{label} {tag} sample offset")
    require(rows[2][4:] == ["0"] and rows[3][4:] == [str(WORDS - 1)], f"{label} IRAM range")
    start, clear, first, last, run, done = (int(r[2]) for r in rows)
    data = dict(zip(JOIN, map(int, join[2:]), strict=True))
    require(data == ledger["joins"][label] and min(data.values()) >= 0, f"{label} host JOIN")
    status = data["status_end"]
    require((start, done) == (data["start"], data["done"]), f"{label} host bounds")
    require(0 < start < clear < first < last < run < done < status, f"{label} event order")
    require(last - first + 1 >= WORDS and data["preload_bytes"] == 8 * WORDS, f"{label} preload")
    # Admission counters label rising edges, one beyond their pre-edge sample.
    window = ledger["windows"][label]
    expected = dict(start=start, launch_edge=clear + 1, first_run=run + 1,
                    last_run=done, done=done, status=status, samples=status - start)
    require(expected.items() <= window.items(), f"{label} admission window")
    require(data["l2_alloc"] == data["l2_fill"] == data["l2_install"]
            and data["read_bytes"] == 64 * data["l2_alloc"]
            and data["write_bytes"] == 64 * data["l2_write"], f"{label} L2 accounting")
    return dict(label=label, start=start, clear=clear, first_preload=first,
                last_preload=last, run=run, done=done, status_end=status,
                steps=status - start, preload_bytes=data["preload_bytes"],
                pre_execution=run - start, execution=done - run, status_ticks=status - done)


def definition(capture: Path) -> dict:
    """Read validated ACT-B evidence. Launches use host ticks, bounds use pre-edge samples."""
    ledger = json.loads((capture / "ledger.json").read_text())
    meta = json.loads((capture / "result.json").read_text())
    reference = json.loads((capture / "reference.json").read_text())
    arm = ledger["arm"]
    require(arm in ARMS and meta["arm"] == reference["arm"] == arm and meta["run"] == "full",
            "arm or run")
    control = {k: reference[k] for k in ("active_revision", "input", "service")}
    require(re.fullmatch("[0-9a-f]{40}", control["active_revision"])
            and all(re.fullmatch("[0-9a-f]{64}", control[k]) for k in ("input", "service")),
            "revision, input or service identity")
    name, mode, labels = ARMS[arm]
    count = len(labels)
    ticks = ledger["ticks"]
    samples = ticks + RESET
    require((ledger["core_ps"], ledger["slot_ps"], ledger["bytes_per_slot"]) == (3333, 5000, 64),
            "service configuration")
    require(meta["measurement_edges"] == ledger["measurement_edges"] == [RESET, samples]
            and meta["cycles"] == samples and meta["ticks"] == ticks, "measurement bounds")
    require(meta["launches"] == count and meta["preload"] == count * WORDS, "launch totals")
    require(meta["qualified_bits"] > 0 and re.fullmatch("[0-9a-f]{64}", meta["sha256"]),
            "trace metadata")
    lines = (capture / "host.log").read_text().splitlines()
    require([s for s in lines if s.startswith("SERVICE ")] ==
            [f"SERVICE {mode} core_ps=3333 slot_ps=5000 deadline_ticks=80000000"], "host service")
    require([s.split()[1:3] for s in lines if s.startswith("TOTAL ")] == [[mode, str(ticks)]],
            "host total")
    joins = [s.split() for s in lines if s.startswith("JOIN ")]
    require([r[1] for r in joins] == labels and set(ledger["joins"]) == set(labels), "launches")
    marks = [s.split() for s in (capture / "markers.tsv").read_text().splitlines() if s.strip()]
    require(marks and marks[0] == ["format", "1", arm, "full", "3333", "5000", "80000000",
                                  "975", "4214"], "marker header")
    require(marks[-1] == ["end", *map(str, (samples, ticks, count, count * WORDS))], "marker end")
    require(all(r[0] not in ("format", "end") for r in marks[1:-1]), "multiple captures")
    rows = [r for r in marks if r[0] in MARKS]
    n = len(MARKS)
    require(len(rows) == count * n and all(len(r) >= 4 for r in rows), "launch markers")
    launches = [_launch(label, rows[i * n:(i + 1) * n], joins[i], ledger)
                for i, label in enumerate(labels)]
    require([x["status_end"] for x in launches] ==
            [x["start"] for x in launches[1:]] + [ticks], "non-contiguous status intervals")
    # Native requests each span one launch. Mixed completes A and starts B.
    for request, tag, first, last in zip(ledger["requests"], "AB", launches[:2],
                                        launches[-2:], strict=True):
        expected = dict(request=tag, host_start=first["start"], main_start=last["start"],
                        done=last["done"], completion=last["status_end"])
        require(expected.items() <= request.items(), f"request {tag} boundaries")
    reads = sum(j["l2_alloc"] for j in ledger["joins"].values())
    writes = sum(j["l2_write"] for j in ledger["joins"].values())
    require(meta["ar"] == meta["r"] == reads and meta["aw"] == meta["w"] == meta["b"] == writes,
            "outstanding AXI transactions or L2 count mismatch")
    stage = launches[1]
    return dict(arm=name, control=control, label=stage["label"], reset_samples=RESET, samples=samples,
                begin=RESET, end=samples, first=RESET + stage["start"],
                limit=RESET + stage["status_end"], launches=launches,
                steps=stage["steps"], total_steps=ticks, qualified_bits=meta["qualified_bits"],
                trace_sha256=meta["sha256"])


def check_banks(capture: Path, events: Path, window: str):
    """Check the selected banks.tsv against the launch counters verified by definition()."""
    ledger = json.loads((capture / "ledger.json").read_text())
    labels = ARMS[ledger["arm"]][2]
    require(window in ("pair", "stage"), "unknown bank window")
    selected = labels if window == "pair" else labels[1:2]
    joins = [ledger["joins"][label] for label in selected]
    rows = [s.split() for s in events.read_text().splitlines() if s.strip()]
    iram = [list(map(int, r[1:])) for r in rows if r[0] == "iram"]
    words = sum(j["preload_bytes"] for j in joins) // 8
    require(len(iram) == 2 and all(r[1:] == [words, words * 64, 0] for r in iram),
            f"{window} IRAM writes")
    tags = [list(map(int, r[1:])) for r in rows if r[0] == "l2tag"]
    reads = sum(j[k] for j in joins for k in ("l2_alloc", "l2_hit", "l2_join", "l2_write"))
    writes = sum(j["l2_install"] for j in joins)
    require(tags == [[reads, writes, 49 * writes, 0]], f"{window} L2 tag accounting")
