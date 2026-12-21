"""Plot measured Native Serial over frozen V7 Async. Leave incomplete triples open."""

import argparse
import math
from pathlib import Path

from matplotlib.lines import Line2D

from measured_sweep import (BATCHES, MODELS, OFFSETS, SHAPES, SIZES, coverage, keyed, origin, require)
from plot_sweep import GRAY, INK, LENGTHS, PdfPages, mpl, plt

MARKERS = (("anchor", "o", 7.5, "Four-policy anchor"),
           ("supplemental", "o", 6.0, "Serial supplement"),
           ("heldout", "D", 5.8, "Includes held-out run"))
GAPS = (("oom", "O"), ("not_run", "N"), ("missing", "U"))


def load(path):
    shapes = {(p, n, b) for p, n in SHAPES for b in SIZES}
    table = keyed(path, shapes, lambda r: (r["profile"], int(r["length"]), int(r["batch"])))
    for (p, n, b), row in table.items():
        sources = [origin(p, n, o, b) for o in OFFSETS]
        status = [row[f"status_{o}"] for o in OFFSETS]
        counts = coverage(status, sources)
        full = counts["measured_offsets"] == 3
        anchor = sources[0] == "anchor"
        require(row["model"] == MODELS[p] and row["scenario"] == "nominal"
                and row["native_arm"] == "serial" and row["async_source"] == "V7 model"
                and int(row["rows_per_request"]) == 1024 and int(row["offsets"]) == 3
                and int(row["anchor_batch"]) == BATCHES[n]
                and all(row[k] == str(v) for k, v in counts.items())
                and row["native_source"] == ("measured" if full else "unavailable")
                and row["native_status"] == ("measured" if full else "incomplete")
                and all(s == "measured" or src == "supplemental" for s, src in zip(status, sources))
                and row["best_native_source"] == ("measured" if anchor else "unavailable")
                and bool(row["best_native_over_async"]) == anchor,
                f"Inconsistent coverage or source for {p} {n} B={b}")
        fields = ("native_median_us", "native_over_serial", "native_over_async", "ratio_min", "ratio_max")
        if full:
            require(all(math.isfinite(float(row[k])) and float(row[k]) > 0 for k in fields)
                    and float(row["ratio_min"]) <= float(row["native_over_async"]) <= float(row["ratio_max"]),
                    f"Invalid ratio for {p} {n} B={b}")
        else:
            require(all(row[k] == "" for k in fields), f"Unexpected estimate in gap {p} {n} B={b}")
    return table


def gap_text(row):
    codes = "".join(c for status, c in GAPS if int(row[status + "_offsets"]))
    return f"{row['measured_offsets']}/3 {codes}" if codes else ""


def draw_gaps(fig, name, table, gaps):
    """Align the counts and failure codes with the same B columns as the plot."""
    strip = fig.add_axes([.105, .18, .865, .033 * len(gaps)], frameon=False)
    strip.set(xlim=(.76, 16.24), ylim=(len(gaps) - .5, -.5))
    strip.set_axis_off()
    for i, n in enumerate(gaps):
        label, color = LENGTHS[n]
        strip.text(.53, i, label, color=color, fontsize=9, ha="right", va="center")
        for b in SIZES:
            text = gap_text(table[name, n, b])
            if text:
                strip.text(b, i, text, color=color, fontsize=8.1, ha="center", va="center")
    fig.text(.035, .151, "Gaps show completed offsets.   O = out of memory     "
             "N = skipped after OOM     U = missing", fontsize=9.4, color=GRAY, va="center")


def figure(name, table):
    fig = plt.figure(figsize=(10., 6.), facecolor="white")
    gaps = [n for n in LENGTHS if any(gap_text(table[name, n, b]) for b in SIZES)]
    shift = .048 + .033 * len(gaps) if gaps else 0.
    ax = fig.add_axes([.105, .242 + shift, .865, .580 - shift])
    fig.text(.035, .934, MODELS[name], fontsize=18, weight="bold", color=INK, va="center")
    fig.text(.975, .934, "SM120   /   Nominal memory", fontsize=11, color=GRAY,
             ha="right", va="center")
    lines = [Line2D([], [], lw=2.7, color=c, label=label) for label, c in LENGTHS.values()]
    fig.legend(handles=lines, ncol=4, loc="center", bbox_to_anchor=(.536, .876),
               handlelength=2, columnspacing=2.3, frameon=False, fontsize=11, labelcolor=INK)
    data = [float(r["native_over_async"]) for (p, _, _), r in table.items()
            if p == name and r["native_over_async"]]
    lower = math.floor(min(.95, min(data) - .045) * 10) / 10
    upper = math.ceil(max(1.05, max(data) + .05) * 10) / 10
    ax.set(xlim=(.76, 16.24), ylim=(lower, upper), xticks=list(SIZES))
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(.1 if upper - lower < .95 else .2))
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
    ax.set_xlabel("Batch Size", color=INK, fontsize=12, labelpad=7)
    ax.set_ylabel("Native Serial / Andante Async (×)", color=INK, fontsize=12, labelpad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9baab4")
    ax.tick_params(axis="both", labelsize=10.5, colors=GRAY, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe5e9", lw=.8)
    ax.axhline(1, lw=1.25, color="#718390", zorder=1)
    used = set()
    for n, (_, c) in LENGTHS.items():
        rows = [table[name, n, b] for b in SIZES]
        y = [float(r["native_over_async"] or "nan") for r in rows]
        ax.plot(SIZES, y, lw=2.2, color=c)
        for source, marker, size, _ in MARKERS:
            xs = [b for b, r in zip(SIZES, rows, strict=True) if r["native_over_async"]
                  and (source == r["native_origin"] or source == "heldout" and int(r["heldout_offsets"]))]
            if xs:
                used.add(source)
                ax.scatter(xs, [y[b-1] for b in xs], marker=marker, s=size**2, linewidths=1.5,
                           edgecolors=c, facecolors=c if source == "anchor" else "white", zorder=4)
    if gaps:
        draw_gaps(fig, name, table, gaps)
    markers = [Line2D([], [], color=GRAY, lw=0, marker=marker, ms=size, mew=1.4, label=label,
                      mfc=GRAY if source == "anchor" else "white")
               for source, marker, size, label in MARKERS if source in used]
    fig.text(.035, .104, "Native Serial on RTX 5090", fontsize=10.5, weight="bold", va="center", color=INK)
    fig.legend(handles=markers, ncol=len(markers), loc="center left", bbox_to_anchor=(.314, .104),
               handlelength=1.3, columnspacing=1.4, frameon=False, fontsize=10.1, labelcolor=INK)
    fig.text(.035, .043, "Andante Async uses the V7 finite-batch model. "
             "Each point is the median of three paired ratios.", color=GRAY, va="center", fontsize=10.1)
    return fig


def render(summary, output):
    table = load(summary)
    output.mkdir(parents=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "andante-sm120-measured", "axes.unicode_minus": False}), \
            PdfPages(output / "sm120-batch-sweep.pdf",
                     metadata={"Title": "SM120 measured Native Serial / V7 Async", "CreationDate": None}) as pdf:
        for p in MODELS:
            fig = figure(p, table)
            title = f"{MODELS[p]} · Measured Native Serial / Andante Async · V7"
            fig.savefig(output / f"{p}.pdf", metadata={"Title": title, "CreationDate": None})
            fig.savefig(output / f"{p}.svg", metadata={"Title": title, "Date": None})
            fig.savefig(output / f"{p}.png", dpi=210, metadata={"Title": title})
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path, help="New chart directory")
    args = parser.parse_args()
    render(args.summary, args.output)
