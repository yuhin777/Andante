"""Publish the study's own paragraphs, tables and SVG plots as one offline report."""

from html import escape
import re

CAPTIONS = {
    "headline": "Full operator results",
    "functional": "Coverage of the paper inputs",
    "validation": "Latency gates across all three contexts",
    "errors": "Stage errors and exposed index service",
    "cancellation": "Stage cancellation and bottleneck agreement",
    "scaling": "Adjacent context ratios",
    "transfer": "Independent post-preparation transfer",
    "operator": "Calibrated and raw intervals",
    "native": "Board measurements and external reference",
    "service": "Shared work and independent persistent control",
    "arms": "Software and hardware arms",
    "effects": "Incremental latency savings",
    "materialization": "Cost of exposing the score stream",
    "software_grouping": "Independent software grouping controls",
    "waves": "Calibrated wave budgets and independent floor",
    "pressure": "Compute demand, queue occupancy and backpressure",
    "memory": "Sector reuse and merging",
    "traffic": "Off-chip traffic in the joint and isolated replays",
    "native_pressure": "Paired one-panel pressure experiments",
    "corun": "Warp interference on the unmodified GPU",
    "calibration": "Alternative software references",
    "symmetric": "Symmetric consumer calibration",
    "service_stress": "Fixed-trajectory service and contention transfers",
    "full_perturbations": "Full replays under resource changes",
    "prefixes": "Locality and latency controls at the first mixed wave",
    "break_even": "Parity thresholds and mixed-wave transitions",
}

STYLE = """
*{box-sizing:border-box}body{background:#f4f6f8;color:#18283b;margin:0;
font:16px/1.58 -apple-system,BlinkMacSystemFont,Arial,sans-serif}
main{max-width:1180px;margin:auto;background:white;padding:3.8vw 5vw 6vw}
header{font-size:12px;letter-spacing:.18em;color:#047668;font-weight:700}
h1{font-size:clamp(29px,4.2vw,50px);line-height:1.1;letter-spacing:-.035em;max-width:950px;margin:.45em 0}
h2{font-size:29px;letter-spacing:-.02em;line-height:1.18;border-top:3px solid #047668;
padding-top:18px;margin:46px 0 24px;scroll-margin-top:64px}
h3{font-size:18px;margin:30px 0 8px}strong{color:#153863}
p{max-width:91ch;margin:14px 0 22px}code{font-size:13px;overflow-wrap:anywhere;color:#455972}
nav{background:#eaf2f2;display:flex;flex-wrap:wrap;gap:7px 20px;padding:12px 15px;margin-top:24px}
nav a{color:#034f44;text-decoration:none;font-weight:600;font-size:14px}
nav a:hover{text-decoration:underline}
div{overflow:auto;margin-bottom:20px}table{width:100%;border-collapse:collapse;
font-size:13px;line-height:1.4;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #dce2e7;padding:8px 9px}
td{white-space:nowrap}th{background:#253e57;color:white;vertical-align:bottom}
tr:nth-child(even){background:#f3f6f9}tr:hover{background:#e2f1ee}
td:first-child,th:first-child{text-align:left}figure{margin:28px 0}
svg{display:block;max-width:100%;height:auto}
@media print{@page{size:A4 landscape;margin:12mm}body{background:white;font-size:11pt}
main{max-width:none;padding:0}nav{display:none}h2{break-before:page}h2:first-of-type{break-before:auto}
h3{break-after:avoid}tr,figure{break-inside:avoid}div{overflow:visible}td,th{font-size:8pt;padding:3pt}
th{color:#18283b;background:white;border-top:1px solid #253e57}}
"""


def render(directory, blocks):
    title = escape(blocks[0].removeprefix("# "))
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             f'<title>{title}</title><style>{STYLE}</style><main>',
             '<header>ANDANTE &nbsp; / &nbsp; SM120 ARCHITECTURE STUDY</header>', f'<h1>{title}</h1>']
    toc = ["Findings", "E4 validation", "E5 latency", "E6 attribution", "E7 resources", "E8 sensitivity"]
    section = 0
    for block in blocks[1:]:
        if block.startswith("## "):
            if not section:
                parts.append("<nav>"+"".join(f'<a href="#s{i}">{n}</a>' for i, n in enumerate(toc))+"</nav>")
            parts.append(f'<h2 id="s{section}">{escape(block[3:])}</h2>')
            section += 1
        elif block.startswith("### "):
            heading, body = block.split("\n\n", 1)
            rows = [line.strip("| ").split(" | ") for line in body.splitlines()]
            parts.append(f'<h3>{escape(heading[4:])}</h3><div><table><thead><tr>')
            parts.extend(f"<th>{escape(t)}</th>" for t in rows[0])
            parts.append("</tr></thead><tbody>")
            for row in rows[2:]:
                parts.append("<tr>"+"".join(f"<td>{escape(t)}</td>" for t in row)+"</tr>")
            parts.append("</tbody></table></div>")
        elif block.startswith("!["):
            figure = re.fullmatch(r"!\[.*\]\((latency|sensitivity)\.svg\)", block)
            parts.extend(["<figure>", (directory / (figure[1] + ".svg")).read_text(), "</figure>"])
        else:
            content = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(block))
            content = re.sub(r"`([^`]+)`", r"<code>\1</code>", content)
            parts.append(f"<p>{content}</p>")
    if section != len(toc):
        raise ValueError("Incomplete paper report")
    (directory / "REPORT.html").write_text("\n".join([*parts, "</main></html>"])+"\n")
