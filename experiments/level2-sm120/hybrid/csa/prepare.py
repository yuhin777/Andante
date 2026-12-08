"""Export CSA software and joint inputs without instruction logs or native graph times."""

import argparse
from pathlib import Path

from replay import CONFIG, E4, LOOP, read
import controls
import replay
import software
from model.hybrid import Hardware, request


def software_request(archive, card):
    traces, paired, _ = software.components(archive / E4, archive / LOOP)
    frozen = {k: {field: control[field] for field in ("paired_delta_ms", "optimized_ms")}
              for k, control in paired.items()}
    return request("csa", Hardware.load("rtx5090"), dict(card=card, frozen=frozen),
                   dict(study=read(CONFIG), traces=traces))


def joint_request(archive, card, cfg, matrix):
    """Compose frozen inputs without reading paper validation or sensitivity records."""
    job = software_request(archive, card)
    job["calibration"].update(
        sustained_gbs=replay.sustained_gbs(archive, cfg),
        consumer_ms={k: replay.inputs(archive, int(k))[2] for k in matrix},
        selection={str(k): controls.selection(archive, k)[0] for k in (128, 512)})
    job["inputs"]["schedules"] = {k: {name: cases[name] for name in ("P2", "P3")}
                                 for k, cases in matrix.items()}
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path, help="Include the P2 and P3 schedules from replay.py")
    args = parser.parse_args()
    card = read(args.archive / E4 / "calibration.json")
    if args.runs:
        cfg = replay.config()
        replay.receipts(args.archive, args.runs, cfg)
        matrix = {str(k): {n: read(args.runs / f"h{k}-{n}.json") for n in ("P2", "P3")}
                  for k in cfg["workload"]["contexts_k"]}
        job = joint_request(args.archive, card, cfg, matrix)
    else:
        job = software_request(args.archive, card)
    software.e4.save(args.output, job)


if __name__ == "__main__":
    main()
