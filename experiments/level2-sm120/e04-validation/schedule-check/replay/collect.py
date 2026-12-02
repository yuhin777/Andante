"""Pack a completed row, mixed, or tiny probe with its schedule and dynamic counts."""
import argparse
import hashlib
import io
import tarfile
from pathlib import Path


def collect(bundle, label, directory):
    def add(path, name):
        bundle.add(path, arcname=f"{label}/{name}", recursive=False)

    def put(name, content):
        data = content.encode()
        info = tarfile.TarInfo(f"{label}/{name}")
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))

    mixed = (directory / "15.log").exists()
    log = "15.log" if mixed else "simulation.log"
    for name in (log, "gpgpusim.config", "sass_primary_hints.rules", "config_ampere_islip.icnt",
                 "runtime.txt", "gpgpu_inst_stats.txt"):
        add(directory / name, name)
    for name in ("capture-check.json", "simulation.exit"):
        if (directory / name).exists():
            add(directory / name, name)
    schedule, = directory.glob("sass_ptxline/ptx_sched*.txt")
    add(schedule, "schedule.txt")
    runtime = next(line.split()[2] for line in (directory / "runtime.txt").read_text().splitlines()
                   if "libcudart.so" in line and " => " in line)
    if (directory / "attention_row").exists():
        binary = directory / "attention_row"
    elif mixed:
        binary = directory.parent / "mix"
    else:
        binary = Path((directory / "identity.sha256").read_text().splitlines()[0].split(maxsplit=1)[1])
    paths = [binary, Path(runtime)] + [directory / name for name in (
        "gpgpusim.config", "sass_primary_hints.rules", "config_ampere_islip.icnt")]
    hashes = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.resolve()}" for path in paths]
    for original in ("identity.sha256", "binary.sha256"):
        if (directory / original).exists():
            recorded = (directory / original).read_text().splitlines()
            assert [line.split()[0] for line in recorded[:2]] == [line.split()[0] for line in hashes[:2]]
    put("identity.sha256", "\n".join(hashes) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directories", nargs="+", help="label=/path/to/completed/run")
    args = parser.parse_args()
    with tarfile.open(args.archive, "x:gz") as output:
        for argument in args.directories:
            label, path = argument.split("=", 1)
            directory = Path(path)
            if (directory / "bw0-4").is_dir():
                for case in sorted(directory.glob("bw*-*")):
                    collect(output, f"{label}/{case.name}", case)
            else:
                collect(output, label, directory)
