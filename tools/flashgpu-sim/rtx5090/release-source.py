"""Extract the pinned FlashGPU-Sim source from the MICRO 2026 artifact."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile


URL = "https://zenodo.org/api/records/21537301/files/FlashGPU-sim-AE.zip/content"
SIZE = 5970697942
START = 5965221737  # First simulator member. The ZIP64 directory follows the simulator.
SHA256 = "8c21a605ec5c4ca2f1e61ab864383c16c18ce8d82cb66983b9cb0efb6f0f7bc1"
PREFIX = "MICRO2026_AE/FlashGPU_sim/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--archive", type=Path, help="Previously downloaded full Zenodo ZIP")
    args = parser.parse_args()
    if args.archive:
        with args.archive.open("rb") as archive:
            archive.seek(0, 2)
            if archive.tell() != SIZE:
                parser.error("Unexpected artifact size")
            archive.seek(START)
            tail = archive.read()
    else:
        tail = subprocess.check_output([
            "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
            "--max-filesize", str(SIZE - START), "--range", f"{START}-{SIZE - 1}", URL,
        ])
    if hashlib.sha256(tail).hexdigest() != SHA256:
        parser.error("Simulator archive range failed SHA-256 verification")
    args.destination.mkdir()
    # Preserve ZIP64 offsets using a sparse temporary file. Only the verified tail is read.
    with tempfile.TemporaryFile() as file:
        file.seek(START)
        file.write(tail)
        with zipfile.ZipFile(file) as archive:
            for member in archive.infolist():
                if member.filename.startswith(PREFIX) and not member.is_dir():
                    path = args.destination / member.filename[len(PREFIX):]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(member))
                    path.chmod((member.external_attr >> 16) & 0o777)
    print(f"{URL} bytes={START}-{SIZE - 1} sha256={SHA256}")


if __name__ == "__main__":
    main()
