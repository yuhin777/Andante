"""Compact an isolated activity stage, or unpack it and run the locked OpenSTA recipe."""
import argparse
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["pack","run"])
    p.add_argument("args",nargs="*",type=Path)
    args=p.parse_args()
    if args.action=="pack":
        source,dest=args.args
        lock=json.loads((source/"lock.json").read_text())
        dest.mkdir()
        shutil.copyfile(__file__,dest/"transfer.py")
        with ZipFile(dest/"input.zip","x",compression=ZIP_DEFLATED,compresslevel=7) as f:
            for name in sorted([*lock,"lock.json"]):
                if Path(name).name!=name:
                    raise ValueError(name)
                f.writestr(name,(source/name).read_bytes())
        print("Packaged",dest,(dest/"input.zip").stat().st_size,"bytes")
    else:
        with ZipFile("input.zip") as f:
            for name in f.namelist():
                if Path(name).name!=name:
                    raise ValueError(name)
                with Path(name).open("xb") as out:
                    out.write(f.read(name))
        import power
        power.run()


if __name__=="__main__":
    main()
