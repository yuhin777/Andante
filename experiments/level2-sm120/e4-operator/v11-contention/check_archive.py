"""Regenerate all scored outputs without overwriting an archived measurement."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from audit import audit
from design import check, sha
from reduce import run


def main(root):
    root = root.resolve()
    for tag,panel,out in (("s3","smoke","smoke3"), ("t1","test","test")):
        with TemporaryDirectory() as temp:
            scratch=Path(temp)
            for suffix in ("", "-source", "-source.sha256"):
                source=root/(tag+suffix)
                (scratch/source.name).symlink_to(source)
            run(root/(tag+"-source"),root/tag/"artifacts/out",panel,scratch/out)
            audit(scratch,tag,out)
            files = sorted(p.name for p in (scratch/out).iterdir())
            for name in files:
                check(sha(scratch/out/name)==sha(root/out/name),f"Mismatch {out} {name}")
            print(tag,len(files),"tables match")


if __name__=="__main__":
    main(Path(sys.argv[1]))
