"""Additional stress scenarios. Never read GPU observations or replace the original study."""
import sys
from pathlib import Path
from stage import once

HERE=Path(__file__).resolve().parent


def build(folder):
    p = folder/"project.cpp"
    code = once(p.read_text(),'{"adverse",0,.15,.05,.05}',
                '{"adverse",0,.15,.05,.05},'
                '{"external20",0,.15,.20,.05},'
                '{"external20_half",0,.15,.20,.50}')
    p.write_text(code)
    runner = once((HERE/"project.py").read_text(),
                  'adverse".split()', 'adverse external20 external20_half".split()')
    (folder/"envelope_driver.py").write_text(
        'import sys\nfrom pathlib import Path\n'
        'sys.path[:0]=[str(Path.cwd()),str(Path("experiments/level2-sm120/e5-projection/v11").resolve())]\n'
        +runner)


if __name__=="__main__":
    build(Path(sys.argv[1]))
