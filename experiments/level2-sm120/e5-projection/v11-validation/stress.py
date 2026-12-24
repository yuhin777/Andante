"""Generate a separate, open-loop fraction intervention in a new staging tree."""
import argparse
from pathlib import Path


def once(text, original, replacement):
    if text.count(original)!=1:
        raise ValueError("Wrong V11 version: "+original)
    return text.replace(original,replacement)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("staging",type=Path)
    root=p.parse_args().staging
    cpp=root/"sm120/model/v11"
    py=root/"experiments/level2-sm120/e5-projection/v11"
    model=(cpp/"inspect.cpp").read_text()
    driver=(py/"inspect_grid.py").read_text()
    cols='"base","k02","k05","k125","k25"'
    model=once(model,'"base","fixed_half","k_cold","main_cold","cold"',cols)
    model=once(model,'scenario=="fixed_half" || scenario=="k_cold"','scenario!="base"')
    model=once(model,'scenario=="fixed_half"?.5:1.',
               'scenario=="k02"?.02:scenario=="k05"?.05:scenario=="k125"?.125:.25')
    driver=once(driver,'"base", "fixed_half", "k_cold", "main_cold", "cold"',cols)
    driver=once(driver,'if r["arm"] == "async"]',
                'if r["arm"]=="async" and int(r["batch"])==8 and int(r["offset"])==300000]')
    driver=once(driver,'== 105','== 28')
    with (cpp/"stress.cpp").open("x") as f:
        f.write(model)
    with (py/"stress_grid.py").open("x") as f:
        f.write(driver)
