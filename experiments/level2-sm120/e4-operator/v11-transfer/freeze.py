"""Bind the complete independent inputs and the prediction panel before overlap."""

from collections import Counter
from itertools import product
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

from design import VARIANTS,check,sha


def doc(path):
    return json.loads(path.read_bytes())


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(folder):
    check((folder/"exit").read_text().strip()=="0","Child failed")
    ledger=doc(folder/"files.json")
    for rel,expected in ledger.items():
        check(sha(folder/rel)==expected,f"Raw file changed {rel}")
    return sha(folder/"files.json")


def binding(solo,predictions):
    ledger=verify(solo)
    design=read(solo/"design.csv")
    actual=Counter((v["case"],v["mode"],v["variant"]) for v in read(predictions))
    expected=Counter((v["case"],v["mode"],k) for v,k in product(design,VARIANTS))
    check(actual==expected,"Prediction panel does not cover exactly the registered variants")
    return dict(solo_sha256=ledger,predictions_sha256=sha(predictions),rows=sum(actual.values()),
                **{name:sha(solo/name) for name in ("design.csv","solos.csv","pilots.json",
                   "availability.json","device.json","sources.json","manifest.json")})


def freeze(solo,predictions,cut):
    value=binding(solo,predictions)
    value["frozen_utc"]=datetime.now(timezone.utc).isoformat()
    with cut.open("x") as f:
        print(json.dumps(value,indent=2),file=f)


def require(solo,predictions,cut):
    expected=doc(cut)
    expected.pop("frozen_utc")
    check(expected==binding(solo,predictions),"Prediction cut or solo data changed")


if __name__=="__main__":
    freeze(*(Path(p) for p in sys.argv[1:]))
