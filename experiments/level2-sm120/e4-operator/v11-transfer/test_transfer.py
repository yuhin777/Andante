"""CPU-only contract tests. No measurement or model fit is performed here."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from design import CASES, SOLOS, VARIANTS, rows, sha, write
from freeze import binding, freeze, require
from reduce import event


class Plan(unittest.TestCase):
    def test_fallback(self):
        for sms in (84,170):
            for splits in ((),(8,),(64,),(8,64)):
                with self.subTest(sms=sms,splits=splits):
                    design=list(rows(sms,splits))
                    self.assertEqual(len(design),308+154*len(splits))
                    self.assertEqual(len({(r["case"],r["mode"]) for r in design}),len(design))
                    self.assertEqual(len({r["key"] for r in design}),len(CASES))
                    for r in design:
                        self.assertEqual(r["n_i"]*r["warps"],128)
                        self.assertEqual(r["offset"],200000)
                        self.assertIn(r["fan"],(2,128))
                        if r["policy"]=="green":
                            self.assertIn(r["n_i"],splits)
                            self.assertEqual(r["n_a"]+r["n_i"],sms)
                            self.assertEqual(r["i_capacity"],r["n_i"])
                        else:
                            self.assertEqual(r["n_a"],sms)
                            self.assertEqual(r["i_capacity"],sms)

    def test_isolation(self):
        p=next(r for r in rows(170) if r["policy"]=="green" and r["mode"]=="minus25")
        r=dict(mode="minus25",i0=500,i1=2600,a0=0,a1=2000,k_start=520,k_last=2500,k_end=2550,
               lag_ns=-500,sm_ids="0 1 2 3 4 5 6 7",i_clock_mhz=2650,i_digest="q",
               launch_span_ns=12,max_slip_ns=100,mean_slip_ns=50,late_fraction=.5)
        eligible=set(range(8))
        out=event(p,r,[2100,2000],eligible,{})
        self.assertEqual((out["elapsed_ns"],out["overlap_ns"],out["gate_overlap_ns"]),
                         (2600,1500,1480))
        self.assertEqual(out["i_wait_proxy_ns"],20)
        with self.assertRaises(ValueError):
            event(p,dict(r,sm_ids="0 1 2 3 4 5 6 8"),[2100,2000],eligible,{})
        with self.assertRaises(ValueError):
            event(p,dict(r,lag_ns=-525),[2100,2000],eligible,{})


class ForecastBarrier(unittest.TestCase):
    def test_cut(self):
        with TemporaryDirectory() as root:
            dst=Path(root)
            solo=dst/"solo"
            solo.mkdir()
            plan=list(rows(84))
            write(solo/"design.csv",plan)
            write(solo/"solos.csv",[r for r in plan if r["mode"] in SOLOS])
            for filename in ("pilots.json","availability.json","device.json","sources.json","manifest.json"):
                (solo/filename).write_text("{}")
            (solo/"exit").write_text("0")
            (solo/"files.json").write_text(json.dumps({p.name:sha(p) for p in solo.iterdir()}))
            expected=[dict(case=r["case"],mode=r["mode"],variant=v) for r in plan for v in VARIANTS]
            incomplete=dst/"incomplete.csv"
            write(incomplete,expected[:-1])
            with self.assertRaises(ValueError):
                binding(solo,incomplete)
            duplicate=dst/"duplicate.csv"
            write(duplicate,expected+[expected[0]])
            with self.assertRaises(ValueError):
                binding(solo,duplicate)
            complete=dst/"complete.csv"
            write(complete,expected)
            cut=dst/"cut.json"
            with self.assertRaises(FileNotFoundError):
                require(solo,complete,cut)
            freeze(solo,complete,cut)
            require(solo,complete,cut)
            with self.assertRaises(FileExistsError):
                freeze(solo,complete,cut)
            changed=dst/"reordered.csv"
            write(changed,list(reversed(expected)))
            with self.assertRaises(ValueError):
                require(solo,changed,cut)
            (solo/"device.json").write_text("{ }")
            with self.assertRaises(ValueError):
                require(solo,complete,cut)


if __name__=="__main__":
    unittest.main()
