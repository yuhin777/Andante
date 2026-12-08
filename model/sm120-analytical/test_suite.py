"""Development evidence must reject a missing path or a relaxed oracle."""
from copy import deepcopy
import unittest

import custody
import full_validation
from numerical_check import evidence
import suite


class EvidenceTests(unittest.TestCase):
    def test_ordinary_has_no_static_fallback(self):
        cfg = next(x for x in custody.manifest("development") if x["family"]=="operator")
        d = {k:cfg[k] for k in ("batch","rows","locality","design","seed")}
        d.update(length=1024*cfg["context_k"], candidates={}, fallback={},
                 addresses=[list(range(512))]*(cfg["batch"]*cfg["rows"]))
        digest = suite.ordinary(cfg,d)
        self.assertEqual(digest, suite.ordinary(dict(cfg,design="B1"),dict(d,design="B1")))
        for change in (dict(fallback=None),dict(addresses=None),dict(candidates=None),
                       dict(fallback={"0":4}),dict(addresses=d["addresses"][1:])):
            with self.assertRaises(ValueError):
                suite.ordinary(cfg,dict(d,**change))

    def test_oracle_contract(self):
        tag = "ab"*32
        att = dict(relative_rms=.01, rms=.02, max_abs=.05, elements=64*512,
                   atol=.005, rtol=.03, archive_miss_fraction_limit=.0001, relative_rms_limit=.05,
                   archive_tolerance_misses=2, fp8_weight_bound_violations=0)
        score = dict(winner_substitutions_vs_fp64=0,max_score_difference_vs_fp64=0)
        row = dict(rows=1,unique_winner_lists=1,ids_sha256=tag,slots_sha256=tag,
                   output_sha256=tag,selected_incoming=0,attention=att,index_arithmetic=score)
        run = dict(batch=1,correctness=[row],environment=dict(
            flashinfer_revision="4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"),
            lse=dict(base=2,tolerance=.005,max_abs=.001,sha256=tag,elements=64))
        self.assertEqual(evidence(run,1),{k:True for k in custody.P["functional"]})
        for k,v in (("archive_tolerance_misses",4),("elements",64),("relative_rms",.05),
                    ("relative_rms_limit",.2),("max_abs",float("inf")),("fp8_weight_bound_violations",1)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                evidence(dict(run,correctness=[dict(row,attention=dict(att,**{k:v}))]),1)
        for change in (dict(ids_sha256="x"),dict(rows=2),dict(unique_winner_lists=0),
                       dict(index_arithmetic=dict(score,winner_substitutions_vs_fp64=1))):
            with self.assertRaises(ValueError):
                evidence(dict(run,correctness=[dict(row,**change)]),1)
        with self.assertRaises(ValueError):
            evidence(dict(run,lse=dict(run["lse"],max_abs=.005)),1)

    def test_equal_inputs_and_monotonic_starts(self):
        fixtures = {}
        record = dict(environment={},pdl=True,fixture_sha256="f",appended_index_sha256="x")
        full_validation.check_pair(fixtures,"stamp-exact4",record,True)
        for name in record:
            with self.assertRaises(ValueError):
                full_validation.check_pair(fixtures,"stamp-exact7",dict(record,**{name:None}),True)
        series = [dict(starts_us=[i]*9,streams=[3]*9) for i in range(3)]
        full_validation.replay_order(series)
        for k,v in (("streams",4),("starts_us",.5)):
            bad = deepcopy(series)
            bad[2][k][-1] = v
            with self.assertRaises(ValueError):
                full_validation.replay_order(bad)
