import unittest
from observe import MODES, differences
from score import screen, summarize_error


def capture(x):
    row = dict(overlap_ns=1, i=2, a=2, elapsed=3, offset=1, i_cta_ns=2, sm_count=8, intersections=21)
    row.update({f:x for f in ("lr","dr","dr0","dr1","dw","lw")})
    row.update(lr=x*2, l2=x*3, dram=x*2)
    return row


class Checks(unittest.TestCase):
    def test_deltas(self):
        data = {("x","g",m):capture(x) for m,x in zip(MODES,(10,20,31,29,35,30,28,40,42,0), strict=True)}
        rows = list(differences(data,data))
        self.assertEqual(len(rows),6)
        self.assertEqual([r["dr_overlap"] for r in rows if r["primary"]],[4,-1,-1])
        for r in rows:
            for field in ("dr","lr","dw","lw","l2","dram"):
                self.assertEqual(r[field+"_overlap"]+r[field+"_history"],r[field+"_excess"])
        self.assertAlmostEqual(rows[0]["dr_history_pct"],100/30)

    def test_signed(self):
        rows = [dict(model="M2",case="case",setup="x",mode="y",elapsed=10,
                     pred_elapsed=10+e/10,elapsed_error_pct=e) for e in (-10, 5)]
        m = summarize_error(rows,"test","elapsed")
        self.assertEqual((m["bias"],m["mape"],m["p95"],m["maximum"]),(-2.5,7.5,10,10))

    def test_gate(self):
        ds, scores = [], []
        for n in ("131072","262144"):
            for key in range(5):
                for pct in (8,5):
                    ds.append(dict(key=f"o/{n}/{key}", mode="joint", setup="warm_pair",
                                   dr_overlap_pct=pct, dr_overlap=pct, main_residual=1))
                scores.append(dict(length=n,model="M2",setup="warm_pair",mode="joint",elapsed_error_pct=-10))
        self.assertFalse(screen(ds,scores)["traffic_pass"])
        for row in ds:
            row["dr_overlap_pct"] += .01
        self.assertTrue(screen(ds,scores)["traffic_pass"])


if __name__ == "__main__":
    unittest.main()
