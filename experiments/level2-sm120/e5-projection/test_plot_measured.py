"""Verify measured chart provenance, gaps and source markers without GPU access."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import measured_sweep as m
from plot_measured import LENGTHS, figure, gap_text, load, plt
from test_measured_sweep import capture, frozen, rolled


def synthetic():
    for p, n in m.SHAPES:
        for b in m.SIZES:
            rows = []
            for o in m.OFFSETS:
                k = p, n, o, b
                status = "measured"
                if (p, n) == ("mistral", 1048576) and b in (6, 7, 13):
                    status = ("measured", "oom", "missing")[m.OFFSETS.index(o)] if b == 6 else "not_run"
                rows.append(m.pair(frozen(k), capture(k, status) if k in m.SUPPLEMENT else None))
            yield m.reduce_offsets(rolled(frozen(k)), rows)


class PlotMeasured(unittest.TestCase):
    def setUp(self):
        self.rows = list(synthetic())
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)

    def read(self):
        m.write(self.folder, "summary.csv", self.rows)
        return load(self.folder / "summary.csv")

    def test_gaps_do_not_bridge(self):
        table = self.read()
        self.assertEqual(len(table), 448)
        self.assertEqual(gap_text(table["mistral", 1048576, 6]), "1/3 OU")
        self.assertEqual(gap_text(table["mistral", 1048576, 7]), "0/3 N")
        fig = figure("mistral", table)
        self.addCleanup(plt.close, fig)
        ax, strip = fig.axes
        self.assertEqual(ax.get_xlim(), strip.get_xlim())
        self.assertIn("1/3 OU", [text.get_text() for text in strip.texts])
        self.assertIn("Includes held-out run", [text.get_text() for text in fig.legends[-1].get_texts()])
        for length, (_, color) in LENGTHS.items():
            line, = [line for line in ax.lines if line.get_color() == color]
            self.assertEqual(list(line.get_xdata()), list(m.SIZES))
            for b, y in enumerate(line.get_ydata(), 1):
                label = table["mistral", length, b]["native_over_async"]
                if label:
                    self.assertEqual(y, float(label))
                else:
                    self.assertTrue(math.isnan(y))
        self.assertEqual(sum(len(c.get_offsets()) for c in ax.collections), 61)

    def test_full_coverage(self):
        table = self.read()
        fig = figure("ax", table)
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(fig.axes), 1)
        self.assertEqual(sum(len(c.get_offsets()) for c in fig.axes[0].collections), 64)
        self.assertEqual([text.get_text() for text in fig.legends[-1].get_texts()],
                         ["Four-policy anchor", "Serial supplement"])
        self.assertIn("median of three paired ratios", fig.texts[-1].get_text())

    def test_estimates_are_rejected(self):
        next(r for r in self.rows if r["native_source"] == "unavailable")["native_over_async"] = 1.234
        with self.assertRaises(ValueError):
            self.read()

    def test_unsupported_best_is_rejected(self):
        next(r for r in self.rows if r["best_native_source"] == "unavailable")["best_native_over_async"] = 2.
        with self.assertRaises(ValueError):
            self.read()


if __name__ == "__main__":
    unittest.main()
