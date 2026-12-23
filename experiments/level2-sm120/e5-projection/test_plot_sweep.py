"""Check the chart data and measurement markers without exporting any figures."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from plot_sweep import BATCHES, LENGTHS, MODELS, SIZES, figure, load, native_time, plt


class PlotSweep(unittest.TestCase):
    def test_nominal_grid(self):
        data = [dict(profile=p, model=name, length=n, batch=b, native_over_async=.94+.01*b,
                     offsets=3, rows_per_request=1024, scenario="nominal", native_arm="serial",
                     async_source="V6 model", anchor_batch=t, ratio_min=.9, ratio_max=1.2,
                     native_source=native_time(b, t, 1, t)[1])
                for p, name in MODELS.items() for n, t in BATCHES.items() for b in SIZES]
        with TemporaryDirectory() as d:
            path = Path(d) / "summary.csv"

            def read(rows):
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(data[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                return load(path)

            values = read(data)
            self.assertEqual(len(values), 448)
            self.assertEqual(values.version, "V6")
            updated = read([dict(row, async_source="V7 model", native_over_async=.83, ratio_min=.8)
                            for row in data])
            self.assertEqual(updated.version, "V7")
            self.assertEqual(len(updated), 448)
            for bad in (data[:-1], data + data[:1], [dict(data[0], native_source="extrapolated"), *data[1:]],
                        [dict(data[0], async_source="V7 model"), *data[1:]],
                        [dict(row, async_source="unknown") for row in data],
                        [dict(data[0], scenario="cold"), *data[1:]]):
                with self.assertRaises(ValueError):
                    read(bad)
        for table in (values, updated):
            with self.subTest(model=table.version):
                self.check_figure(table)

    def check_figure(self, values):
        fig = figure("csa", values)
        self.addCleanup(plt.close, fig)
        self.assertIn(f"{values.version} finite-batch model", fig.texts[-1].get_text())
        self.assertIn("Native Serial time", [text.get_text() for text in fig.texts])
        self.assertEqual([text.get_text() for text in fig.legends[-1].get_texts()],
                         ["RTX 5090 measurement", "Interpolation", "Extrapolation"])
        ax = fig.axes[0]
        self.assertLess(ax.get_ylim()[0], .95)
        self.assertGreater(ax.get_ylim()[1], 1.)
        for n, (_, color) in LENGTHS.items():
            lines = [line for line in ax.lines if line.get_color() == color]
            solid, dashed, measured, inside, outside = lines
            t = BATCHES[n]
            self.assertEqual(list(measured.get_xdata()), [1, t])
            self.assertEqual(list(inside.get_xdata()), list(range(2, t)))
            self.assertEqual(list(outside.get_xdata()), list(range(t+1, 17)))
            self.assertEqual(list(solid.get_xdata()) + list(dashed.get_xdata())[1:], list(SIZES))
            for line in lines:
                for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True):
                    self.assertEqual(y, values["csa", n, x])


if __name__ == "__main__":
    unittest.main()
