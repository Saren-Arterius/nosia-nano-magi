import unittest

from latent import analyze


def fixture():
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 256, 1024, 2048, 4096):
        for run in range(10):
            for j in range(5):
                mode = (j + run) % 5
                v = 100 - 4 * mode
                if n == 4 and run >= 5 and mode == 4:
                    v = 102
                if n == 256 and mode:
                    v = 98
                if run == 2:
                    v *= 10
                yield f"rows={n} run={run} mode={mode} us={v:.5f}"
    yield "Latent: 18 shapes, 4 inputs, 4 fused modes; combination and normalization exact"


class Analysis(unittest.TestCase):
    def test_require_both_series_per_width(self):
        report = analyze("\n".join(fixture()))
        self.assertEqual(report["selected"][4], 3)
        self.assertEqual(report["selected"][256], 0)
        self.assertEqual(report["selected"][4096], 4)
        self.assertAlmostEqual(report["minimum_pct"][4][4], -2)
        self.assertEqual(report["series"][1][4][4], 102)

    def test_reject_incomplete_or_unusable_measurements(self):
        text = "\n".join(fixture())
        for bad in (
            text + text,
            text[:-1],
            *(
                text.replace(a, b, 1)
                for a, b in (
                    ("rows=1", "rows=2"),
                    ("mode=0", "mode=1"),
                    ("run=0", "run=2"),
                    ("100.00000", "0.00000"),
                    ("100.00000", "nan"),
                    ("100.00000", "1e10"),
                )
            ),
        ):
            with self.assertRaises(ValueError):
                analyze(bad)


if __name__ == "__main__":
    unittest.main()
