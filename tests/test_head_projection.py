import unittest

from head_projection import compare


def fixture():
    rows = []
    for n in range(1, 9):
        for overlap in (0, 50, 100):
            for run in range(12):
                for j in range(6):
                    m = (j + run) % 6
                    cost = 100 - 4 * m
                    if n == 1 or (overlap == 0 and run >= 6 and m >= 3):
                        cost = 101 if m else 100
                    rows.append(
                        f"n={n} overlap={overlap} run={run} mode={m} us={cost:.4f}"
                    )
    rows.append(
        "Rescore: 8 widths, 4 lists, 3 overlaps; exact logits, ties, EOS, invalid and nonfinite"
    )
    return "\n".join(rows)


class Compare(unittest.TestCase):
    def test_require_both_series_and_all_overlaps(self):
        report = compare(fixture())
        self.assertEqual(report[1]["selected"], 0)
        for n in range(2, 9):
            self.assertEqual(report[n]["selected"], 2)
            self.assertAlmostEqual(report[n]["minimum_pct"][2], 8)
            self.assertAlmostEqual(report[n]["minimum_pct"][5], -1)
            self.assertEqual(report[n]["series_us"][0][50][4], 84)

    def test_reject_incomplete_reordered_or_malformed_sweep(self):
        text = fixture()
        for bad in (
            text[:-1],
            text[1:],
            text + text,
            text.replace("n=2", "n=3", 1),
            text.replace("overlap=0", "overlap=50", 1),
            text.replace("mode=2", "mode=1", 1),
            text.replace("100.0000", "nan", 1),
            text.replace("100.0000", "0.0000", 1),
        ):
            with self.assertRaises(ValueError):
                compare(bad)


if __name__ == "__main__":
    unittest.main()
