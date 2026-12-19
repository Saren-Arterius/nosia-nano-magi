import unittest

from fused_q8 import summarize


def example():
    lines = []
    for batch in range(1, 9):
        for case in ("shared", "dense", "attention", "norm", "fusion"):
            for run in range(12):
                for j in range(6):
                    mode = (j + run) % 6
                    cost = 100 if mode == 0 else 89 + mode
                    if case == "dense" and batch == 8 and mode == 1 and run >= 6:
                        cost = 110
                    if case == "norm" and run >= 6:
                        cost = 100 + mode
                    if run == 0:
                        cost = 500
                    lines.append(
                        f"batch={batch} case={case} run={run} mode={mode} us={cost:.5f}"
                    )
    lines.append(
        "Fused Q8: 384860160 packed bytes and 6013440 FP32 scales exact, graph replay OK"
    )
    return "\n".join(lines)


class Compare(unittest.TestCase):
    def test_selects_across_all_batches_in_both_series(self):
        data = summarize(example())
        self.assertEqual(data["shared"]["selected"], 1)
        self.assertAlmostEqual(data["shared"]["min_saved_pct"][1], 10)
        self.assertEqual(data["dense"]["selected"], 2)
        self.assertAlmostEqual(data["dense"]["min_saved_pct"][1], -10)
        self.assertEqual(data["dense"]["series_us"][8][1][1], 110)
        self.assertEqual(data["norm"]["selected"], 0)
        self.assertEqual(data["attention"]["series_us"][3][0][0], 100)

    def test_rejects_repeated_missing_reordered_or_invalid_records(self):
        text = example()
        for old, new in (
            ("case=norm", "case=fusion"),
            ("mode=2", "mode=1"),
            ("batch=3", "batch=4"),
            ("run=0", "run=1"),
            ("6013440", "0"),
            ("384860160", "1"),
            ("100.00000", "nan"),
            ("100.00000", "0.00000"),
            ("100.00000", "100"),
        ):
            with self.assertRaises(ValueError, msg=old):
                summarize(text.replace(old, new, 1))
        for bad in (text + text, text.partition("\n")[2], text + "\nextra"):
            with self.assertRaises(ValueError):
                summarize(bad)


if __name__ == "__main__":
    unittest.main()
