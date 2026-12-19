import unittest

from mixer_decode import compare


def example():
    rows = []
    for batch in range(1, 9):
        for span in (0, 1, 2):
            if span and batch % span:
                continue
            for run in range(10):
                for j in range(5):
                    m = (j + run) % 5
                    cost = 100 - m * 4
                    if batch == 1 or (batch == 4 and span == 2 and run >= 5 and m == 4):
                        cost = 100
                    rows.append(
                        f"batch={batch} span={span} run={run} mode={m} us={cost:.4f}"
                    )
    rows.append(
        "Mixer: 20 batch layouts, 4 layers; exact QKV, gate, dt, beta, history and snapshots"
    )
    return "\n".join(rows)


class Compare(unittest.TestCase):
    def test_selects_one_mode_for_every_layout_of_same_batch(self):
        report = compare(example())
        self.assertEqual(report[1]["selected"], 0)
        self.assertEqual(report[4]["selected"], 3)
        self.assertAlmostEqual(report[4]["minimum_pct"][3], 12)
        self.assertEqual(report[4]["series_us"][1][2][4], 100)
        self.assertEqual(report[7]["selected"], 4)

    def test_reject_partial_or_mixed_runs(self):
        text = example()
        for bad in (
            text[:-1],
            text[1:],
            text + text,
            text.replace("batch=2", "batch=1", 1),
            text.replace("span=1", "span=0", 1),
            text.replace("mode=3", "mode=2", 1),
            text.replace("100.0000", "nan", 1),
            text.replace("100.0000", "0.0000", 1),
        ):
            with self.assertRaises(ValueError):
                compare(bad)


if __name__ == "__main__":
    unittest.main()
