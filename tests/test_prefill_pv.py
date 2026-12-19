import unittest

from prefill_pv import summarize


def example(cost=70):
    lines = []
    for keys in (4096, 32768, 262144):
        for r in range(10):
            for i in range(5):
                w = (0, 1, 2, 4, 8)[(i + r) % 5]
                t = 100 if not w else cost + w
                if keys == 32768 and w == 1 and r >= 5:
                    t = 150
                if r == 2:
                    t = 20000
                lines.append(f"keys={keys} rows=64 run={r} warps={w} us={t:.4f}")
    lines.append(
        "Sparse PV: 10616832 FP32 values exact; uniform and varied inputs, graph replay OK"
    )
    return "\n".join(lines)


class PV(unittest.TestCase):
    def test_prefers_repeatable_savings(self):
        report = summarize(example())
        self.assertEqual(report["selected"], 2)
        self.assertAlmostEqual(report["min_saved_pct"][2], 28)
        self.assertAlmostEqual(report["min_saved_pct"][1], -50)
        self.assertEqual(report["series"][1][32768][1], 150)
        self.assertEqual(summarize(example(130))["selected"], 0)
        self.assertEqual(summarize(example(98))["selected"], 0)

    def test_rejects_bad_evidence(self):
        text = example()
        for bad in (
            text + text,
            text[1:],
            text.replace("10616832", "49152"),
            text.replace("rows=64", "rows=32", 1),
            text.replace("keys=4096", "keys=32768", 1),
            text.replace("warps=2", "warps=4", 1),
            text.replace("run=1", "run=0", 1),
            text.replace("100.0000", "nan", 1),
            text.replace("100.0000", "0.0000", 1),
        ):
            with self.assertRaises(ValueError):
                summarize(bad)


if __name__ == "__main__":
    unittest.main()
