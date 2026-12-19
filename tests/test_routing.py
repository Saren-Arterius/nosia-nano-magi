import unittest

from routing import summarize


def example():
    lines = []
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 2048, 4096):
        for r in range(12):
            for i in range(4):
                variant = (i + r) % 4
                v = [0, 32, 128, 512][variant]
                us = [5.0, 2.0, 3.0, 4.0][variant]
                if n >= 2048 and v == 32:
                    us = 7.0
                if r == 1:
                    us = 100000.0
                lines.append(f"rows={n} run={r} threads={v} us={us:.4f}")
    lines.append(
        "Routing: 56268 rows exact; top ten IDs, FP32 weights, ties and sticky errors OK"
    )
    return "\n".join(lines)


class RoutingTest(unittest.TestCase):
    def test_select_independent_of_order_and_outlier(self):
        report = summarize(example())
        self.assertEqual(report["decode_threads"], 32)
        self.assertEqual(report["prefill_threads"], 128)
        self.assertEqual(report["rows"][4][32]["us"], 2.0)
        self.assertAlmostEqual(report["rows"][4][32]["saved_pct"], 60.0)
        self.assertEqual(report["rows"][4096][0]["saved_pct"], 0)
        self.assertEqual(
            summarize(example().replace("us=5.0000", "us=1.0000"))["prefill_threads"], 0
        )
        self.assertEqual(
            summarize(
                example().replace(
                    "rows=8 run=0 threads=0 us=5.0000",
                    "rows=8 run=0 threads=0 us=0.0100",
                )
            )["decode_threads"],
            32,
        )

    def test_incomplete_or_corrupt(self):
        body = example()
        for bad in (
            body + body,
            body.split("\n", 1)[1],
            body.replace("56268", "56000"),
            body.replace("us=2.0000", "us=0.0000", 1),
            body.replace("us=3.0000", "us=inf", 1),
            body.replace("threads=32", "threads=128", 1),
            body.replace("rows=1 ", "rows=7 ", 1),
        ):
            with self.assertRaises(ValueError):
                summarize(bad)


if __name__ == "__main__":
    unittest.main()
