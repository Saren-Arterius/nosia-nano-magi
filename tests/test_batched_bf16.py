import unittest

from batched_bf16 import compare


def example(slow=()):
    lines = []
    for batch in range(1, 9):
        for r in range(10):
            for i in range(5):
                v = (0, 1, 2, 4, 8)[(r + i) % 5]
                us = [10, 9, 7, 6, 5][(r + i) % 5] if v <= batch else 4
                if r == 1 or (batch, v) in slow:
                    us = 10000
                lines.append(f"batch={batch} run={r} tile={v} us={us:.4f}")
    lines.append(
        "BF16 routing and latent projections: 10027008 values exact; CPU, graph replay, batches 1..8 OK"
    )
    return "\n".join(lines)


class Compare(unittest.TestCase):
    def test_selects_only_distinct_implementations(self):
        # A tile larger than a batch is compiled to min(tile, batch).
        result = compare(example(((4, 4), (4, 8), (2, 2), (2, 4), (2, 8), (2, 1))))
        self.assertEqual(result[1]["selected"], 1)
        self.assertEqual(result[2]["selected"], 0)
        self.assertEqual(result[4]["selected"], 2)
        self.assertAlmostEqual(result[4]["saved_pct"], 30.0)
        self.assertEqual(result[7]["selected"], 8)
        self.assertEqual(result[7]["median_us"][8], 4)
        self.assertEqual(result[8]["selected"], 8)
        self.assertEqual(result[8]["median_us"][0], 10)

    def test_rejects_bad_samples(self):
        text = example()
        for bad in (
            text + text,
            text[20:],
            text.replace("10027008", "10000000"),
            text.replace("batch=1", "batch=2", 1),
            text.replace("run=9", "run=10", 1),
            text.replace("tile=4", "tile=8", 1),
            text.replace("10.0000", "nan", 1),
            text.replace("10.0000", "0.0000", 1),
            text.replace("10.0000", "-1.0000", 1),
        ):
            with self.assertRaises(ValueError):
                compare(bad)


if __name__ == "__main__":
    unittest.main()
