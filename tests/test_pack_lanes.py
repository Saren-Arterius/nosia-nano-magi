import unittest

from pack_lanes import analyze


def example():
    lines = []
    for n in (2048, 4096):
        for width, name in (
            (1536, "gate"),
            (3072, "input"),
            (4096, "attention"),
            (4096, "shared"),
            (12288, "dense"),
        ):
            for r in range(10):
                for j in range(5):
                    k = (0, 1, 2, 4, 8)[(r + j) % 5]
                    cost = 100
                    if name == "dense" and k:
                        cost = 70 + k
                        if n == 2048 and k == 1 and r >= 5:
                            cost = 107
                    if name == "shared" and k == 8:
                        cost = 69
                    if r == 4:
                        cost = 400
                    lines.append(
                        f"rows={n} width={width} case={name} run={r} lanes={k} us={cost:.4f}"
                    )
    lines.append(
        "NVFP4: 418110336 packed bytes exact; BF16, MXFP8, activation, scale padding and CUDA graphs OK"
    )
    return "\n".join(lines)


class TestPacking(unittest.TestCase):
    def test_selects_shared_and_dense_independently(self):
        report = analyze(example())
        self.assertEqual(
            report["selected"],
            {"gate": 0, "input": 0, "attention": 0, "shared": 8, "dense": 2},
        )
        self.assertEqual(report["series"][1][2048]["dense"][1], 107)
        self.assertAlmostEqual(report["worst_saved_pct"]["dense"][2], 28)
        self.assertAlmostEqual(report["worst_saved_pct"]["dense"][1], -7)

    def test_rejects_bad_logs(self):
        raw = example()
        for bad in (
            raw + raw,
            raw[1:],
            *(
                raw.replace(a, b, 1)
                for a, b in (
                    ("418110336", "71293824"),
                    ("2048", "4096"),
                    ("width=4096", "width=4097"),
                    ("lanes=1", "lanes=2"),
                    ("run=1", "run=0"),
                    ("case=shared", "case=attention"),
                    ("100.0000", "nan"),
                    ("100.0000", "0.0000"),
                    ("100.0000", "1e999"),
                )
            ),
        ):
            with self.assertRaises(ValueError):
                analyze(bad)


if __name__ == "__main__":
    unittest.main()
