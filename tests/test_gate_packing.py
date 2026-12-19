import unittest

from gate_packing import analyze


def fixture():
    lines = []
    for n in (256, 1024, 2048, 4096):
        for r in range(10):
            for j in range(5):
                mode = (j + r) % 5
                cost = (100, 91, 83, 80, 74)[mode]
                if mode == 4 and n == 2048 and r >= 5:
                    cost = 101
                if mode == 3 and n == 256:
                    cost = 150
                if r == 1:
                    cost *= 2
                lines.append(f"rows={n} run={r} mode={mode} us={cost:.4f}")
    lines.append("Mixer gate: 8 shapes, 3 inputs, 4 fused modes, BF16 and NVFP4 exact")
    return "\n".join(lines)


class GateTest(unittest.TestCase):
    def test_selects_for_both_full_tiles_and_both_series(self):
        report = analyze(fixture())
        self.assertEqual(report["selected"], 3)
        self.assertAlmostEqual(report["worst_saved_pct"][3], 20)
        self.assertAlmostEqual(report["worst_saved_pct"][4], -1)
        self.assertEqual(report["series"][0][256][3], 150)
        self.assertEqual(report["series"][1][2048][4], 101)
        self.assertEqual(
            analyze(fixture().replace("100.0000", "50.0000"))["selected"], 0
        )

    def test_rejects_mixed_and_incomplete_logs(self):
        text = fixture()
        for bad in (
            text + text,
            text[:-4],
            *(
                text.replace(a, b, 1)
                for a, b in (
                    ("8 shapes", "4 shapes"),
                    ("run=0", "run=1"),
                    ("mode=4", "mode=3"),
                    ("rows=4096", "rows=2048"),
                    ("100.0000", "0.0000"),
                    ("100.0000", "1e300"),
                    ("100.0000", "nan"),
                )
            ),
        ):
            with self.assertRaises(ValueError):
                analyze(bad)


if __name__ == "__main__":
    unittest.main()
