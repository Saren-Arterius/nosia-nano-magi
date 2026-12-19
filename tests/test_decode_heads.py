import unittest

from decode_heads import compare


def fixture():
    rows = []
    for width in range(1, 9):
        for keys in (48, 192, 512, 1024, 2048, 4096, 32768, 262144):
            for run in range(10):
                for j in range(10):
                    mode = (j + run) % 10
                    cost = {0: 100, 1: 97, 2: 96, 3: 80}.get(mode, 103)
                    if mode == 2 and width >= 4 and keys == 2048:
                        cost = 101
                    if mode == 3 and run >= 5 and keys == 512:
                        cost = 110
                    if run == 2:
                        cost = 9000
                    rows.append(
                        f"width={width} keys={keys} run={run} mode={mode} us={cost:.4f}"
                    )
    rows.append("Decode heads: 8 widths, 8 lengths, 10 modes; scores and outputs exact")
    return "\n".join(rows)


class DecodeHeads(unittest.TestCase):
    def test_graph_choice_uses_every_length_in_each_series(self):
        raw = fixture()
        data = compare(raw)
        for width, lane in data.items():
            self.assertEqual(lane["dense"]["selected"], 2 if width < 4 else 1)
            self.assertEqual(lane["mixed"]["selected"], 3)
            self.assertAlmostEqual(lane["dense"]["minimum_pct"][3], -10)
            self.assertEqual(lane["mixed"]["series"][1][262144][3], 80)
        data = compare(raw.replace("97.0000", "97.0100"))
        self.assertEqual(data[4]["dense"]["selected"], 0)

    def test_reject_incomplete_or_reordered_evidence(self):
        raw = fixture()
        for corrupted in (
            raw[:-1],
            raw + "\n" + raw,
            raw.replace("width=8", "width=7", 1),
            raw.replace("keys=48", "keys=49", 1),
            raw.replace("mode=2", "mode=3", 1),
            raw.replace("run=9", "run=10", 1),
            raw.replace("100.0000", "0.0000", 1),
            raw.replace("100.0000", "nan", 1),
            raw.replace("100.0000", "7" * 400 + ".0000", 1),
        ):
            with self.assertRaises(ValueError):
                compare(corrupted)


if __name__ == "__main__":
    unittest.main()
