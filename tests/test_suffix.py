import unittest

from suffix import compare


def example(context):
    rows = []
    for pos in (128, 4096, 32768, 262144, context - 1):
        for shape in (1, 2):
            for run in range(9):
                # The unrecorded warmup starts with the reference. The first
                # recorded pair starts with the parallel graph.
                for version in ((1, 0) if run % 2 == 0 else (0, 1)):
                    us = (10.0, 7.5)[version] if run != 1 else 10000.0
                    rows.append(
                        f"pos={pos} shape={shape} run={run} parallel={version} us={us:.4f}"
                    )
    rows.append(
        f"MTP suffix: 126 cases exact at context {context}; scores, history, rollback and replay OK"
    )
    return "\n".join(rows)


class Suffix(unittest.TestCase):
    def test_graph_times(self):
        for context in (270336, 524288, 1048576):
            report = compare(example(context), context)
            self.assertEqual(len(report), 5)
            for cases in report.values():
                self.assertEqual(set(cases), {"repeated", "varied"})
                for row in cases.values():
                    self.assertEqual(row["serial_us"], 10)
                    self.assertEqual(row["parallel_us"], 7.5)
                    self.assertAlmostEqual(row["saved_pct"], 25)

    def test_bad_evidence(self):
        body = example(1048576)
        for damaged in (
            body + "\n" + body,
            body.split("\n", 1)[1],
            body.replace("parallel=1", "parallel=0", 1),
            "\n".join([*body.splitlines()[1::-1], *body.splitlines()[2:]]),
            body.replace("us=10.0000", "us=0.0000", 1),
            body.replace("us=10.0000", "us=inf", 1),
            body.replace("126 cases", "125 cases"),
            body.replace("1048575", "1048576"),
            body.replace("rollback", "failure"),
            example(524288),
            body.replace("shape=2", "shape=1", 1),
        ):
            with self.assertRaises(ValueError):
                compare(damaged, 1048576)
        with self.assertRaises(ValueError):
            compare(example(999999), 999999)


if __name__ == "__main__":
    unittest.main()
