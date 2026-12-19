import json
import unittest

import grouped


def fixture():
    return [
        f"rows={n} run={run} variant={v} width={32 if v in (3, 4) else 16} "
        f"grid={(4, 8, 16, 8, 16, 32, 64, 16, 16, 16)[v]} "
        f"linear={int(v in (7, 9))} vector={int(v in (8, 9))} ms={10 - v / 10:.4f}"
        for n in (255, 512, 1024, 2048, 4096)
        for run in range(10)
        for i in range(10)
        for v in [(run + i) % 10]
    ] + [
        "MXFP4 prefill: exact W1 bytes, scales and W2 outputs on full and partial tiles"
    ]


def records():
    for s in (0, 1):
        for run in range(6):
            for policy in range(4) if not s else reversed(range(4)):
                for n in (4096, 32768):
                    yield {
                        "series": s,
                        "run": run,
                        "variant": 9 if policy >= 2 else 0,
                        "fused": bool(policy % 2),
                        "prompt": n,
                        "seconds": n / (1 if run == 0 else 5000 + 100 * policy),
                        "text": "four" if n == 4096 else "large",
                        "ids": [1000 + n] * 8,
                    }


class GroupTests(unittest.TestCase):
    def test_exact_route_marker_does_not_change_the_historical_sweep(self):
        baseline = "\n".join(fixture())
        marker = "Parallel route grouping: identical W1 and W2 at 1024, 2048 and 4096 rows"
        full = baseline + "\n" + marker
        self.assertEqual(grouped.grids(full), grouped.grids(baseline))
        for bad in (full[:-1], full + "\n" + marker, marker + "\n" + baseline):
            with self.assertRaises(ValueError):
                grouped.grids(bad)

    def test_select_by_slower_of_two_improvements(self):
        lines = fixture()
        self.assertEqual(grouped.grids("\n".join(lines))["selected"], 9)
        skew = [
            row.replace("ms=9.1000", "ms=10.1000") if "rows=2048" in row else row
            for row in lines
        ]
        self.assertEqual(grouped.grids("\n".join(skew))["selected"], 8)
        for wrong in (
            lines[:-1],
            lines[1:],
            [*lines, lines[0]],
            lines[::-1],
            [lines[0].replace("grid=4", "grid=16"), *lines[1:]],
            [lines[0].replace("ms=10.0000", "ms=0.0000"), *lines[1:]],
        ):
            with self.assertRaises(ValueError):
                grouped.grids("\n".join(wrong))

    def test_isolated_warmups_and_controls(self):
        rows = list(records())
        result = grouped.compare(rows, 9, {4096: "four", 32768: "large"})
        for series in result:
            for n in (4096, 32768):
                self.assertAlmostEqual(series[n]["both"]["tokens_s"], 5300)
                self.assertAlmostEqual(series[n]["both"]["gain_pct"], 6)
                self.assertAlmostEqual(series[n]["grid"]["gain_pct"], 4)
        for change in (
            {"seconds": 0.0},
            {"seconds": float("nan")},
            {"ids": [1] * 8},
            {"text": "different"},
            {"variant": 5},
            {"fused": 0},
            {"series": True},
            {"prompt": 4096},
            {"run": 1},
        ):
            wrong = [*rows[:-1], {**rows[-1], **change}]
            with self.assertRaises(ValueError):
                grouped.compare(wrong, 9, {4096: "four", 32768: "large"})
        for wrong in (rows[:-1], rows + rows, rows[::-1]):
            with self.assertRaises(ValueError):
                grouped.compare(wrong, 9, {4096: "four", 32768: "large"})

    def test_complete_log_required(self):
        outcome = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;"
        line = "prefill " + json.dumps(next(records()))
        valid = f"test gpu_tests::gpu_grouped_prefill ... {line}\n{outcome}\n"
        self.assertEqual(grouped.read(valid)[1], [next(records())])
        for wrong in (
            line,
            valid + valid,
            valid + line,
            valid.replace("1 passed", "0 passed"),
            valid.replace('"run": 0', '"run": 0, "run": 0'),
        ):
            with self.assertRaises(ValueError):
                grouped.read(wrong)


if __name__ == "__main__":
    unittest.main()
