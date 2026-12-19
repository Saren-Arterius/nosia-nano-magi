"""Reconcile the rescoring graphs across batch sizes and candidate overlaps."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

SUCCESS = "Rescore: 8 widths, 4 lists, 3 overlaps; exact logits, ties, EOS, invalid and nonfinite"


def compare(text):
    rows = text.splitlines()
    if len(rows) != 1729 or rows[-1] != SUCCESS:
        raise ValueError("incomplete projection test")
    it = iter(rows)
    report = {}
    for n in range(1, 9):
        series = [{}, {}]
        for overlap in (0, 50, 100):
            samples = [[] for _ in range(6)]
            for run in range(12):
                for step in range(6):
                    m = (step + run) % 6
                    key = f"n={n} overlap={overlap} run={run} mode={m} us="
                    row = next(it)
                    value = row[len(key) :]
                    if not (
                        row.startswith(key)
                        and re.fullmatch(r"[0-9]{1,10}\.[0-9]{4}", value)
                        and float(value) > 0
                    ):
                        raise ValueError(f"invalid trial at {key}")
                    samples[m].append(float(value))
            for i, group in enumerate(series):
                group[overlap] = [median(x[6 * i : 6 * i + 6]) for x in samples]
        minimum = [
            min(
                100 * (1 - costs[m] / costs[0])
                for group in series
                for costs in group.values()
            )
            for m in range(6)
        ]
        best = max(range(6), key=minimum.__getitem__)
        report[n] = {
            "minimum_pct": minimum,
            "series_us": series,
            "selected": best if minimum[best] >= 3 - 1e-9 else 0,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    print(
        json.dumps(
            compare(parser.parse_args().log.read_text()), indent=2, allow_nan=False
        )
    )
