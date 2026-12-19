"""Verify complete, rotated measurements across session and snapshot layouts."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

SUCCESS = "Mixer: 20 batch layouts, 4 layers; exact QKV, gate, dt, beta, history and snapshots"


def compare(text):
    rows = text.splitlines()
    if len(rows) != 1001 or rows[-1] != SUCCESS:
        raise ValueError("incomplete mixer sweep")
    it = iter(rows)
    report = {}
    for batch in range(1, 9):
        series = [{}, {}]
        for span in (0, 1, 2):
            if span and batch % span:
                continue
            samples = [[] for _ in range(5)]
            for run in range(10):
                for step in range(5):
                    m = (run + step) % 5
                    key = f"batch={batch} span={span} run={run} mode={m} us="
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
                group[span] = [median(x[5 * i : 5 * i + 5]) for x in samples]
        minimum = [
            min(
                100 * (1 - times[m] / times[0])
                for group in series
                for times in group.values()
            )
            for m in range(5)
        ]
        best = max(range(5), key=minimum.__getitem__)
        report[batch] = {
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
