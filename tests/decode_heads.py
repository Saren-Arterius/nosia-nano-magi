"""Reconcile the dense and mixed attention graph trials separately."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

LENGTHS = {"dense": (48, 192, 512, 1024, 2048), "mixed": (4096, 32768, 262144)}
MODES = 10
SUCCESS = "Decode heads: 8 widths, 8 lengths, 10 modes; scores and outputs exact"


def compare(text):
    rows = text.splitlines()
    if len(rows) != 8 * 8 * 10 * MODES + 1 or rows[-1] != SUCCESS:
        raise ValueError("incomplete decode trial")
    lines = iter(rows)
    output = {}
    for width in range(1, 9):
        output[width] = {}
        for graph, lengths in LENGTHS.items():
            series = [{}, {}]
            for keys in lengths:
                samples = [[] for _ in range(MODES)]
                for run in range(10):
                    for j in range(MODES):
                        mode = (j + run) % MODES
                        tag = f"width={width} keys={keys} run={run} mode={mode} us="
                        line = next(lines)
                        if not line.startswith(tag):
                            raise ValueError(f"unexpected sample order: {tag}")
                        value = line[len(tag) :]
                        if not re.fullmatch(r"[0-9]+\.[0-9]{4}", value) or not (
                            0 < float(value) < math.inf
                        ):
                            raise ValueError(f"invalid timing: {tag}")
                        samples[mode].append(float(value))
                for i, batch in enumerate(series):
                    batch[keys] = [median(v[i * 5 : i * 5 + 5]) for v in samples]
            savings = [
                min(100 * (1 - v[mode] / v[0]) for s in series for v in s.values())
                for mode in range(MODES)
            ]
            best = max(range(MODES), key=savings.__getitem__)
            output[width][graph] = {
                "series": series,
                "minimum_pct": savings,
                "selected": best if savings[best] >= 3 else 0,
            }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.log.read_text()), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))
