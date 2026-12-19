"""Recompute sparse probability-value timings for 64-row prefill tiles."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

KEYS = (4096, 32768, 262144)
WARPS = (0, 1, 2, 4, 8)


def summarize(text):
    rows = text.splitlines()
    if len(rows) != 151 or rows[-1] != (
        "Sparse PV: 10616832 FP32 values exact; uniform and varied inputs, graph replay OK"
    ):
        raise ValueError("incomplete sparse PV trial")
    series = [{}, {}]
    it = iter(rows)
    for keys in KEYS:
        samples = {w: [] for w in WARPS}
        for r in range(10):
            for i in range(5):
                w = WARPS[(r + i) % 5]
                tag = f"keys={keys} rows=64 run={r} warps={w} us="
                line = next(it)
                value = line[len(tag) :]
                if not (
                    line.startswith(tag)
                    and re.fullmatch(r"[0-9]+\.[0-9]{4}", value)
                    and 0 < float(value) < math.inf
                ):
                    raise ValueError(f"invalid sample: {tag}")
                samples[w].append(float(value))
        for i, group in enumerate(series):
            group[keys] = {w: median(v[5 * i : 5 * i + 5]) for w, v in samples.items()}
    # Keep one geometry across all contexts and both rotations.
    saved = {
        w: min(
            100 * (1 - section[w] / section[0])
            for group in series
            for section in group.values()
        )
        for w in WARPS
    }
    return {
        "series": series,
        "min_saved_pct": saved,
        "selected": max(WARPS, key=saved.get),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.log.read_text()), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
