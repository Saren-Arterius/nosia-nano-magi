"""Reconcile fused mixer gate and NVFP4 packing timings."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

SUCCESS = "Mixer gate: 8 shapes, 3 inputs, 4 fused modes, BF16 and NVFP4 exact"


def analyze(text):
    rows = text.splitlines()
    if len(rows) != 201 or rows[-1] != SUCCESS:
        raise ValueError("incomplete mixer gate test")
    it = iter(rows)
    series = [{}, {}]
    for n in (256, 1024, 2048, 4096):
        samples = [[] for _ in range(5)]
        for run in range(10):
            for j in range(5):
                mode = (j + run) % 5
                label = f"rows={n} run={run} mode={mode} us="
                line = next(it)
                value = line[len(label) :]
                if not (
                    line.startswith(label)
                    and re.fullmatch(r"[0-9]{1,10}\.[0-9]{4}", value)
                    and float(value) > 0
                ):
                    raise ValueError("invalid mixer gate measurement: " + label)
                samples[mode].append(float(value))
        for i, group in enumerate(series):
            group[n] = [median(values[5 * i : 5 * i + 5]) for values in samples]
    worst = [
        min(100 * (1 - s[n][k] / s[n][0]) for s in series for n in (2048, 4096))
        for k in range(5)
    ]
    best = max(range(5), key=worst.__getitem__)
    return {
        "series": series,
        "worst_saved_pct": worst,
        "selected": best if worst[best] >= 3 else 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.log.read_text()), indent=2, allow_nan=False))
