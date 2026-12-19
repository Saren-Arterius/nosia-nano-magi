"""Recompute the standalone NVFP4 activation packing experiment."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

CASES = {"gate": 1536, "input": 3072, "attention": 4096, "shared": 4096, "dense": 12288}
LANES = (0, 1, 2, 4, 8)
SUCCESS = "NVFP4: 418110336 packed bytes exact; BF16, MXFP8, activation, scale padding and CUDA graphs OK"


def analyze(text):
    rows = text.splitlines()
    if len(rows) != 501 or rows[-1] != SUCCESS:
        raise ValueError("incomplete NVFP4 packing experiment")
    it = iter(rows)
    series = [{}, {}]
    for n in (2048, 4096):
        for group in series:
            group[n] = {}
        for case, width in CASES.items():
            samples = {k: [] for k in LANES}
            for run in range(10):
                for j in range(5):
                    k = LANES[(run + j) % 5]
                    tag = f"rows={n} width={width} case={case} run={run} lanes={k} us="
                    line = next(it)
                    value = line[len(tag) :]
                    if not (
                        line.startswith(tag)
                        and re.fullmatch(r"[0-9]{1,10}\.[0-9]{4}", value)
                        and float(value) > 0
                    ):
                        raise ValueError("invalid packing sample: " + tag)
                    samples[k].append(float(value))
            for i, group in enumerate(series):
                group[n][case] = {
                    k: median(data[5 * i : 5 * i + 5]) for k, data in samples.items()
                }
    # One launch geometry per use, including both 4096-wide paths separately.
    worst = {}
    selected = {}
    for case in CASES:
        worst[case] = {
            k: min(
                100 * (1 - values[case][k] / values[case][0])
                for group in series
                for values in group.values()
            )
            for k in LANES
        }
        selected[case] = max(LANES, key=worst[case].get)
    return {"series": series, "worst_saved_pct": worst, "selected": selected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.log.read_text()), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
