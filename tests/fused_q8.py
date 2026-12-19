"""Reconcile graph timings for fused activation, MXFP8 and Q8 quantization."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

CASES = ("shared", "dense", "attention", "norm", "fusion")
MODES = range(6)
MARKER = (
    "Fused Q8: 384860160 packed bytes and 6013440 FP32 scales exact, graph replay OK"
)


def rotation(lines, batch, name):
    samples = {mode: [] for mode in MODES}
    for run in range(12):
        for j in MODES:
            mode = (run + j) % 6
            tag = f"batch={batch} case={name} run={run} mode={mode} us="
            line = next(lines)
            value = line[len(tag) :]
            if not (
                line.startswith(tag)
                and re.fullmatch(r"[0-9]{1,10}\.[0-9]{5}", value)
                and float(value) > 0
            ):
                raise ValueError("invalid Q8 timing: " + tag)
            samples[mode].append(float(value))
    return [{mode: median(samples[mode][i : i + 6]) for mode in MODES} for i in (0, 6)]


def select(cases):
    saved = {
        mode: min(
            100 * (1 - series[mode] / series[0])
            for case in cases.values()
            for series in case
        )
        for mode in MODES
    }
    return {
        "selected": max(MODES, key=saved.get),
        "min_saved_pct": saved,
        "series_us": cases,
    }


def summarize(text):
    log = text.splitlines()
    if len(log) != 2881 or log[-1] != MARKER:
        raise ValueError("incomplete Q8 comparison")
    lines = iter(log)
    cases = {name: {} for name in CASES}
    for batch in range(1, 9):
        for name in CASES:
            cases[name][batch] = rotation(lines, batch, name)
    return {name: select(rows) for name, rows in cases.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.log.read_text()), indent=2, allow_nan=False))
    except (OSError, ValueError) as err:
        parser.error(str(err))
