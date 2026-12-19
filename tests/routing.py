"""Recompute expert routing timings for two independent kernel size ranges."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

VARIANTS = (0, 32, 128, 512)
DECODE = tuple(range(1, 9))
PREFILL = (2048, 4096)


def summarize(log):
    rows = {}
    lines = log.splitlines()
    if len(lines) != 481 or lines[-1] != (
        "Routing: 56268 rows exact; top ten IDs, FP32 weights, ties and sticky errors OK"
    ):
        raise ValueError("incomplete routing trial")
    it = iter(lines)
    for n in DECODE + PREFILL:
        times = {v: [] for v in VARIANTS}
        for r in range(12):
            for i in range(4):
                v = VARIANTS[(i + r) % 4]
                tag = f"rows={n} run={r} threads={v} us="
                line = next(it)
                value = line[len(tag) :]
                if not (
                    line.startswith(tag)
                    and re.fullmatch(r"[0-9]+\.[0-9]{4}", value)
                    and 0 < float(value) < math.inf
                ):
                    raise ValueError(f"invalid trial: {tag}")
                times[v].append(float(value))
        base = median(times[0])
        rows[n] = {
            v: {"us": median(group), "saved_pct": 100 * (1 - median(group) / base)}
            for v, group in times.items()
        }

    def select(group):
        # A tie, or a regression at any size, favors the original implementation.
        return max(VARIANTS, key=lambda v: min(rows[n][v]["saved_pct"] for n in group))

    return {
        "rows": rows,
        "decode_threads": select(DECODE),
        "prefill_threads": select(PREFILL),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.log.read_text()), indent=2, allow_nan=False))
    except (OSError, ValueError) as err:
        parser.error(str(err))
