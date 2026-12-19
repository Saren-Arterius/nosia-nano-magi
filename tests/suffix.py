"""Verify the standalone history-search test and summarize CUDA graph timings."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

CONTEXTS = (270336, 524288, 1048576)


def compare(text, context):
    rows = text.splitlines()
    if (
        context not in CONTEXTS
        or len(rows) != 181
        or rows[-1]
        != (
            f"MTP suffix: 126 cases exact at context {context}; scores, history, rollback and replay OK"
        )
    ):
        raise ValueError("incomplete or incorrect suffix comparison")
    it = iter(rows)
    output = {}
    for pos in (128, 4096, 32768, 262144, context - 1):
        cases = output[pos] = {}
        for shape, name in enumerate(("repeated", "varied"), 1):
            samples = [[], []]
            for run in range(9):
                # Match test_suffix.cu: warmup (-1) is the reference-first pair.
                for version in ((run + 1) % 2, run % 2):
                    tag = f"pos={pos} shape={shape} run={run} parallel={version} us="
                    row = next(it)
                    value = row[len(tag) :]
                    if not (
                        row.startswith(tag)
                        and re.fullmatch(r"[0-9]+\.[0-9]{4}", value)
                        and 0 < float(value) < math.inf
                    ):
                        raise ValueError(f"invalid sample: {tag}")
                    samples[version].append(float(value))
            serial, parallel = map(median, samples)
            cases[name] = {
                "serial_us": serial,
                "parallel_us": parallel,
                "saved_pct": 100 * (1 - parallel / serial),
            }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--context", type=int, choices=CONTEXTS, required=True)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                compare(args.log.read_text(), args.context), indent=2, allow_nan=False
            )
        )
    except (OSError, ValueError) as err:
        parser.error(str(err))
