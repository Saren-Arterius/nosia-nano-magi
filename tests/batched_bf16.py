"""Verify the CUDA graph trial for the BF16 router and latent projections."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

TILES = (0, 1, 2, 4, 8)


def compare(text):
    rows = text.splitlines()
    if len(rows) != 401 or rows[-1] != (
        "BF16 routing and latent projections: 10027008 values exact; CPU, graph replay, batches 1..8 OK"
    ):
        raise ValueError("incomplete projection test")
    report = {}
    it = iter(rows)
    for batch in range(1, 9):
        samples = {tile: [] for tile in TILES}
        for r in range(10):
            for i in range(5):
                tile = TILES[(i + r) % 5]
                tag = f"batch={batch} run={r} tile={tile} us="
                line = next(it)
                value = line[len(tag) :]
                if not (
                    line.startswith(tag)
                    and re.fullmatch(r"[0-9]+\.[0-9]{4}", value)
                    and 0 < float(value) < math.inf
                ):
                    raise ValueError(f"invalid sample: {tag}")
                samples[tile].append(float(value))

        # Tiles larger than Batch instantiate the same kernel as Batch.
        # Select the first such measurement once, independent of timing.
        candidates = TILES[: 1 + next(i for i, v in enumerate(TILES) if v >= batch)]
        times = {tile: median(values) for tile, values in samples.items()}
        savings = {
            tile: [
                100
                * (1 - median(samples[tile][i : i + 5]) / median(samples[0][i : i + 5]))
                for i in (0, 5)
            ]
            for tile in candidates
        }
        selected = max(candidates, key=lambda v: min(savings[v]))
        report[batch] = {
            "median_us": times,
            "series_saved_pct": savings,
            "selected": selected,
            "saved_pct": 100 * (1 - times[selected] / times[0]),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.log.read_text()), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
