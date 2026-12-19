"""Choose one MXFP4 grid from an isolated sweep and check cold-prefill trials."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from performance import PREFILL, REFERENCE, canonical, digest, require, validate

GRIDS = (4, 8, 16, 8, 16, 32, 64, 16, 16, 16)
TILES = (255, 512, 1024, 2048, 4096)
EXPERIMENTS = (1, 2, 5, 6, 7, 8, 9)


def grids(text):
    lines = text.splitlines()
    if lines and lines[-1] == (
        "Parallel route grouping: identical W1 and W2 at 1024, 2048 and 4096 rows"
    ):
        lines.pop()
    require(
        len(lines) == 501
        and lines[-1]
        == "MXFP4 prefill: exact W1 bytes, scales and W2 outputs on full and partial tiles",
        "expected the full sweep and a successful comparison",
    )
    it = iter(lines)
    times = {}
    for n in TILES:
        runs = [[] for _ in GRIDS]
        for r in range(10):
            for j in range(10):
                v = (r + j) % 10
                prefix = (
                    f"rows={n} run={r} variant={v} width={32 if v in (3, 4) else 16} "
                    f"grid={GRIDS[v]} linear={int(v in (7, 9))} vector={int(v in (8, 9))} ms="
                )
                line = next(it)
                require(line.startswith(prefix), "missing or misordered grid trial")
                value = line[len(prefix) :]
                require(
                    re.fullmatch(r"[0-9]+\.[0-9]{4}", value)
                    and 0 < float(value) < math.inf,
                    "invalid GPU timing",
                )
                runs[v].append(float(value))
        times[n] = [median(run) for run in runs]
    # Keep tile width 16 for the first full-model comparison. Rank by
    # the smaller gain across the two tile counts used by both prompts.
    gain = {
        v: min(100 * (times[n][0] / times[n][v] - 1) for n in (2048, 4096))
        for v in EXPERIMENTS
    }
    return {
        "selected": max(gain, key=gain.get),
        "worst_gain_pct": gain,
        "median_ms": times,
    }


def read(text):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate trial field")
        return dict(pairs)

    finished = False
    prompts, trials = [], []
    for line in text.splitlines():
        if line.startswith("test result:"):
            require(
                not finished
                and line.startswith("test result: ok. 1 passed; 0 failed; 0 ignored;"),
                "unsuccessful test",
            )
            finished = True
        line = line.removeprefix("test gpu_tests::gpu_grouped_prefill ... ")
        line = line.removeprefix("test gpu_tests::grouped_prompt_ids ... ")
        tag, _, payload = line.partition(" ")
        if tag in ("tide", "prefill"):
            require(not finished, "trailing trial")
            (prompts if tag == "tide" else trials).append(
                json.loads(payload, object_pairs_hook=unique)
            )
    require(finished, "missing test outcome")
    return prompts, trials


def check_prompts(prompts, reference):
    validate(reference, set())
    require(
        reference["version"] == REFERENCE and reference["variant"] == "default",
        "expected 7.3 reference",
    )
    require(len(prompts) == len(PREFILL), "expected two prompts")
    for (name, n), ids in zip(PREFILL.items(), prompts, strict=True):
        spec = reference["settings"]["workloads"][name]
        require(
            isinstance(ids, list)
            and len(ids) == n
            and all(type(i) is int and 0 <= i < 262144 for i in ids)
            and digest(canonical(ids)) == spec["prompt_sha256"],
            f"{name}: prompt differs from HTTP benchmark",
        )
    return {n: reference["warmup"][name]["text"] for name, n in PREFILL.items()}


def compare(rows, variant, expected):
    require(
        variant in EXPERIMENTS and len(rows) == 96, "incomplete trial or invalid grid"
    )
    results = []
    tokens = {}
    it = iter(rows)
    policies = [
        ("base", 0, False),
        ("fused", 0, True),
        ("grid", variant, False),
        ("both", variant, True),
    ]
    for s in (0, 1):
        samples = {n: {name: [] for name, _, _ in policies} for n in PREFILL.values()}
        for run in range(6):
            for name, grid, fused in reversed(policies) if s else policies:
                for n in PREFILL.values():
                    row = next(it)
                    require(
                        isinstance(row, dict)
                        and all(
                            type(row.get(field)) is int
                            for field in ("series", "run", "variant", "prompt")
                        )
                        and (row["series"], row["run"], row["variant"], row["prompt"])
                        == (s, run, grid, n)
                        and row.get("fused") is fused,
                        "wrong order, grid or packing",
                    )
                    ids = row.get("ids")
                    require(
                        isinstance(ids, list)
                        and len(ids) == 8
                        and all(
                            type(i) is int and 0 <= i < 262144 and i != 2 for i in ids
                        )
                        and ids == tokens.setdefault(n, ids)
                        and row.get("text") == expected[n],
                        "raw token IDs or reference text differ",
                    )
                    seconds = row.get("seconds")
                    require(
                        type(seconds) in (float, int) and 1e-9 < seconds < math.inf,
                        "invalid prefill time",
                    )
                    if run:
                        samples[n][name].append(seconds)
        results.append(
            {
                n: {
                    name: {
                        "seconds": median(times),
                        "tokens_s": n / median(times),
                        "gain_pct": 100 * (median(cases["base"]) / median(times) - 1),
                    }
                    for name, times in cases.items()
                }
                for n, cases in samples.items()
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--reference", type=Path)
    options = parser.parse_args()
    if not options.grids and not options.log:
        parser.error("supply a grid sweep or a Rust log")
    report = {}
    try:
        if options.grids:
            report.update(grids(options.grids.read_text()))
        if options.log:
            require(options.reference, "--log requires --reference")
            prompts, trials = read(options.log.read_text())
            expected = check_prompts(prompts, json.loads(options.reference.read_text()))
            report["matched_prompts"] = list(expected)
            if options.grids:
                report["series"] = compare(trials, report["selected"], expected)
            else:
                require(not trials, "full trial logs also require --grids")
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))
