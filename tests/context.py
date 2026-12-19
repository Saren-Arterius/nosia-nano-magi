"""Reconcile the 512K and 1M GPU boundary test logs without loading a model."""

import argparse
import json
import math
import re
import unittest
from pathlib import Path

LONG = 524288
PAGED = 1048576
PHASES = ("load", "target", "prefill", "fork", "decode")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse(text, context, limit):
    def unique(pairs):
        fields = dict(pairs)
        require(len(fields) == len(pairs), "duplicate field")
        return fields

    lines = text.splitlines()
    outcomes = [line for line in lines if line.startswith("test result:")]
    require(
        len(outcomes) == 1
        and outcomes[0].startswith("test result: ok. 1 passed; 0 failed; 0 ignored;"),
        "expected one successful Rust test",
    )
    phases = {}
    record = None
    pid = None
    test = "gpu_matched_512k" if context != limit else "gpu_context_boundary"
    done = False
    for line in lines:
        if line.startswith("test result:"):
            done = True
        # With one test thread, libtest may print its status prefix on
        # the same line as the first stderr sample.
        line = line.removeprefix(f"test gpu_tests::{test} ... ")
        tag, _, payload = line.partition(" ")
        if tag not in ("memory", "boundary"):
            continue
        require(not done and record is None, "misordered boundary evidence")
        row = json.loads(payload, object_pairs_hook=unique)
        require(isinstance(row, dict), "malformed reading")
        if pid is None:
            pid = row.get("pid")
        require(
            type(row.get("pid")) is int
            and row["pid"] == pid > 0
            and type(row.get("context")) is int
            and row.get("context") == context,
            "mixed context or process",
        )
        if tag == "boundary":
            record = row
            continue
        phase = row.get("phase")
        require(phase in PHASES and phase not in phases, "unexpected phase")
        seconds = row.get("elapsed_s")
        require(
            type(seconds) in (float, int) and 1e-9 <= seconds < math.inf,
            "invalid elapsed time",
        )
        for key in (
            "samples",
            "gpu_samples",
            "min_swap_free_kib",
            "min_available_kib",
            "peak_process_mib",
        ):
            require(
                type(row.get(key)) is int
                and row[key] >= (0 if key == "min_swap_free_kib" else 1),
                f"invalid {key}",
            )
        require(
            row["samples"] >= 2
            and row["gpu_samples"] <= row["samples"]
            and (phase == "load" or row["gpu_samples"] == row["samples"]),
            "incomplete memory evidence",
        )
        phases[phase] = row
    require(record is not None and tuple(phases) == PHASES, "incomplete test")
    require(
        all(type(record.get(k)) is int for k in ("limit", "prompt_tokens", "sessions"))
        and record.get("limit") == limit
        and record.get("prompt_tokens") == limit - 32
        and record.get("sessions") == 2,
        "unexpected test dimensions",
    )
    ids = record.get("ids")
    require(
        isinstance(ids, list)
        and len(ids) == 32
        and all(type(i) is int and 0 <= i < 262144 and i != 2 for i in ids),
        "invalid raw tokens",
    )
    answer = record.get("answer")
    require(
        isinstance(answer, str) and re.match(r"\s*BLUE-48217(?![\w-])", answer),
        "incorrect archive code",
    )
    drafted, accepted = record.get("drafts"), record.get("accepted")
    # Two equal rows, 31 decode intervals each. Only the last step can
    # be unpaired, if a single interval remains in each row.
    require(
        type(drafted) is type(accepted) is int
        and drafted > 0
        and 0 <= accepted <= drafted
        and drafted % 2 == accepted % 2 == 0
        and drafted + accepted in (60, 62),
        "inconsistent MTP counts",
    )
    return {
        "phases": phases,
        # A unified-memory machine reports the same physical memory through
        # several interfaces. Do not combine process and host readings.
        "peak_process_mib": max(p["peak_process_mib"] for p in phases.values()),
        "min_available_kib": min(p["min_available_kib"] for p in phases.values()),
        "min_swap_free_kib": min(p["min_swap_free_kib"] for p in phases.values()),
        "decode_intervals_per_session": len(ids) - 1,
        "prompt_tokens_s": (limit - 32) / phases["prefill"]["elapsed_s"],
        "aggregate_decode_tokens_s": 62 / phases["decode"]["elapsed_s"],
        "mtp_acceptance": accepted / drafted,
        "boundary": record,
    }


def compare(long, matched, full):
    base = parse(long, LONG, LONG)
    paged = parse(matched, PAGED, LONG)
    largest = parse(full, PAGED, PAGED)
    for key in ("ids", "answer"):
        require(
            base["boundary"][key] == paged["boundary"][key],
            f"512K {key} mismatch",
        )
    return {
        "long_512k": base,
        "paged_512k": paged,
        "paged_1m": largest,
        "matched_prefill_change_pct": 100
        * (paged["prompt_tokens_s"] / base["prompt_tokens_s"] - 1),
        "matched_decode_change_pct": 100
        * (paged["aggregate_decode_tokens_s"] / base["aggregate_decode_tokens_s"] - 1),
    }


def self_test():
    test = unittest.TestCase()

    def log(context, limit, *, pid=124):
        readings = []
        for phase in ("load", "target", "prefill", "fork", "decode"):
            sample = {
                "context": context,
                "phase": phase,
                "pid": pid,
                "elapsed_s": 2.0,
                "min_available_kib": 10000000,
                "min_swap_free_kib": 0,
                "peak_process_mib": 88000,
                "samples": 5,
                "gpu_samples": 4 if phase == "load" else 5,
            }
            readings.append("memory " + json.dumps(sample))
        record = {
            "context": context,
            "pid": pid,
            "limit": limit,
            "prompt_tokens": limit - 32,
            "ids": list(range(1024, 1056)),
            "drafts": 40,
            "accepted": 20,
            "sessions": 2,
            "answer": "BLUE-48217\n",
        }
        readings.extend(
            [
                "boundary " + json.dumps(record),
                "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 142 filtered out; finished in 9.18s",
            ]
        )
        return "\n".join(readings)

    base = log(524288, 524288)
    matched = log(1048576, 524288)
    full = log(1048576, 1048576)
    result = compare(base, matched, full)
    test.assertEqual(
        compare("test gpu_tests::gpu_context_boundary ... " + base, matched, full),
        result,
    )
    test.assertEqual(result["paged_1m"]["prompt_tokens_s"], 524272)
    test.assertEqual(result["paged_512k"]["aggregate_decode_tokens_s"], 31)
    test.assertEqual(result["long_512k"]["mtp_acceptance"], 0.5)
    test.assertEqual(result["matched_prefill_change_pct"], 0.0)
    test.assertEqual(result["paged_1m"]["phases"]["fork"]["peak_process_mib"], 88000)
    test.assertEqual(result["paged_1m"]["peak_process_mib"], 88000)
    test.assertEqual(result["paged_512k"]["min_available_kib"], 10000000)
    test.assertEqual(result["paged_512k"]["min_swap_free_kib"], 0)
    test.assertEqual(result["paged_512k"]["decode_intervals_per_session"], 31)
    test.assertEqual(result["paged_512k"]["prompt_tokens_s"], 262128)
    varied = matched.replace(
        '"peak_process_mib": 88000', '"peak_process_mib": 89000', 1
    )
    varied = varied.replace(
        '"min_available_kib": 10000000', '"min_available_kib": 1', 1
    )
    varied = varied.replace('"elapsed_s": 2.0', '"elapsed_s": 3.0', 3)
    changed = compare(base, varied, full)
    test.assertEqual(changed["paged_512k"]["peak_process_mib"], 89000)
    test.assertEqual(changed["paged_512k"]["min_available_kib"], 1)
    test.assertAlmostEqual(changed["matched_prefill_change_pct"], -100 / 3)
    test.assertEqual(changed["matched_decode_change_pct"], 0)
    for bad in (
        base,
        full,
        matched.replace("1055]", "1056]"),
        matched.replace("BLUE-48217", "BLUE-482170"),
        matched.replace('"drafts": 40', '"drafts": 0'),
        matched.replace('"sessions": 2', '"sessions": 2.0'),
        matched.replace('"context": 1048576', '"context": 1048576.0'),
        matched.replace('"limit": 524288', '"limit": 524288.0'),
        matched.replace('"prompt_tokens": 524256', '"prompt_tokens": 524256.0'),
        matched.replace('"samples": 5', '"samples": 1')
        .replace('"gpu_samples": 5', '"gpu_samples": 1')
        .replace('"gpu_samples": 4', '"gpu_samples": 1'),
        "\n".join([matched.splitlines()[-1], *matched.splitlines()[:-1]]),
        matched.replace('"accepted": 20', '"accepted": 44'),
        matched.replace('"elapsed_s": 2.0', '"elapsed_s": NaN'),
        matched.replace('"min_available_kib": 10000000', '"min_available_kib": -1'),
        matched.replace('"gpu_samples": 5', '"gpu_samples": 4'),
        matched.replace('"pid": 124', '"pid": 999', 1),
        matched.replace('"prompt_tokens": 524256', '"prompt_tokens": 524255'),
        matched.replace('"drafts": 40', '"drafts": 40, "drafts": 40'),
        matched.replace('"elapsed_s": 2.0', '"elapsed_s": 5e-324'),
        matched.replace('"peak_process_mib": 88000', '"peak_process_mib": 0'),
        matched.replace("memory ", "", 1),
        matched.replace("1 passed", "0 passed"),
        matched + "\n" + matched,
    ):
        with test.assertRaises(ValueError):
            compare(base, bad, full)
    with test.assertRaises(ValueError):
        compare(base, matched, full.replace("1024, 1025", "2, 1025"))
    print("context comparison self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument(
        "--compare", nargs=3, type=Path, metavar=("LONG", "MATCHED", "FULL")
    )
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        try:
            report = compare(*(path.read_text() for path in args.compare))
            print(json.dumps(report, indent=2, allow_nan=False))
        except (OSError, ValueError, OverflowError) as error:
            parser.error(str(error))
