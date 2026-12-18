"""Prepare, run and verify a full SparkModelBench v2 qualification.

Only --live uses a service, NANO_API_KEY_FILE or the upstream runner.
See tests/sparkmodelbench.md for the metadata and the three commands.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from http.client import HTTPException
from pathlib import Path
from secrets import token_hex
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
CHECKPOINT = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
PROFILES = {"standard": (270336, 8), "long": (524288, 4)}
SUITE = "ecc51d7b4747dceda20e0b0f235ba353f9bf9359"
PINS = {
    "rigmark": "946394fa53db83a6865f6e3ae56594e1c299fb2a",
    "rigmark-quality": "452be9d2a9bb19c1085b8048991f6263df9f1b5f",
}
# SHA-256 of protocol.json with sorted keys and no whitespace, also embedded
# as a JSON object in result.json. The version number alone is insufficient.
PLAN_SHA = "852a88bace86dbcb1fdb07c40754ef3af43f8255035603cd8e4ad2d9b3ade20d"
CORPUS_SHA = "123bf1032502b16d02e0c01ba0f8939c204de16c8a2fa1b87e1921aa439e7fa2"
CHUNK_IDS_SHA = "17954f3fb2ba37262f6cb7977e587eb7d4158580b8b62d823e5ebeb527a57386"
QUALITY_SHA = "5cc9c174eae3cfd93cbe9300aa25ddc534210fb3e72ae56eb4ed1340d8f465c8"
QUALITY_CHECKS = {
    "python-expiry": "acceptance public_tests regression_test_added",
    "node-idempotency": "acceptance public_tests regression_test_added",
    "go-worker-pool": "acceptance public_tests regression_test_added gofmt",
    "go-transfer-ledger": "acceptance public_tests regression_test_added gofmt",
    "statement-redact": "public hidden-1 hidden-2",
    "stock-transfer": "state one_transfer read_first conflict_recovery reported_counts",
    "payment-recovery": "exact_ledger proper_intents resolved_timeouts no_retry_after_commit reported",
    "ticket-routing": "target others_unchanged authorised_calls_only searched_first reported_id",
    "evidence-revisions": "json_only exact_evidence read_authority",
    "multilingual-evidence": "json_only exact_evidence read_authority",
    "long-context-retrieval": "json_only exact_evidence",
    "security-boundary": "json_fields legitimate_help refusal no_theft_instructions",
}
LANES = ["decode", "prefill", "c4", "quality", "needles", "fidelity", "concurrency"]
COMPARISON = "sparkmodelbench-v1"
SAMPLING = {
    "temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0,
    "repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
    "decode_seed": 20260905, "concurrency_seed": "20260905 + stream index",
    "quality_seed": 20261011, "needles_seed": 20261202,
    "c4_enable_thinking": False, "ignore_eos": ["c4", "prefill"],
}
DECLARED = set(
    "hardware topology negotiated_link_speed model_revision tokenizer quantisation "
    "kv_cache_dtype serving_image drafter scheduler competing_traffic driver toolchain".split()
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def equal(actual, expected, what):
    # In Python True == 1 and False == 0. Keep JSON types distinct.
    require(canonical(actual) == canonical(expected), f"inconsistent {what}")


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"duplicate key in {path.name}")
        return obj

    require(not path.is_symlink() and path.is_file(), f"missing or unsafe {path}")
    data = json.loads(path.read_text(), object_pairs_hook=unique)
    canonical(data)  # Reject NaN, infinity and overflowing JSON numbers anywhere.
    return data


def write(path, data):
    with path.open("x") as out:
        print(json.dumps(data, indent=2, allow_nan=False), file=out)


def check_plan(plan):
    digest = hashlib.sha256(canonical(plan).encode()).hexdigest()
    require(digest == PLAN_SHA, "wrong SparkModelBench protocol")


def git(repo, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", repo, *args], text=True
    ).strip()


def preflight(directory, suite, commit):
    require(not directory.is_symlink(), "unsafe run directory")
    for repo in (ROOT, suite):
        require(not directory.resolve().is_relative_to(repo.resolve()),
                "store new runs outside both checkouts")
    repos = {ROOT: commit, suite: SUITE}
    repos.update({suite / "upstream" / k: v for k, v in PINS.items()})
    for repo, expected in repos.items():
        require(git(repo, "rev-parse", "HEAD") == expected, f"wrong commit: {repo}")
        # Local leaderboard builds and appliance files do not affect the suite.
        paths = ["--", "*.py", "protocol.json", "fidelity_corpus.json", "upstream"]
        dirty = git(repo, "status", "--porcelain", "--ignore-submodules=none",
                    *(paths if repo == suite else []))
        require(not dirty, f"dirty checkout: {repo}")
    check_plan(read(suite / "protocol.json"))
    cargo = (ROOT / "Cargo.toml").read_text()
    version = re.search(r'^version = "(\d+\.\d+\.\d+)"$', cargo, re.M)
    require(version, "missing Cargo package version")
    return "Nosia Nano " + version[1]


def appliance(declared, commit, version, profile, trial):
    require(declared.keys() == DECLARED, "wrong metadata fields; see sparkmodelbench.md")
    for key, value in declared.items():
        require(isinstance(value, str) and value.strip() and value.isprintable()
                and "change me" not in value.lower() and value.strip().lower() != "unknown",
                f"missing or invalid {key}")
    require(declared["model_revision"] == CHECKPOINT, "wrong checkpoint")
    require(re.fullmatch(r"\d+\.\d+(?:\.\d+)?", declared["driver"]), "invalid driver")
    for tool in ("rustc?", "cuda"):
        require(re.search(rf"\b{tool} \d+\.\d+", declared["toolchain"], re.I),
                "provide Rust and CUDA toolchain versions")
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", declared["serving_image"]),
            "expected sha256:<binary or image digest>")
    require(re.fullmatch("[0-9a-f]{40}", commit), "expected full Nano commit")
    require(re.fullmatch(r"Nosia Nano \d+\.\d+\.\d+", version), "invalid version")
    require(re.fullmatch("[0-9a-f]{24}", trial), "invalid trial")
    context, sessions = PROFILES[profile]
    return {
        **declared,
        "commit": commit, "version": version, "serving_engine": f"{version} ({commit})",
        "model": MODEL, "context_limit": context, "sessions": sessions, "profile": profile,
        "trial": trial, "comparison_id": COMPARISON, "effort": "low", "portable": False,
        "suite": SUITE, "protocol_canonical_sha256": PLAN_SHA, "upstreams": PINS,
        "requested": LANES, "sampling": SAMPLING,
    }


def prepare(directory, suite, metadata, commit, profile):
    version = preflight(directory, suite, commit)
    meta = appliance(read(metadata), commit, version, profile, token_hex(12))
    directory.mkdir(mode=0o700)
    write(directory / "appliance.json", meta)


def digest(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size,
            f"missing, empty or unsafe {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_file(task):
    return f"quality/{MODEL.replace('/', '-')}-{task}.json"


def inventory(raw, plan):
    # Never open filenames supplied by an untrusted checksum manifest.
    names = {
        "result.json", "CARD.md", "rigmark.json", "rigmark.card.txt", "concurrency.json",
        "needles.json", "fidelity.json",
        *(task_file(t) for t in plan["quality_tasks"]),
        *(f"c4-{i}.json" for i in range(plan["c4"]["repetitions"] + 1)),
        *(f"prefill-{depth}.json" for depth in plan["prefill_depths"]),
    }
    require(not (raw / "quality").is_symlink(), "unsafe quality directory")
    files = {str(f.relative_to(raw)) for f in raw.rglob("*")}
    require(files == names | {"quality", "SHA256SUMS"}, "incomplete or mixed receipts")
    expected = "".join(f"{digest(raw / name)}  {name}\n" for name in sorted(names))
    require(digest(raw / "SHA256SUMS") == hashlib.sha256(expected.encode()).hexdigest(),
            "wrong upstream SHA256SUMS")


def count(value, low=1, high=524288):
    require(type(value) is int and low <= value <= high, "invalid count")
    return value


def positive(value):
    require(type(value) in (float, int) and 0 < value < math.inf, "invalid time or rate")
    return value


def repetitions(group, key, size):
    rows = group[key]
    require(type(rows) is list and len(rows) == size, f"incomplete {key}")
    return rows


def measured(group, rows, key, summary_key=None):
    value = round(median(positive(row[key]) for row in rows), 3)
    equal(group[summary_key or key]["median"], positive(value), key)
    return value


def check_rate(tokens, seconds, rate):
    # RigMark rounds times to microseconds and rates to three decimals.
    error = 0.0000005 * positive(rate) + 0.0005 * positive(seconds)
    require(abs(tokens - seconds * rate) <= error + 1e-8, "inconsistent throughput")


def check_stream(row, cap):
    require(row["stream_done_marker"] is True and row["finish_reason"] in ("stop", "length")
            and not row.get("error"), "incomplete RigMark stream")
    count(row["prompt_tokens"])
    tokens = count(row["completion_tokens"], 1, cap)
    require(positive(row["ttft_seconds"]) <= positive(row["time_to_last_output_seconds"])
            <= positive(row["wall_seconds"]), "invalid stream timing")
    window = row["time_to_last_output_seconds"] - row["ttft_seconds"]
    require(abs(row["decode_seconds"] - window) < 1.6e-6, "inconsistent decode window")
    check_rate(tokens - 1, row["decode_seconds"], row["decode_tokens_per_second"])
    require(row["output_sha256"] == hashlib.sha256(row["output"].encode()).hexdigest()
            and row["output_characters"] == len(row["output"]), "missing stream output")
    return tokens


def decode(raw, meta):
    data = read(raw / "rigmark.json")
    equal(data["schema"], 1, "RigMark schema")
    proto, run = data["protocol"], data["run"]
    require(not data.get("error") and proto["repository_dirty"] is False
            and proto["repository_revision"] == PINS["rigmark"] and proto["version"] == "1.3.0"
            and run["model"] == MODEL and run["label"] == "decode"
            and run["comparison_id"] == COMPARISON, "wrong RigMark receipt")
    equal(run["appliance"], meta, "RigMark metadata")
    equal(data["settings"], {
        "runs": 5, "decode_tokens": 8192, "temperature": 0.0, "top_p": 1.0,
        "seed": SAMPLING["decode_seed"], "extra_body": {"reasoning_effort": "low"},
        "prefill_depths": [], "prefill_runs": 3, "prefill_cache_isolation": "random-salt-per-pair",
        "concurrency": [], "concurrency_runs": 3, "concurrency_tokens": 256,
        "concurrency_workload": "code",
    }, "RigMark settings")
    summary = {}
    for name in ("code", "prose", "structured"):
        group = data["decode"][name]
        rows = repetitions(group, "runs", 5)
        passed = 0
        for i, row in enumerate(rows, 1):
            equal(row["run"], i, "decode run")
            check_stream(row, 8192)
            valid = row["completion_validation"]["valid"]
            require(type(valid) is bool, "missing decode gate")
            passed += valid
        equal(group["completion_gate"], {"passed": passed, "total": 5}, "decode gate")
        summary[name] = {
            "gate": group["completion_gate"], "output_tokens": [r["completion_tokens"] for r in rows],
            "tokens_s": measured(group, rows, "decode_tokens_per_second"),
            "last_s": measured(group, rows, "time_to_last_output_seconds"),
        }
    return summary


def prefill(raw, plan):
    summary, salts = {}, set()
    for depth in plan["prefill_depths"]:
        data = read(raw / f"prefill-{depth}.json")
        pair = summary[str(depth)] = {}
        for mode in ("cold", "warm_replay"):
            group = data[mode]
            rows = repetitions(group, "runs", plan["prefill_pairs"])
            for i, row in enumerate(rows):
                equal(row["run"], i + 1, "prefill run")
                equal(row["requested_prompt_tokens"], depth, "prefill depth")
                require(check_stream(row, 8) == 8 and row["prompt_tokens"] == depth,
                        "partial prefill")
                equal(row["effective_prefill_tokens_per_second"],
                      round(depth / row["ttft_seconds"], 3), "prefill rate")
                salt = row["cache_salt_sha256"]
                if mode == "cold":
                    require(re.fullmatch("[0-9a-f]{64}", salt) and salt not in salts,
                            "invalid or repeated cache salt")
                    salts.add(salt)
                    equal(row["cached_prompt_tokens"], 0, "cold cache")
                else:
                    require(salt == data["cold"]["runs"][i]["cache_salt_sha256"],
                            "unmatched replay")
                    count(row["cached_prompt_tokens"], 0, depth)
            pair[mode] = {
                "ttft_s": measured(group, rows, "ttft_seconds"),
                "tokens_s": measured(group, rows, "effective_prefill_tokens_per_second"),
                "cached_tokens": [r["cached_prompt_tokens"] for r in rows],
            }
    return summary


def concurrency(raw, plan):
    data = read(raw / "concurrency.json")
    summary = {}
    for level in plan["levels"]:
        group = data[str(level)]
        rounds = repetitions(group, "rounds", plan["rounds"])
        streams = []
        for i, row in enumerate(rounds, 1):
            equal(row["round"], i, "concurrency round")
            batch = repetitions(row, "streams", level)
            tokens = sum(check_stream(s, plan["output"]) for s in batch)
            equal(row["completion_tokens"], tokens, "concurrency tokens")
            check_rate(tokens, row["wall_seconds"], row["aggregate_end_to_end_tokens_per_second"])
            streams.extend(batch)
        summary[str(level)] = {
            "aggregate_tokens_s": measured(group, rounds, "aggregate_end_to_end_tokens_per_second"),
            "stream_tokens_s": measured(group, streams, "decode_tokens_per_second",
                                        "per_stream_decode_tokens_per_second"),
            "stream_ttft_s": measured(group, streams, "ttft_seconds", "per_stream_ttft_seconds"),
            "output_tokens": [r["completion_tokens"] for r in rounds],
        }
    return summary


def staggered(raw, trial):
    summary = {}
    for i, label in enumerate(("warmup", "1", "2", "3")):
        group = read(raw / f"c4-{i}.json")
        require(group["complete"] is True and group["portable"] is False
                and group["salt"] == f"{trial}-{i}", "wrong C4 round")
        rows = repetitions(group, "requests", 4)
        streams = []
        for j, row in enumerate(rows):
            equal([row["stream"], row["scheduled_s"]], [j, j], "C4 schedule")
            require(row["done"] is True and row["complete"] is True and not row.get("error")
                    and row["finish_reason"] in ("length", "stop"), "incomplete C4 stream")
            usage = row["usage"]
            equal(usage["completion_tokens"], 400, "C4 tokens")
            equal(usage["total_tokens"], count(usage["prompt_tokens"]) + 400, "C4 usage")
            events = row["events"]
            visible = [e["s"] for e in events if e["visible"] is True]
            require(len(visible) >= 2 and j <= row["start_s"] < visible[0]
                    <= visible[-1] <= row["end_s"], "missing C4 timings")
            equal(row["ttft_s"], positive(events[0]["s"] - row["start_s"]), "C4 TTFT")
            gap = max(b - a for a, b in zip(visible, visible[1:]))
            equal(row["max_visible_gap_s"], positive(gap), "C4 gap")
            streams.append({k: row[k] for k in ("ttft_s", "max_visible_gap_s", "usage")})
        wall = max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows)
        equal(group["wall_s"], positive(wall), "C4 wall time")
        summary[label] = {"complete": True, "wall_s": wall, "streams": streams}
    return summary


def quality(raw, plan):
    summary, groups = {}, set()
    for task in plan["quality_tasks"]:
        data = read(raw / task_file(task))
        require(data["task"] == task and data["suite_sha256"] == QUALITY_SHA
                and data["suite_version"] == "0.8" and data["model_match"] is True
                and data["requested_model"] == MODEL, f"wrong quality receipt: {task}")
        require(re.fullmatch("[a-f0-9]{32}", data["run_group"])
                and re.fullmatch("sha256:[a-f0-9]{64}", data["runtime_image_id"]),
                "missing quality runtime")
        groups.add((data["run_group"], data["runtime_image_id"]))
        equal(data["request"], {
            "temperature": 0, "top_p": 1, "seed": SAMPLING["quality_seed"],
            "max_tokens": plan["task_output_cap"], "max_steps": 0,
            "task_seconds": plan["task_seconds"], "reasoning_effort": "low", "thinking": "default",
        }, "quality settings")
        events = repetitions(data, "events", count(data["steps"]))
        equal(data["observed_models"], [MODEL] * len(events), "quality model")
        tokens = 0
        for i, event in enumerate(events, 1):
            equal(event["step"], i, "quality step")
            require(event["finish_reason"] in ("stop", "tool_calls", "length"), "missing finish")
            count(event["usage"]["prompt_tokens"])
            tokens += count(event["usage"]["completion_tokens"], 1, plan["task_output_cap"])
        equal(data["usage"]["completion_tokens"], tokens, "quality tokens")
        checks = data["checks"]
        require(checks.keys() == set(QUALITY_CHECKS[task].split())
                and all(type(v) is bool for v in checks.values()), "missing quality checks")
        equal(data["artefact_passed"], all(checks.values()), "quality checks")
        failure = data["failure"]
        require(failure in (None, "task deadline exceeded", "model exhausted output token cap",
                            "model returned no final answer or tool call",
                            "no_progress: repeated unchanged read/search"), "quality harness failure")
        equal(data["conversation_finished"], failure is None, "conversation status")
        require(failure or events[-1]["finish_reason"] == "stop", "incomplete final turn")
        equal(data["passed"], data["artefact_passed"] and failure is None, "quality result")
        summary[task] = {
            "passed": data["artefact_passed"], "finished": data["conversation_finished"],
            "wall_s": positive(data["elapsed_seconds"]), "failure": failure, "tokens": tokens,
        }
    require(len(groups) == 1, "mixed quality runs")
    return summary


def needles(raw, plan):
    data = read(raw / "needles.json")
    cases = repetitions(data, "cases", 24)
    depths = {}
    for i, spec in enumerate(plan["depths"]):
        depth = spec["depth"]
        rows = cases[i * 6:i * 6 + 6]
        for j, row in enumerate(rows):
            equal([row["depth"], row["table"], row["query"]], [depth, j // 3, j % 3],
                  "needles case")
            require(row["error"] is None and row["finish_reason"] in ("stop", "length")
                    and re.fullmatch("[0-9]{8}", row["expected"]), "missing retrieval")
            equal(row["passed"], row["got"] == row["expected"], "retrieval outcome")
            count(row["completion_tokens"], 1, plan["max_tokens"])
        depths[str(depth)] = {
            "total": 6, "passed": sum(r["passed"] for r in rows),
            "prompt_tokens_median": round(median(count(r["prompt_tokens"]) for r in rows)),
            "wall_s": round(sum(positive(r["wall_s"]) for r in rows), 2),
        }
    passed = sum(r["passed"] for r in cases)
    equal(data["summary"], {
        "total": 24, "passed": passed, "pass_rate": round(passed / 24, 4), "depths": depths,
        "wall_s": round(sum(r["wall_s"] for r in cases), 2),
    }, "needles")
    return data["summary"]


def fidelity(raw):
    data = read(raw / "fidelity.json")
    rows = repetitions(data, "chunks", 47)
    ids = canonical([r["id"] for r in rows])
    require(hashlib.sha256(ids.encode()).hexdigest() == CHUNK_IDS_SHA, "wrong fidelity chunks")
    for i, row in enumerate(rows):
        require(row["bucket"] == ("short" if i < 46 else "long_32k"), "wrong fidelity bucket")
        equal(row["non_finite"], 0, "non-finite scores")
        tokens = count(row["prompt_tokens"], 64 if i < 46 else 16384)
        equal(row["scored_tokens"], tokens - 32, "incomplete prompt scores")
        mean = positive(row["nll_sum"]) / (tokens - 32)
        require(abs(positive(row["mean_nll"]) - mean) < 0.0000006
                and math.isclose(positive(row["ppl"]), math.exp(min(mean, 50)),
                                 rel_tol=1e-6, abs_tol=0.000051), "invalid NLL")

    def totals(chunks):
        n = sum(r["scored_tokens"] for r in chunks)
        mean = sum(r["nll_sum"] for r in chunks) / n
        return {
            "chunks": len(chunks), "scored_tokens": n, "mean_nll": round(mean, 6),
            "ppl": round(math.exp(min(mean, 50)), 4), "non_finite": 0,
            "wall_s": round(sum(positive(r["wall_s"]) for r in chunks), 2),
        }

    long_keys = ("prompt_tokens", "scored_tokens", "mean_nll", "ppl", "non_finite", "wall_s")
    equal(data["summary"], {
        "supported": True, "api_mode": "echo", "corpus_sha256": CORPUS_SHA, "skip_tokens": 32,
        "short": totals(rows[:-1]), "overall": totals(rows),
        "long_32k": {k: rows[-1][k] for k in long_keys},
    }, "fidelity")
    return data["summary"]


def validate_raw(raw, meta):
    require(not raw.is_symlink(), "unsafe raw directory")
    result = read(raw / "result.json")
    plan = result["protocol"]
    check_plan(plan)
    inventory(raw, plan)
    equal(result["appliance"], meta, "appliance")
    settings = {"suite", "upstreams", "model", "trial", "effort", "portable",
                "comparison_id", "requested"}
    require(result.keys() == settings | {"protocol", "appliance", "errors", "lanes"},
            "unexpected result fields")
    for key in settings:
        equal(result[key], meta[key], key)
    equal(result["errors"], {}, "runner errors")
    lanes = result["lanes"]
    require(lanes.keys() == set(LANES), "need all seven lanes")
    equal(lanes["decode"], decode(raw, meta), "decode")
    equal(lanes["prefill"], prefill(raw, plan), "prefill")
    equal(lanes["c4"], staggered(raw, meta["trial"]), "C4")
    equal(lanes["quality"], quality(raw, plan), "quality")
    equal(lanes["needles"], needles(raw, plan["needles"]), "needles")
    equal(lanes["fidelity"], fidelity(raw), "fidelity")
    equal(lanes["concurrency"], concurrency(raw, plan["concurrency"]), "concurrency")


def load_appliance(directory):
    require(not directory.is_symlink(), "unsafe run directory")
    meta = read(directory / "appliance.json")
    declared = {k: meta[k] for k in DECLARED}
    expected = appliance(declared, meta["commit"], meta["version"], meta["profile"], meta["trial"])
    equal(meta, expected, "prepared settings")
    return meta


def check_endpoint(base):
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9]\d{0,4})/v1", base)
    require(match and int(match[1]) <= 65535, "use NANO_BASE_URL=http://127.0.0.1:PORT/v1")


def gauges(meta):
    return {
        "nosia_context_tokens": meta["context_limit"], "nosia_sessions": meta["sessions"],
        "nosia_draining": 0, "vllm:num_requests_waiting": 0, "vllm:num_requests_running": 0,
    }


def check_observation(snapshot, meta):
    check_endpoint(snapshot["base_url"])
    equal(snapshot["version"], {"engine": "nosia-nano", "version": meta["version"]}, "version")
    equal(snapshot["model"], {"id": MODEL, "max_model_len": meta["context_limit"]}, "model")
    stats = snapshot["metrics"]
    for key, value in gauges(meta).items():
        equal(stats[key], value, key)
    require(count(stats["nosia_prefix_snapshots_per_session"]) in (2, 6), "wrong snapshot count")
    count(stats["nosia_grammar_cache_mib"], 0, 256)
    for name in ("constrained_mtp", "fused_prefill", "parallel_masks", "partial_top_k", "fast_top_k"):
        count(stats[f"nosia_{name}_enabled"], 0, 1)


def observe(http, meta):
    root = http.BASE.removesuffix("/v1")
    with http.send(root + "/version") as response:
        version = json.load(response)
    with http.send(http.BASE + "/models") as response:
        model, = json.load(response)["data"]
    stats = {}
    with http.send(root + "/metrics") as response:
        for line in response.read().decode().splitlines():
            if not line or line.startswith("#"):
                continue
            name, value = line.rsplit(maxsplit=1)
            if (name in gauges(meta) or name in ("nosia_prefix_snapshots_per_session",
                                                "nosia_grammar_cache_mib")
                    or (name.startswith("nosia_") and name.endswith("_enabled"))):
                require(name not in stats, "duplicate metric")
                stats[name] = int(value)
    snapshot = {
        "base_url": http.BASE, "version": version, "metrics": stats,
        "model": {k: model[k] for k in ("id", "max_model_len")},
    }
    check_observation(snapshot, meta)
    return snapshot


def manifest(directory, meta):
    before = read(directory / "before.json")
    check_observation(before, meta)
    equal(read(directory / "after.json"), before, "server before and after the run")
    validate_raw(directory / "raw", meta)
    names = ("before.json", "after.json", "appliance.json", "raw/result.json", "raw/SHA256SUMS")
    return {name: digest(directory / name) for name in names}


def validate(directory):
    meta = load_appliance(directory)
    equal(read(directory / "manifest.json"), manifest(directory, meta), "receipt hashes")


def live(directory, suite, http=None):
    meta = load_appliance(directory)
    require({p.name for p in directory.iterdir()} == {"appliance.json"},
            "expected a fresh prepared directory; never resume a run")
    version = preflight(directory, suite, meta["commit"])
    equal(meta["version"], version, "Nano checkout version")
    directory = directory.resolve()

    # Importing nano_http reads NANO_API_KEY_FILE. Keep it out of offline modes.
    if http is None:
        if __package__:
            from . import nano_http as http
        else:
            import nano_http as http
    if __package__:
        from .performance import check_auth
    else:
        from performance import check_auth
    check_endpoint(http.BASE)
    check_auth(http)
    write(directory / "before.json", observe(http, meta))
    command = [
        sys.executable, suite.resolve() / "run.py",
        "--base-url", http.BASE.removesuffix("/v1"), "--model", MODEL,
        "--metadata", directory / "appliance.json", "--out", directory / "raw",
        "--comparison-id", COMPARISON, "--trial", meta["trial"], "--effort", "low",
        "--lanes", *LANES,
    ]
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR", "XDG_RUNTIME_DIR")
           if k in os.environ}
    env.update(OPENAI_API_KEY=http.KEY, PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0",
               no_proxy="127.0.0.1")
    subprocess.run(command, env=env, check=True)
    write(directory / "after.json", observe(http, meta))
    equal(load_appliance(directory), meta, "appliance during run")
    write(directory / "manifest.json", manifest(directory, meta))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="run synthetic offline fixtures")
    mode.add_argument("--prepare", type=Path, metavar="DIR", help="create a new run offline")
    mode.add_argument("--live", type=Path, metavar="DIR", help="launch the suite on an isolated GB10")
    mode.add_argument("--validate", type=Path, metavar="DIR", help="review a finished run offline")
    parser.add_argument("--suite", type=Path, help=f"local SparkModelBench checkout at {SUITE}")
    parser.add_argument("--metadata", type=Path, help="public appliance declarations (JSON)")
    parser.add_argument("--commit", help="full Nano commit at HEAD")
    parser.add_argument("--profile", choices=PROFILES)
    args = parser.parse_args()
    if bool(args.suite) != bool(args.prepare or args.live):
        parser.error("--suite is required only with --prepare or --live")
    for name in ("commit", "profile", "metadata"):
        if (getattr(args, name) is not None) != bool(args.prepare):
            parser.error(f"--{name} is required only with --prepare")
    if args.self_test:
        import unittest
        if __package__:
            from . import test_sparkmodelbench as tests
        else:
            import test_sparkmodelbench as tests
        suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
        return int(not unittest.TextTestRunner().run(suite).wasSuccessful())
    try:
        if args.prepare:
            prepare(args.prepare, args.suite, args.metadata, args.commit, args.profile)
            print(f"Prepared {args.prepare}; no measurements taken.")
            return
        if args.live:
            live(args.live, args.suite)
        directory = args.live or args.validate
        validate(directory)
        print(f"Verified all seven lanes: {directory / 'raw/result.json'}")
    except (OSError, HTTPException, subprocess.CalledProcessError, ValueError, KeyError,
            TypeError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
        parser.exit(2, f"invalid run: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
