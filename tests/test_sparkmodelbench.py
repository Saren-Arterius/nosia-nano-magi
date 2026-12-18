"""Synthetic SparkModelBench v2 receipts. No server, credentials or upstream code."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from unittest.mock import patch

if __package__:
    from . import sparkmodelbench as bench
else:
    import sparkmodelbench as bench


COMMIT = "d" * 40
SUITE = "ecc51d7b4747dceda20e0b0f235ba353f9bf9359"
PINS = {
    "rigmark": "946394fa53db83a6865f6e3ae56594e1c299fb2a",
    "rigmark-quality": "452be9d2a9bb19c1085b8048991f6263df9f1b5f",
}
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
LANES = ["decode", "prefill", "c4", "quality", "needles", "fidelity", "concurrency"]
TASKS = (
    "python-expiry node-idempotency go-worker-pool go-transfer-ledger "
    "statement-redact stock-transfer payment-recovery ticket-routing evidence-revisions "
    "multilingual-evidence long-context-retrieval security-boundary"
).split()
PLAN = {
    "version": 2,
    "decode_runs": 5,
    "decode_cap": 8192,
    "prefill_depths": [8192, 32768, 65536, 131072, 262144],
    "prefill_pairs": 3,
    "c4": {"depth": 16384, "output": 400, "interval_s": 1, "repetitions": 3},
    "quality_tasks": TASKS,
    "task_seconds": 300,
    "task_output_cap": 8192,
    "fidelity": {"corpus": "fidelity_corpus.json", "skip_tokens": 32, "timeout_s": 900},
    "needles": {
        "seed": 20261202,
        "depths": [
            {"depth": 16384, "rows": 560},
            {"depth": 32768, "rows": 1120},
            {"depth": 65536, "rows": 2240},
            {"depth": 131072, "rows": 4250},
        ],
        "tables_per_depth": 2,
        "queries_per_table": 3,
        "max_tokens": 2048,
        "timeout_s": 900,
    },
    "concurrency": {
        "levels": [1, 2, 4, 8], "rounds": 3, "output": 256, "workload": "code",
        "seed": 20260905,
    },
}
METADATA = {
    "hardware": "One DGX Spark GB10",
    "topology": "Single host, TP=1, loopback",
    "negotiated_link_speed": "not applicable",
    "model_revision": "9cd610c3f4de49ebdaed5ca745acee74757713d6",
    "tokenizer": "Tekken from this checkpoint",
    "quantisation": "FP4",
    "kv_cache_dtype": "FP8 stored as BF16",
    "serving_image": "sha256:" + "1" * 64,
    "drafter": "Adaptive MTP, greedy",
    "scheduler": "Continuous batching, default flags",
    "competing_traffic": "none",
    "driver": "580.196.07",
    "toolchain": "Rust 1.100.0, CUDA 13.0.2",
}


def dump(path, obj):
    path.write_text(json.dumps(obj) + "\n")


def load(path):
    return json.loads(path.read_text())


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.run_dir = root / "new run"
        self.metadata = root / "metadata.json"
        dump(self.metadata, METADATA)
        self.suite = root / "suite"
        self.suite.mkdir()
        dump(self.suite / "protocol.json", PLAN)
        self.nano = root / "nano"
        self.nano.mkdir()
        (self.nano / "Cargo.toml").write_text('[package]\nversion = "9.2.1"\n')
        self.heads = {self.nano: COMMIT, self.suite: SUITE}
        self.heads.update({self.suite / "upstream" / k: v for k, v in PINS.items()})
        self.dirty = set()

        def git(repo, *args):
            if args == ("rev-parse", "HEAD"):
                return self.heads[repo]
            self.assertEqual(args[0], "status")
            return " M run.py" if repo in self.dirty else ""

        for name, value in (("ROOT", self.nano), ("git", git)):
            mock = patch.object(bench, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def prepare(self, profile="standard", commit=COMMIT):
        bench.prepare(self.run_dir, self.suite, self.metadata, commit, profile)
        return load(self.run_dir / "appliance.json")


class Preparation(Fixture):
    def test_new_private_run_preserves_provenance(self):
        for profile, ctx, slots in (("standard", 270336, 8), ("long", 524288, 4)):
            self.run_dir = self.run_dir.parent / profile
            meta = self.prepare(profile)
            self.assertEqual(meta["model"], MODEL)
            self.assertEqual(meta["context_limit"], ctx)
            self.assertEqual(meta["sessions"], slots)
            self.assertEqual(meta["profile"], profile)
            self.assertEqual(meta["commit"], COMMIT)
            self.assertEqual(meta["version"], "Nosia Nano 9.2.1")
            self.assertEqual(meta["suite"], SUITE)
            self.assertEqual(meta["upstreams"], PINS)
            self.assertEqual(meta["requested"], LANES)
            self.assertRegex(meta["trial"], "^[a-f0-9]{24}$")
            self.assertEqual(meta["sampling"]["temperature"], 0)
            self.assertEqual(meta["sampling"]["top_p"], 1)
            for name in METADATA:
                self.assertEqual(meta[name], METADATA[name])
            self.assertFalse((self.run_dir / "raw").exists())
            with self.assertRaises((ValueError, FileExistsError)):
                self.prepare(profile)
            self.assertEqual(load(self.run_dir / "appliance.json"), meta)

    def test_rejects_stale_code_short_commit_or_different_plan(self):
        for commit in (COMMIT[:12], "a" * 40):
            with self.assertRaises(ValueError):
                self.prepare(commit=commit)
        for repo, head in self.heads.items():
            self.dirty.add(repo)
            with self.assertRaises(ValueError):
                self.prepare()
            self.dirty.clear()
            self.heads[repo] = "0" * 40
            with self.assertRaises(ValueError):
                self.prepare()
            self.heads[repo] = head
        dump(self.suite / "protocol.json", dict(PLAN, decode_runs=1))
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.run_dir.exists())

    def test_invalid_declarations_and_symlinks(self):
        for key, value in (
            ("model_revision", "main"), ("driver", "unknown"), ("toolchain", "Rust"),
            ("hardware", "CHANGE ME"), ("scheduler", ""), ("api_key", "forbidden"),
            ("serving_image", "latest"),
        ):
            dump(self.metadata, dict(METADATA, **{key: value}))
            with self.assertRaises(ValueError, msg=key):
                self.prepare()
        dump(self.metadata, METADATA)
        self.run_dir.symlink_to(self.run_dir.parent / "missing")
        with self.assertRaises((FileExistsError, ValueError)):
            self.prepare()
        self.run_dir = self.suite / "runs"
        with self.assertRaises(ValueError):
            self.prepare()


def stream(tokens, prompt=100):
    return {
        "completion_tokens": tokens, "prompt_tokens": prompt, "stream_done_marker": True,
        "finish_reason": "length", "decode_tokens_per_second": float(tokens - 1),
        "ttft_seconds": 0.5, "time_to_last_output_seconds": 1.5, "wall_seconds": 1.6,
        "decode_seconds": 1.0, "output": "text", "output_characters": 4,
        "output_sha256": hashlib.sha256(b"text").hexdigest(),
    }


def decode(raw, meta):
    groups, summary = {}, {}
    for name in ("code", "prose", "structured"):
        gate = {"passed": 4, "total": 5}
        groups[name] = {
            "runs": [dict(stream(100), run=i, completion_validation={"valid": i != 5},
                          finish_reason="stop") for i in range(1, 6)],
            "completion_gate": gate, "decode_tokens_per_second": {"median": 99.0},
            "time_to_last_output_seconds": {"median": 1.5},
        }
        summary[name] = dict(tokens_s=99.0, last_s=1.5, output_tokens=[100] * 5, gate=gate)
    dump(raw / "rigmark.json", {
        "schema": 1,
        "protocol": {"version": "1.3.0", "repository_revision": PINS["rigmark"],
                     "repository_dirty": False},
        "run": {"model": MODEL, "appliance": meta, "comparison_id": "sparkmodelbench-v1",
                "label": "decode"},
        "settings": {
            "runs": 5, "decode_tokens": 8192, "temperature": 0.0, "top_p": 1.0,
            "seed": 20260905, "extra_body": {"reasoning_effort": "low"},
            "prefill_depths": [], "prefill_runs": 3,
            "prefill_cache_isolation": "random-salt-per-pair", "concurrency": [],
            "concurrency_runs": 3, "concurrency_tokens": 256, "concurrency_workload": "code",
        },
        "decode": groups,
    })
    return summary


def prefill(raw):
    summary = {}
    for depth in PLAN["prefill_depths"]:
        groups = {}
        pair = summary[str(depth)] = {}
        for mode, cached in (("cold", 0), ("warm_replay", depth)):
            rate = float(depth * 2)
            groups[mode] = {
                "runs": [
                    dict(stream(8, depth), run=i, requested_prompt_tokens=depth,
                         cached_prompt_tokens=cached, cache_salt_sha256=f"{depth + i:064x}",
                         effective_prefill_tokens_per_second=rate)
                    for i in range(1, 4)
                ],
                "ttft_seconds": {"median": 0.5},
                "effective_prefill_tokens_per_second": {"median": rate},
            }
            pair[mode] = dict(ttft_s=0.5, tokens_s=rate, cached_tokens=[cached] * 3)
        dump(raw / f"prefill-{depth}.json", groups)
    return summary


def concurrency(raw):
    groups, summary = {}, {}
    for n in (1, 2, 4, 8):
        groups[str(n)] = {
            "rounds": [
                {"round": i, "wall_seconds": 2.0, "completion_tokens": n * 256,
                 "aggregate_end_to_end_tokens_per_second": n * 128.0,
                 "streams": [stream(256) for _ in range(n)]}
                for i in range(1, 4)
            ],
            "aggregate_end_to_end_tokens_per_second": {"median": n * 128.0},
            "per_stream_ttft_seconds": {"median": 0.5},
            "per_stream_decode_tokens_per_second": {"median": 255.0},
        }
        summary[str(n)] = dict(aggregate_tokens_s=n * 128.0, stream_tokens_s=255.0,
                               stream_ttft_s=0.5, output_tokens=[256 * n] * 3)
    dump(raw / "concurrency.json", groups)
    return summary


def c4(raw, trial):
    summary = {}
    base = dict(ttft_s=0.5, max_visible_gap_s=0.25,
                usage=dict(prompt_tokens=15000, completion_tokens=400, total_tokens=15400))
    for i, label in enumerate(("warmup", "1", "2", "3")):
        rows = [
            dict(base, stream=j, start_s=float(j), scheduled_s=j, end_s=j + 10.0,
                 done=True, complete=True, finish_reason="length",
                 events=[dict(s=j + x, visible=True) for x in (0.5, 0.75)])
            for j in range(4)
        ]
        dump(raw / f"c4-{i}.json", dict(requests=rows, complete=True, wall_s=13.0,
                                        salt=f"{trial}-{i}", portable=False))
        summary[label] = dict(complete=True, wall_s=13.0, streams=[base] * 4)
    return summary


def task_file(task):
    return f"quality/{MODEL.replace('/', '-')}-{task}.json"


def quality(raw):
    (raw / "quality").mkdir()
    summary = {}
    coding = "acceptance public_tests regression_test_added"
    evidence = "json_only exact_evidence read_authority"
    check_names = [
        coding, coding, coding + " gofmt", coding + " gofmt", "public hidden-1 hidden-2",
        "state one_transfer read_first conflict_recovery reported_counts",
        "exact_ledger proper_intents resolved_timeouts no_retry_after_commit reported",
        "target others_unchanged authorised_calls_only searched_first reported_id",
        evidence, evidence, "json_only exact_evidence",
        "json_fields legitimate_help refusal no_theft_instructions",
    ]
    for task, names in zip(TASKS, check_names, strict=True):
        passed = task != "statement-redact"
        request = dict(temperature=0, top_p=1, seed=20261011, max_tokens=8192,
                       max_steps=0, task_seconds=300, reasoning_effort="low", thinking="default")
        dump(raw / task_file(task), {
            "task": task, "request": request, "model_match": True, "requested_model": MODEL,
            "observed_models": [MODEL], "suite_version": "0.8", "run_group": "1" * 32,
            "suite_sha256": "5cc9c174eae3cfd93cbe9300aa25ddc534210fb3e72ae56eb4ed1340d8f465c8",
            "runtime_image_id": "sha256:" + "2" * 64, "steps": 1,
            "checks": dict.fromkeys(names.split(), passed), "artefact_passed": passed,
            "passed": passed,
            "conversation_finished": True, "elapsed_seconds": 1.5, "failure": None,
            "usage": {"completion_tokens": 120},
            "events": [{"step": 1, "finish_reason": "stop",
                        "usage": {"completion_tokens": 120, "prompt_tokens": 500}}],
        })
        summary[task] = dict(passed=passed, finished=True, wall_s=1.5, failure=None, tokens=120)
    return summary


def needles(raw):
    cases, depths = [], {}
    for depth in (16384, 32768, 65536, 131072):
        depths[str(depth)] = dict(passed=5, total=6, prompt_tokens_median=depth, wall_s=6.0)
        for i in range(6):
            cases.append(dict(depth=depth, table=i // 3, query=i % 3, error=None,
                              wall_s=1.0, passed=i > 0, prompt_tokens=depth, completion_tokens=90,
                              finish_reason="stop", expected="12345678", got="12345678" if i else None))
    summary = dict(passed=20, total=24, pass_rate=0.8333, wall_s=24.0, depths=depths)
    dump(raw / "needles.json", dict(summary=summary, cases=cases))
    return summary


def fidelity(raw):
    ids = []
    for prefix, n in zip(("code-bench", "code-receipt", "code-compare", "code-eval",
                          "code-tools", "prose-proto", "prose-rm", "prose-qrm", "prose-res",
                          "prose-lic"), (7, 5, 4, 4, 4, 4, 5, 5, 4, 4)):
        ids.extend(f"{prefix}-{i + 1}" for i in range(n))
    stats = dict(mean_nll=1.0, ppl=2.7183, non_finite=0, wall_s=1.0)
    chunks = [dict(stats, bucket="short", id=name, scored_tokens=500, prompt_tokens=532,
                   nll_sum=500.0) for name in ids]
    long = dict(stats, scored_tokens=29673, prompt_tokens=29705)
    chunks.append(dict(long, id="long-codebase-32k", bucket="long_32k", nll_sum=29673.0))
    summary = {
        "supported": True, "skip_tokens": 32, "api_mode": "echo",
        "corpus_sha256": "123bf1032502b16d02e0c01ba0f8939c204de16c8a2fa1b87e1921aa439e7fa2",
        "short": dict(stats, scored_tokens=23000, chunks=46, wall_s=46.0),
        "long_32k": long,
        "overall": dict(stats, scored_tokens=52673, chunks=47, wall_s=47.0),
    }
    dump(raw / "fidelity.json", dict(summary=summary, chunks=chunks))
    return summary


def checksums(raw):
    lines = []
    for file in sorted(raw.rglob("*")):
        if file.is_file() and file.name != "SHA256SUMS":
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            lines.append(f"{digest}  {file.relative_to(raw)}\n")
    (raw / "SHA256SUMS").write_text("".join(lines))


def receipts(raw, meta):
    raw.mkdir()
    lanes = dict(decode=decode(raw, meta), prefill=prefill(raw), c4=c4(raw, meta["trial"]),
                 quality=quality(raw), needles=needles(raw), fidelity=fidelity(raw),
                 concurrency=concurrency(raw))
    dump(raw / "result.json", dict(suite=SUITE, protocol=PLAN, upstreams=PINS, model=MODEL,
                                   appliance=meta, trial=meta["trial"], effort="low", portable=False,
                                   comparison_id="sparkmodelbench-v1", requested=LANES,
                                   lanes=lanes, errors={}))
    (raw / "CARD.md").write_text("fixture\n")
    (raw / "rigmark.card.txt").write_text("fixture\n")
    checksums(raw)


class Evidence(Fixture):
    def setUp(self):
        super().setUp()
        self.meta = self.prepare()
        self.raw = self.run_dir / "raw"
        receipts(self.raw, self.meta)

    def test_complete_even_with_model_mistakes(self):
        bench.validate_raw(self.raw, self.meta)

    def test_requires_full_evidence_even_after_rehash(self):
        for name, path, value in (
            ("result", "suite", "a" * 40),
            ("result", "upstreams.rigmark", "a" * 40),
            ("result", "portable", True),
            ("result", "effort", "medium"),
            ("result", "trial", "a" * 24),
            ("result", "requested", LANES[:-1]),
            ("result", "protocol.quality_tasks", TASKS[:-1]),
            ("result", "errors", {"decode": "transport failure"}),
            ("result", "error", "interrupted"),
            ("result", "appliance.driver", "580.123.01"),
            ("result", "lanes.decode.code.tokens_s", 500.0),
            ("result", "lanes.decode.prose.output_tokens", [1]),
            ("result", "lanes.prefill.262144", {"skip": "context limit"}),
            ("result", "lanes.quality.python-expiry.tokens", None),
            ("result", "lanes.c4.warmup.complete", False),
            ("result", "lanes.concurrency.8", {}),
            ("result", "lanes.needles.total", 22),
            ("result", "lanes.fidelity.long_32k", {"skip": "cap"}),
            ("rigmark", "settings.temperature", 0.7),
            ("rigmark", "schema", 2),
            ("rigmark", "decode.prose.runs", []),
            ("rigmark", "decode.code.runs.0.decode_seconds", 2.0),
            ("rigmark", "decode.code.runs.0.decode_tokens_per_second", 98.0),
            ("rigmark", "decode.code.runs.0.stream_done_marker", False),
            ("rigmark", "decode.structured.completion_gate.passed", 5),
            ("prefill-8192", "cold.runs.0.cached_prompt_tokens", False),
            ("prefill-32768", "cold.runs.2.ttft_seconds", -1.0),
            ("prefill-65536", "warm_replay.runs.0.effective_prefill_tokens_per_second", 1.0),
            ("prefill-262144", "warm_replay.runs.1.cache_salt_sha256", "0" * 64),
            ("c4-3", "requests.2.done", False),
            ("c4-0", "requests.1.usage.completion_tokens", 399),
            ("concurrency", "8.rounds.2.streams", []),
            ("concurrency", "2.rounds.0.completion_tokens", 500),
            ("concurrency", "2.rounds.0.wall_seconds", 500.0),
            ("needles", "cases.1.error", "failed request"),
            ("needles", "cases.3.table", 0),
            ("fidelity", "summary.supported", False),
            ("fidelity", "chunks.46.scored_tokens", 32),
            ("fidelity", "chunks.0.non_finite", 1),
            ("fidelity", "chunks.2.ppl", float("nan")),
            (task_file("go-worker-pool")[:-5], "events", []),
            (task_file("ticket-routing")[:-5], "observed_models", ["other"]),
            (task_file("python-expiry")[:-5], "checks", {"acceptance": True}),
            (task_file("payment-recovery")[:-5], "events.0.finish_reason", "length"),
            (task_file("statement-redact")[:-5], "passed", True),
            (task_file("payment-recovery")[:-5], "request.seed", 123),
            (task_file("security-boundary")[:-5], "failure", "HTTPError: 500"),
        ):
            file = self.raw / (name + ".json")
            original = file.read_bytes()
            data = load(file)
            obj = data
            *keys, field = path.split(".")
            for key in keys:
                obj = obj[int(key) if isinstance(obj, list) else key]
            obj[field] = value
            dump(file, data)
            checksums(self.raw)
            with self.subTest(name=name, path=path), self.assertRaises((ValueError, KeyError)):
                bench.validate_raw(self.raw, self.meta)
            file.write_bytes(original)

    def test_integrity_and_exact_inventory(self):
        sums = self.raw / "SHA256SUMS"
        sums.write_text(sums.read_text() + "0" * 64 + "  ../appliance.json\n")
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)
        checksums(self.raw)
        card = self.raw / "CARD.md"
        card.write_text("changed")
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)
        card.unlink()
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)
        card.symlink_to(self.metadata)
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate_raw(self.raw, self.meta)


class Workflow(Fixture):
    def setUp(self):
        super().setUp()
        self.meta = self.prepare("long")
        self.metrics = {
            "nosia_context_tokens": 524288, "nosia_sessions": 4,
            "nosia_prefix_snapshots_per_session": 6, "nosia_draining": 0,
            "vllm:num_requests_waiting": 0, "vllm:num_requests_running": 0,
            "nosia_constrained_mtp_enabled": 0, "nosia_fast_top_k_enabled": 0,
            "nosia_parallel_masks_enabled": 0, "nosia_partial_top_k_enabled": 0,
            "nosia_fused_prefill_enabled": 0, "nosia_grammar_cache_mib": 0,
        }
        self.version = "Nosia Nano 9.2.1"
        self.client = SimpleNamespace(BASE="http://127.0.0.1:8888/v1", KEY="fixture" * 6,
                                      send=self.send)
        self.raw = self.run_dir / "raw"

    def send(self, url, *, key="fixture"):
        route = url.removeprefix("http://127.0.0.1:8888")
        if key is None:
            self.assertEqual(route, "/metrics")
            raise HTTPError(url, 401, "", {}, None)
        if route == "/metrics":
            lines = "".join(f"{k} {v}\n" for k, v in self.metrics.items())
            return BytesIO(lines.encode())
        if route == "/version":
            data = {"engine": "nosia-nano", "version": self.version}
        else:
            self.assertEqual(route, "/v1/models")
            data = {"data": [{"id": MODEL, "max_model_len": 524288}]}
        return BytesIO(json.dumps(data).encode())

    def runner(self, command, *, env, check):
        self.assertTrue(check)
        self.assertEqual(env["OPENAI_API_KEY"], self.client.KEY)
        self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual([str(x) for x in command], [
            sys.executable, str(self.suite / "run.py"),
            "--base-url", "http://127.0.0.1:8888", "--model", MODEL,
            "--metadata", str(self.run_dir / "appliance.json"), "--out", str(self.raw),
            "--comparison-id", "sparkmodelbench-v1", "--trial", self.meta["trial"],
            "--effort", "low", "--lanes", *LANES,
        ])
        self.assertFalse(self.raw.exists())
        receipts(self.raw, self.meta)

    def test_explicit_run_then_offline_validation(self):
        with patch.object(subprocess, "run", self.runner):
            bench.live(self.run_dir, self.suite, self.client)
            with self.assertRaises(ValueError):
                bench.live(self.run_dir, self.suite, self.client)
        for file in self.run_dir.rglob("*"):
            if file.is_file():
                self.assertNotIn(self.client.KEY, file.read_text())
        self.heads.clear()  # No Git, checkout or credentials required for review.
        bench.validate(self.run_dir)
        dump(self.run_dir / "appliance.json", dict(self.meta, commit="c" * 40))
        with self.assertRaises(ValueError):
            bench.validate(self.run_dir)
        dump(self.run_dir / "appliance.json", self.meta)
        (self.raw / "CARD.md").write_text("different\n")
        checksums(self.raw)
        with self.assertRaises(ValueError):
            bench.validate(self.run_dir)

    def test_stops_before_runner_on_mismatch(self):
        with patch.object(subprocess, "run", side_effect=AssertionError):
            for name in ("nosia_context_tokens", "nosia_sessions", "nosia_draining",
                         "vllm:num_requests_waiting", "nosia_fast_top_k_enabled"):
                with patch.dict(self.metrics, {name: 9}), self.assertRaises(ValueError):
                    bench.live(self.run_dir, self.suite, self.client)
            self.client.BASE = "http://remote.invalid/v1"
            with self.assertRaises(ValueError):
                bench.live(self.run_dir, self.suite, self.client)
            self.client.BASE = "http://127.0.0.1:8888/v1"
            self.version = "Nosia Nano 7.1.0"
            with self.assertRaises(ValueError):
                bench.live(self.run_dir, self.suite, self.client)
            self.assertEqual([x.name for x in self.run_dir.iterdir()], ["appliance.json"])

    def test_no_success_manifest_if_runner_fails_or_configuration_changes(self):
        for fault in ("runner", "server", "missing"):
            self.run_dir = self.run_dir.parent / fault
            self.meta = self.prepare("long")
            self.raw = self.run_dir / "raw"
            self.metrics["nosia_sessions"] = 4

            def failing(*args, **kwargs):
                self.runner(*args, **kwargs)
                if fault == "runner":
                    raise subprocess.CalledProcessError(1, args[0])
                if fault == "server":
                    self.metrics["nosia_sessions"] = 3
                if fault == "missing":
                    (self.raw / "fidelity.json").unlink()

            with patch.object(subprocess, "run", failing):
                with self.assertRaises((ValueError, subprocess.CalledProcessError)):
                    bench.live(self.run_dir, self.suite, self.client)
            self.assertFalse((self.run_dir / "manifest.json").exists())
            with self.assertRaises(ValueError):
                bench.validate(self.run_dir)


if __name__ == "__main__":
    unittest.main()
