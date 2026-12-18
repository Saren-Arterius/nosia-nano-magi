"""Exercise an authorized, isolated Nano server on the local GB10.

    python3 tests/endurance.py --self-test
    python3 tests/endurance.py --duration 120 --smoke --output trial
    python3 tests/endurance.py --duration 86400 --output day-1 --gpu-pid 1234
    python3 tests/endurance.py --validate day-1

Live only: set NANO_BASE_URL (default http://127.0.0.1:18765/v1) and
NANO_API_KEY_FILE as in nano_http.py. Use NANO_METRICS_KEY_FILE for a
separate metrics credential. Reserve the host and four sessions first.
The output directory must be new. Durations are seconds; allow in-flight
requests to drain. Smoke reports never qualify. Inspect raw.jsonl for
monotonic ns timestamps (sample UTC anchors), usage and output hashes.

TTFT starts before POST and excludes empty deltas and tool headers.
Per-request throughput includes prefill through [DONE]. Percentiles are
bounded histograms. Energy integrates sampled nvidia-smi power.draw over
the whole measurement window, including prefill, without idle subtraction.
Missing measurements stay null and prevent qualification.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import secrets
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event, Lock
from urllib.parse import urlsplit

MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
AGENTS = ("code", "prose", "tool", "schema")
NS = 1_000_000_000
DAY = 86400
TIMEOUT = 180
LIMIT = 128
INTERVAL = 5
SAMPLING = {"seed": 42, "temperature": 0, "max_tokens": LIMIT}
INPUT_ERRORS = (
    ValueError,
    TypeError,
    LookupError,
    AttributeError,
    OverflowError,
    RuntimeError,
    OSError,
)
LIVE_ERRORS = (*INPUT_ERRORS, http.client.HTTPException, KeyboardInterrupt)
METRICS = {
    "sessions": "nosia_sessions",
    "context": "nosia_context_tokens",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "computed": "nosia_prefill_computed_tokens_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "cached_tokens": "vllm:prompt_tokens_cached_total",
    "completion_tokens": "vllm:generation_tokens_total",
    "drafted": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    **{
        outcome: f'nosia_requests_total{{outcome="{outcome}"}}'
        for outcome in ("completed", "error", "rejected", "cancelled")
    },
}
EXPECTED = {"city": "Paris", "count": 3}
SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "enum": ["Paris"]},
        "count": {"type": "integer", "enum": [3]},
    },
    "required": ["city", "count"],
    "additionalProperties": False,
}
PROMPTS = {
    "code": "Write Python code for a binary search with two short tests.",
    "prose": "Explain in a paragraph how the moon affects the tides.",
    "tool": "Call record with city Paris and count 3.",
    "schema": "Reply in JSON with city Paris and count 3.",
}
LOG = "The tide rose at dawn. The shore was quiet.\n" * 2048
for mode, wind in (("fresh", "west"), ("edited", "east")):
    PROMPTS[mode] = LOG + f"The wind turned {wind}.\n" + LOG + PROMPTS["prose"]
PROMPTS["replay"] = PROMPTS["fresh"]


class Invalid(ValueError):
    """Only fixed diagnostic strings are safe to publish."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def count(value):
    require(type(value) is int and value >= 0, "invalid count")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def decode(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    return json.loads(data, object_pairs_hook=unique)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def metadata(run_id, duration):
    return {
        "version": 1,
        "run_id": run_id,
        "duration": duration,
        "smoke": duration < DAY,
        "model": MODEL,
        "prompt_sha256": {k: digest(v) for k, v in PROMPTS.items()},
        **SAMPLING,
    }


def workload(agent, index):
    if agent == "prose":
        return ("prose", "fresh", "replay", "edited")[index % 4]
    return agent


def payload(agent, index, run_id):
    mode = workload(agent, index)
    group = index - index % 4 + 1 if mode in ("replay", "edited") else index
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPTS[mode]}],
        "chat_template_kwargs": {"enable_thinking": False},
        **SAMPLING,
        "cache_salt": f"{run_id}-{agent}-{group}",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if agent == "tool":
        function = {"name": "record", "parameters": SCHEMA, "strict": True}
        body["tools"] = [{"type": "function", "function": function}]
        body["tool_choice"] = {"type": "function", "function": {"name": "record"}}
    elif agent == "schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "place", "strict": True, "schema": SCHEMA},
        }
    return body


def check_reply(agent, row):
    generated = count(row["completion_tokens"])
    require(0 < generated <= LIMIT, "invalid output length")
    require(count(row["cached_tokens"]) <= count(row["prompt_tokens"]), "invalid hit")
    require(row["prompt_tokens"] > 0, "empty prompt")
    reason = row["finish"]
    if agent in ("schema", "tool"):
        require(reason == ("tool_calls" if agent == "tool" else "stop"), "bad finish")
        require(row["sha256"] == digest(canonical(EXPECTED)), "wrong structured output")
    else:
        require(
            reason == "stop" or (reason == "length" and generated == LIMIT),
            "bad finish",
        )
        require(
            len(row["sha256"]) == 64 and len(bytes.fromhex(row["sha256"])) == 32,
            "bad digest",
        )


def consume(stream, agent, start, clock=time.monotonic_ns):
    """Time first nonempty text/argument and [DONE]. Nano uses single-line SSE."""
    first = finish = usage = None
    named = False
    parts = []
    budget = 1 << 20
    while True:
        line = stream.readline(65537)
        budget -= len(line)
        require(line and len(line) <= 65536 and budget >= 0, "short or oversized SSE")
        if not line.strip():
            continue
        arrived = clock()
        require(arrived - start <= TIMEOUT * NS, "request timeout")
        require(line.startswith(b"data: "), "unexpected SSE field")
        if line.strip() == b"data: [DONE]":
            break
        event = decode(line[6:])
        require(not event.get("error") and event.get("model") == MODEL, "SSE error")
        require(usage is None, "event after usage")
        if event["choices"] == []:
            require(finish is not None, "early usage")
            usage = event["usage"]
            require(isinstance(usage, dict), "missing usage")
            continue
        (choice,) = event["choices"]
        require(count(choice["index"]) == 0 and finish is None, "unexpected choice")
        finish = choice["finish_reason"]
        delta = choice["delta"]
        require(not delta.get("reasoning_content"), "unexpected reasoning")
        piece = delta.get("content", "")
        if "tool_calls" in delta:
            require(agent == "tool" and not piece, "unexpected tool call")
            (call,) = delta["tool_calls"]
            require(count(call["index"]) == 0, "extra tool")
            function = call["function"]
            if not named:
                require(call.get("type") == "function" and call.get("id"), "no tool id")
                require(function.get("name") == "record", "wrong tool")
                named = True
            else:
                require("id" not in call and "name" not in function, "repeated tool")
            piece = function["arguments"]
        elif agent == "tool":
            require(not piece, "unexpected tool text")
        if piece:
            if first is None:
                first = arrived
            parts.append(piece)
    text = "".join(parts)
    require(first is not None and text.strip() and usage, "missing output or usage")
    if agent in ("tool", "schema"):
        text = canonical(decode(text))
    row = {
        "start_ns": start,
        "ttft_ns": first - start,
        "end_ns": arrived,
        "finish": finish,
        "sha256": digest(text),
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
    }
    check_reply(agent, row)
    require(
        count(usage["completion_tokens_details"]["reasoning_tokens"]) == 0, "reasoning"
    )
    require(
        count(usage["total_tokens"]) == row["prompt_tokens"] + row["completion_tokens"],
        "invalid usage",
    )
    return row


def gpu_sample(rows, power, requested=None):
    """Attribute single-device power only on an isolated host. Unknown stays null."""

    def positive(text, convert):
        try:
            value = convert(text)
            if value > 0 and math.isfinite(value):
                return value
        except (ValueError, TypeError):
            pass
        return None

    processes = (rows or "").strip().splitlines()
    require(len(processes) <= 1, "other GPU processes")
    pid, _, memory = (rows or "").partition(",")
    pid = positive(pid, int)
    require(not requested or not pid or pid == requested, "unexpected GPU process")
    return {
        "pid": pid,
        "mib": positive(memory, int) if pid else None,
        "watts": positive(power, float),
    }


class Distribution:
    """Nearest-rank upper bounds; 1024 bins/octave, <0.07% relative error."""

    def __init__(self):
        self.bins = Counter()

    def add(self, value):
        self.bins[math.ceil(1024 * math.log2(value))] += 1

    def summary(self):
        n = sum(self.bins.values())
        ranks = {}
        seen = 0
        for bucket, size in sorted(self.bins.items()):
            seen += size
            for p in (50, 95, 99):
                if 100 * seen >= p * n:
                    ranks.setdefault(f"p{p}", 2 ** (bucket / 1024))
        return ranks


class Totals:
    def __init__(self):
        self.counts = Counter()
        self.ttft = Distribution()
        self.latency = Distribution()
        self.rate = Distribution()

    def add(self, row):
        self.counts["requests"] += 1
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            self.counts[key] += row[key]
        self.counts["full_hits"] += row["cached_tokens"] == row["prompt_tokens"]
        latency = row["end_ns"] - row["start_ns"]
        self.ttft.add(row["ttft_ns"] / 1e6)
        self.latency.add(latency / 1e6)
        self.rate.add(row["completion_tokens"] * NS / latency)

    def summary(self):
        return {
            **self.counts,
            "ttft_ms": self.ttft.summary(),
            "latency_ms": self.latency.summary(),
            "tokens_s": self.rate.summary(),
        }


def check_metrics(current, previous=None, *, idle=False):
    require(current.keys() == METRICS.keys(), "missing server metrics")
    for key, value in current.items():
        count(value)
        if previous is None or key in ("running", "waiting"):
            continue
        if key in ("sessions", "context", "error", "cancelled", "rejected"):
            require(value == previous[key], f"unexpected change: {key}")
        else:
            require(value >= previous[key], f"counter reset: {key}")
    require(current["sessions"] >= 4 and current["context"] >= 32768, "server capacity")
    active = current["running"] + current["waiting"]
    require(active <= (0 if idle else 4), "server busy or other clients")
    require(current["accepted"] <= current["drafted"], "invalid MTP counters")
    if previous:
        require(
            current["accepted"] - previous["accepted"]
            <= current["drafted"] - previous["drafted"],
            "invalid MTP delta",
        )


class Resources:
    """Integrate measured board power over the interval bracketing all work."""

    def __init__(self):
        self.first = self.last = self.pid = None
        self.samples = self.peak = self.max_running = 0
        self.joules = 0.0
        self.missing = set()

    def add(self, row):
        before = self.last
        check_metrics(row["stats"], before and before["stats"], idle=before is None)
        self.max_running = max(self.max_running, row["stats"]["running"])
        timestamp = count(row["time_ns"])
        utc = count(row["utc_ns"])
        require(utc > 0, "missing UTC timestamp")
        power, pid, mib = row["watts"], row["pid"], row["mib"]
        if power is None:
            self.missing.add("power")
        else:
            require(
                type(power) in (float, int) and math.isfinite(power) and power > 0,
                "invalid watts",
            )
        if pid is None or mib is None:
            self.missing.add("memory")
        if pid is not None:
            require(count(pid) and self.pid in (None, pid), "GPU process changed")
            self.pid = pid
        if mib is not None:
            require(pid and count(mib), "invalid process memory")
            self.peak = max(self.peak, mib)
        if before:
            delta = timestamp - before["time_ns"]
            require(0 < delta <= 12 * NS and utc > before["utc_ns"], "sample gap")
            require(
                abs((utc - self.first["utc_ns"]) - (timestamp - self.first["time_ns"]))
                < NS,
                "wall clock changed",
            )
            if "power" not in self.missing:
                self.joules += (power + before["watts"]) * 0.5 * delta / NS
        else:
            self.first = row
        self.samples += 1
        self.last = row

    def summary(self, counts):
        first, last = self.first, self.last
        check_metrics(last["stats"], idle=True)
        delta = {key: last["stats"][key] - first["stats"][key] for key in METRICS}
        require(delta["completed"] == counts["requests"], "other requests")
        for key in ("prompt_tokens", "cached_tokens", "completion_tokens"):
            require(delta[key] == counts[key], f"unexpected delta: {key}")
        require(
            delta["computed"] == counts["prompt_tokens"] - counts["cached_tokens"],
            "other prefill",
        )
        if not delta["drafted"]:
            self.missing.add("MTP proposals")
        if self.max_running < len(AGENTS):
            self.missing.add("four running requests")
        memory = "memory" not in self.missing
        joules = None if "power" in self.missing else self.joules
        return {
            "samples": self.samples,
            "max_running": self.max_running,
            "start_utc_ns": first["utc_ns"],
            "end_utc_ns": last["utc_ns"],
            "context": first["stats"]["context"],
            "sessions": first["stats"]["sessions"],
            "gpu_pid": self.pid,
            "peak_process_mib": self.peak if memory else None,
            "memory_growth_mib": last["mib"] - first["mib"] if memory else None,
            "energy_joules": joules,
            "joules_per_generated_token": joules / counts["completion_tokens"]
            if joules
            else None,
            "mtp_drafted": delta["drafted"],
            "mtp_accepted": delta["accepted"],
            "mtp_acceptance": delta["accepted"] / delta["drafted"]
            if delta["drafted"]
            else None,
        }


def check_request(row, expected, last):
    agent, mode = row["agent"], row["mode"]
    require(agent in AGENTS and count(row["index"]) == expected, "missing request")
    require(mode == workload(agent, expected), "wrong workload")
    check_reply(agent, row)
    if mode in ("fresh", "replay", "edited"):
        require(row["prompt_tokens"] >= 32768, "short long-context request")
    if mode == "edited":
        require(row["cached_tokens"] < row["prompt_tokens"], "missing edit")
    elif mode != "replay":
        require(row["cached_tokens"] == 0, "fresh salt hit")
    start = count(row["start_ns"])
    latency = count(row["end_ns"]) - start
    require(0 < count(row["ttft_ns"]) <= latency <= TIMEOUT * NS, "invalid latency")
    if last is not None:
        require(0 <= start - last <= 2 * NS, "overlap or stalled client")


RECORDS = {
    "sample": {"type", "stats", "time_ns", "utc_ns", "mib", "pid", "watts"},
    "request": {
        "type",
        "agent",
        "mode",
        "index",
        "start_ns",
        "end_ns",
        "ttft_ns",
        "finish",
        "sha256",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
    },
    "end": {"type"},
}


def raw_lines(stream):
    return iter(lambda: stream.readline(8193), b"")


def summarize(lines):
    """Rebuild the entire gate from raw JSONL in bounded memory."""
    checksum = hashlib.sha256()
    resources = Resources()
    total, groups = Totals(), defaultdict(Totals)
    first, last, indices, lengths = {}, {}, Counter(), {}
    header = prior = None
    for line in lines:
        require(len(line) <= 8192 and line.endswith(b"\n"), "invalid record")
        checksum.update(line)
        row = decode(line)
        kind = row["type"]
        require(prior != "end", "trailing record")
        if header is None:
            require(kind == "run", "missing header")
            require(
                len(row["run_id"]) == 32 and len(bytes.fromhex(row["run_id"])) == 16,
                "bad run id",
            )
            duration = count(row["duration"])
            expected = {"type": "run", **metadata(row["run_id"], duration)}
            require(
                duration and canonical(row) == canonical(expected),
                "invalid run settings",
            )
            header = row
            prior = kind
            continue
        require(row.keys() == RECORDS.get(kind), "failure or malformed record")
        if kind == "sample":
            resources.add(row)
        elif kind == "request":
            require(resources.first, "missing initial resources")
            agent = row["agent"]
            check_request(row, indices[agent], last.get(agent))
            mode = "fresh" if row["mode"] == "replay" else row["mode"]
            tokens = row["prompt_tokens"]
            require(lengths.setdefault(mode, tokens) == tokens, "prompt length changed")
            require(
                tokens + LIMIT <= resources.first["stats"]["context"], "over context"
            )
            indices[agent] += 1
            first.setdefault(agent, row["start_ns"])
            last[agent] = row["end_ns"]
            total.add(row)
            groups[row["mode"]].add(row)
        else:
            require(
                kind == "end" and prior == "sample", "failure or missing final sample"
            )
        prior = kind
    require(prior == "end" and set(indices) == set(AGENTS), "incomplete run")
    require(max(first.values()) - min(first.values()) <= 2 * NS, "staggered agents")
    concurrent = min(last.values()) - max(first.values())
    require(
        duration * NS <= concurrent <= (duration + TIMEOUT + 2) * NS,
        "insufficient concurrent time",
    )
    require(
        0 <= min(first.values()) - resources.first["time_ns"] <= 12 * NS, "late start"
    )
    require(
        0 <= resources.last["time_ns"] - max(last.values()) <= 12 * NS, "late sample"
    )
    readings = resources.summary(total.counts)
    if groups.keys() != PROMPTS.keys() or not groups["replay"].counts["full_hits"]:
        resources.missing.add("long prompt cycle with cache hit")
    status = "incomplete" if resources.missing else "passed"
    elapsed = (max(last.values()) - min(first.values())) / NS
    return {
        "status": "smoke" if header["smoke"] else status,
        "missing": sorted(resources.missing),
        "raw_sha256": checksum.hexdigest(),
        "run": header,
        "concurrent_seconds": concurrent / NS,
        "elapsed_seconds": elapsed,
        "agents": dict(indices),
        "errors": 0,
        "total": total.summary(),
        "workloads": {key: value.summary() for key, value in groups.items()},
        "aggregate_tokens_s": total.counts["completion_tokens"] / elapsed,
        **readings,
    }


def validate(lines, report):
    require(report.get("status") == "passed", "incomplete or smoke run")
    expected = summarize(lines)
    require(
        canonical(expected) == canonical(report), "report does not match raw records"
    )


def parse_metrics(data):
    names = {name: key for key, name in METRICS.items()}
    stats = {}
    for line in data.splitlines():
        name, _, raw = line.partition(" ")
        if name in names:
            key = names[name]
            require(key not in stats, "duplicate metric")
            stats[key] = count(int(raw))
    require(len(stats) == len(names), "missing server metrics")
    return stats


def nvidia_smi(query):
    try:
        return subprocess.check_output(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None


class Server:
    """One direct connection per request, no proxies, redirects or shared sockets."""

    def __init__(self, pid):
        url = urlsplit(os.getenv("NANO_BASE_URL", "http://127.0.0.1:18765/v1"))
        require(
            url.scheme in ("http", "https")
            and url.hostname in ("localhost", "127.0.0.1", "::1")
            and url.path.rstrip("/") == "/v1"
            and not (url.username or url.password or url.query or url.fragment),
            "expected a local /v1 endpoint",
        )
        self.host = "127.0.0.1" if url.hostname == "localhost" else url.hostname
        self.port = url.port
        self.client = (
            http.client.HTTPConnection
            if url.scheme == "http"
            else http.client.HTTPSConnection
        )
        self.pid = pid
        key = os.getenv("NANO_API_KEY_FILE")
        metrics_key = os.getenv("NANO_METRICS_KEY_FILE", key)
        keys = {
            path: Path(path).read_text().rstrip("\r\n") if path else None
            for path in (key, metrics_key)
        }
        self.api_key, self.metrics_key = keys[key], keys[metrics_key]

    @contextmanager
    def open(self, path, key, body=None):
        conn = self.client(self.host, self.port, timeout=TIMEOUT if body else 5)
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        try:
            conn.request("POST" if body else "GET", path, body, headers)
            with conn.getresponse() as response:
                require(response.status == 200, f"HTTP status {response.status}")
                yield response
        finally:
            conn.close()

    def request(self, agent, body, start):
        with self.open(
            "/v1/chat/completions", self.api_key, json.dumps(body).encode()
        ) as stream:
            require(
                stream.headers.get_content_type() == "text/event-stream", "expected SSE"
            )
            return consume(stream, agent, start)

    def probe(self):
        gpu = gpu_sample(
            nvidia_smi("--query-compute-apps=pid,used_memory"),
            nvidia_smi("--query-gpu=power.draw"),
            self.pid,
        )
        stamp = {"time_ns": time.monotonic_ns(), "utc_ns": time.time_ns()}
        with self.open("/metrics", self.metrics_key) as response:
            data = response.read(262145)
        require(len(data) <= 262144, "oversized metrics")
        return {**stamp, **gpu, "stats": parse_metrics(data.decode())}


def collect(stream, duration, request, probe, clock=time.monotonic_ns):
    run_id = secrets.token_hex(16)
    lock, stop = Lock(), Event()
    issued = 0
    starts = {}
    readings = Resources()
    ready = Barrier(len(AGENTS), timeout=5)

    def write(kind, **fields):
        with lock:
            print(canonical({"type": kind, **fields}), file=stream, flush=True)

    def sample():
        row = probe()
        write("sample", **row)
        readings.add(row)
        stats = row["stats"]
        arrived = stats["completed"] - readings.first["stats"]["completed"]
        with lock:
            require(
                arrived + stats["running"] + stats["waiting"] <= issued, "other client"
            )

    def worker(agent):
        nonlocal issued
        ready.wait()
        index, last = 0, None
        while not stop.is_set():
            body = payload(agent, index, run_id)
            with lock:
                issued += 1
                start = clock()
                starts.setdefault(agent, start)
            try:
                result = request(agent, body, start)
                row = dict(
                    agent=agent, index=index, mode=workload(agent, index), **result
                )
                check_request(row, index, last)
            except LIVE_ERRORS as exc:
                stop.set()
                raise Invalid(f"{agent} request {index}: {diagnostic(exc)}") from None
            write("request", **row)
            last = row["end_ns"]
            # Start the shared duration at the last client's first POST.
            with lock:
                if (
                    len(starts) == len(AGENTS)
                    and last >= max(starts.values()) + duration * NS
                ):
                    return
            index += 1

    write("run", **metadata(run_id, duration))
    sample()
    with ThreadPoolExecutor(max_workers=4) as pool:
        try:
            pending = {pool.submit(worker, agent) for agent in AGENTS}
            deadline = clock() + INTERVAL * NS
            while pending:
                done, pending = wait(
                    pending,
                    max(0, deadline - clock()) / NS,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    future.result()
                if pending and clock() >= deadline:
                    sample()
                    deadline = clock() + INTERVAL * NS
        finally:
            stop.set()
            ready.abort()
    sample()
    write("end")


def diagnostic(exc):
    return str(exc) if isinstance(exc, Invalid) else type(exc).__name__


def live(args):
    directory = args.output
    directory.mkdir(mode=0o700)
    target = directory / "report.json"
    raw = directory / "raw.jsonl"
    with target.open("x") as out:
        print('{"status":"incomplete","reason":"run unfinished"}', file=out)
    try:
        with raw.open("x") as stream:
            try:
                server = Server(args.gpu_pid)
                collect(stream, args.duration, server.request, server.probe)
            except LIVE_ERRORS as exc:
                print(
                    canonical({"type": "error", "reason": diagnostic(exc)}), file=stream
                )
                raise
        with raw.open("rb") as stream:
            report = summarize(raw_lines(stream))
    except LIVE_ERRORS as exc:
        report = {"status": "incomplete", "errors": 1, "reason": diagnostic(exc)}
    temporary = directory / "report.tmp"
    with temporary.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        print(file=out)
    temporary.replace(target)
    return report


def self_test():
    """Entirely synthetic; never load credentials, open sockets or run nvidia-smi."""
    from io import BytesIO, StringIO
    from unittest import TestCase

    test = TestCase()

    def frame(delta=None, finish=None, usage=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        data = {
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "choices": [choice] if delta is not None else [],
            "usage": usage,
        }
        return b"data: " + json.dumps(data).encode() + b"\n\n"

    usage = {
        "prompt_tokens": 40,
        "completion_tokens": 12,
        "total_tokens": 52,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    role = frame({"role": "assistant"})
    done = frame(usage=usage) + b"data: [DONE]\n"
    text = frame({"content": '{"city":"Paris","count":3}'})
    schema = role + frame({"content": ""}) + text + frame({}, "stop") + done

    def call(args, **fields):
        function = {"arguments": args, **fields}
        entry = {"index": 0, "function": function}
        if fields:
            entry.update(id="call-1", type="function")
        return frame({"tool_calls": [entry]})

    tool = (
        role
        + call("", name="record")
        + call('{"count":3,')
        + call('"city":"Paris"}')
        + frame({}, "tool_calls")
        + done
    )

    def parse(data, agent="schema"):
        return consume(BytesIO(data), agent, 0, iter(range(1, 100)).__next__)

    row = parse(schema)
    test.assertEqual(row.get("ttft_ns"), 3)
    test.assertEqual(row["completion_tokens"], 12)
    test.assertEqual(parse(tool, "tool")["sha256"], row["sha256"])
    test.assertNotIn("Paris", json.dumps(row))
    for bad in (
        schema[:-9],
        schema.replace(b"Paris", b"London"),
        schema.replace(b":3}", b":3.0}"),
        schema.replace(b":3}", rb":3,\"count\":3}"),
        schema.replace(b"stop", b"length"),
        schema.replace(b"52", b"51"),
        schema.replace(done, b"data: [DONE]\n"),
        schema.replace(text, b""),
        schema.replace(text, b'data: {"error":"private"}\n\n'),
        b"data: " + b" " * 100000 + schema,
    ):
        with test.assertRaises(ValueError):
            parse(bad)
    for bad in (
        tool.replace(b"record", b"other"),
        tool.replace(b"Paris", b"Lyon"),
        tool.replace(call("", name="record"), b""),
        tool.replace(b'"index": 0', b'"index": 1'),
        tool.replace(b"tool_calls", b"stop"),
    ):
        with test.assertRaises(ValueError):
            parse(bad, "tool")

    fresh, replay, edited = [payload("prose", i, "run") for i in (1, 2, 3)]
    test.assertEqual(fresh, replay)
    test.assertEqual(fresh["cache_salt"], edited["cache_salt"])
    test.assertNotEqual(fresh["messages"], edited["messages"])
    test.assertNotEqual(fresh["cache_salt"], payload("prose", 5, "run")["cache_salt"])
    test.assertIn("tools", payload("tool", 0, "run"))
    test.assertIn("response_format", payload("schema", 0, "run"))

    test.assertEqual(
        gpu_sample("17, 87654\n", "45.5\n"),
        {"pid": 17, "mib": 87654, "watts": 45.5},
    )
    for power in ("[N/A]", "nan", "-1", "", None):
        test.assertIsNone(gpu_sample("17, [N/A]", power)["watts"])
    test.assertIsNone(gpu_sample(None, "22")["mib"])
    for rows in ("17, 700\n99, 123", "99, 123"):
        with test.assertRaises(ValueError):
            gpu_sample(rows, "30", 17)

    def fixture(seconds=86400, change=None):
        stats = dict.fromkeys(METRICS, 0)
        stats.update(sessions=4, context=524288)

        def line(kind, **values):
            event = {"type": kind, **values}
            if change:
                change(event)
            return (json.dumps(event) + "\n").encode()

        yield line(
            "run",
            version=1,
            run_id="a" * 32,
            duration=seconds,
            smoke=seconds < 86400,
            model=MODEL,
            seed=42,
            temperature=0,
            max_tokens=128,
            prompt_sha256={k: digest(v) for k, v in PROMPTS.items()},
        )
        for sec in range(0, seconds + 1, 10):
            if sec and sec % 120 == 0:
                index = sec // 120 - 1
                for agent in ("code", "prose", "tool", "schema"):
                    mode = workload(agent, index)
                    tokens = 40000 if mode in ("fresh", "replay", "edited") else 40
                    hit = {"replay": tokens, "edited": 20480}.get(mode, 0)
                    stats["completed"] += 1
                    stats["prompt_tokens"] += tokens
                    stats["computed"] += tokens - hit
                    stats["cached_tokens"] += hit
                    stats["completion_tokens"] += 12
                    stats["drafted"] += 6
                    stats["accepted"] += 3
                    yield line(
                        "request",
                        agent=agent,
                        index=index,
                        mode=mode,
                        **{
                            **row,
                            "start_ns": (sec - 120) * NS,
                            "end_ns": sec * NS,
                            "ttft_ns": NS,
                            "prompt_tokens": tokens,
                            "cached_tokens": hit,
                            "finish": "tool_calls" if agent == "tool" else "stop",
                        },
                    )
            stats["running"] = 4 if 0 < sec < seconds else 0
            yield line(
                "sample",
                stats=stats,
                time_ns=sec * NS,
                utc_ns=(1_800_000_000 + sec) * NS,
                mib=90000 + sec,
                pid=17,
                watts=40 if sec % 20 else 60,
            )
        yield line("end")

    report = summarize(fixture())
    test.assertEqual(report.get("status"), "passed")
    test.assertEqual(report["concurrent_seconds"], 86400)
    test.assertEqual(report["total"]["requests"], 2880)
    test.assertEqual(report["mtp_acceptance"], 0.5)
    test.assertEqual(report["joules_per_generated_token"], 125)
    test.assertEqual(report["memory_growth_mib"], 86400)
    test.assertEqual(report["run"].get("temperature"), 0)
    test.assertEqual(report["run"]["seed"], 42)
    test.assertEqual(
        report["run"]["prompt_sha256"]["fresh"], digest(fresh["messages"][0]["content"])
    )
    test.assertEqual(report.get("max_running"), 4)
    dist = Distribution()
    for i in range(1, 101):
        dist.add(i)
    for p in (50, 95, 99):
        test.assertAlmostEqual(dist.summary()[f"p{p}"], p, delta=p * 0.001)
    for metric, expected in (
        ("ttft_ms", 1000),
        ("latency_ms", 120000),
        ("tokens_s", 0.1),
    ):
        for tag in ("p50", "p95", "p99"):
            test.assertAlmostEqual(
                report["total"][metric][tag], expected, delta=expected * 0.001
            )
    validate(fixture(), report)
    short = summarize(fixture(480))
    test.assertEqual(short["status"], "smoke")
    for invalid in (short, {**short, "status": "passed"}, report):
        with test.assertRaises(ValueError):
            validate(fixture(480), invalid)
    for key in ("total", "mtp_acceptance", "memory_growth_mib", "raw_sha256"):
        with test.assertRaises(ValueError, msg=key):
            validate(fixture(), {k: v for k, v in report.items() if k != key})

    def modify(kind, **updates):
        def change(event):
            if event["type"] == kind:
                event.update(updates)

        return change

    no_power = summarize(fixture(480, modify("sample", watts=None)))
    test.assertIsNone(no_power["joules_per_generated_token"])
    test.assertIn("power", no_power["missing"])

    def missing(event):
        if event["type"] == "sample":
            event.update(mib=None, watts=None)
            event["stats"].update(drafted=0, accepted=0, running=0)

    incomplete = summarize(fixture(change=missing))
    test.assertEqual(incomplete["status"], "incomplete")
    test.assertIsNone(incomplete["memory_growth_mib"])
    test.assertIsNone(incomplete["mtp_acceptance"])
    test.assertIn("four running requests", incomplete["missing"])
    with test.assertRaises(ValueError):
        validate(fixture(change=missing), {**incomplete, "status": "passed"})
    for change in (
        modify("request", agent="code"),
        modify("request", error=True),
        modify("request", ttft_ns=0),
        modify("request", ttft_ns=121 * NS),
        modify("request", finish="length"),
        modify("request", cached_tokens=True),
        modify("request", mode="edited"),
        modify("request", start_ns=20 * NS),
        modify("request", completion_tokens=-1),
        modify("sample", watts=float("nan")),
        modify("sample", time_ns=0),
        modify("sample", utc_ns=10),
        modify("run", smoke=False),
        modify("run", duration=86400, smoke=False),
        modify("run", seed=41),
        modify("end", type="error"),
        lambda e: e.pop("mib", None),
        lambda e: e.get("stats", {}).update(waiting=1),
        lambda e: e.get("stats", {}).update(completed=0),
        lambda e: e.get("stats", {}).update(completion_tokens=0),
        lambda e: e.get("stats", {}).update(accepted=1000),
        lambda e: e.get("stats", {}).update(rejected=e.get("time_ns", 0)),
    ):
        with test.assertRaises((ValueError, KeyError)):
            summarize(fixture(480, change))
    with test.assertRaises(ValueError):
        summarize(list(fixture(480))[:-1])

    before = decode(list(fixture(120))[1])
    scrape = "".join(
        f"{key} {before['stats'][name]}\n" for name, key in METRICS.items()
    )
    test.assertEqual(parse_metrics(scrape), before["stats"])
    for bad in ("", scrape * 2, scrape.replace(" 0\n", " -1\n")):
        with test.assertRaises(ValueError):
            parse_metrics(bad)

    after = {**before, "time_ns": NS + 1000, "utc_ns": before["utc_ns"] + NS + 1000}
    after["stats"] = {
        **before["stats"],
        "completed": 4,
        "computed": 160,
        "prompt_tokens": 160,
        "completion_tokens": 48,
        "drafted": 24,
        "accepted": 12,
    }
    barrier = Barrier(4, timeout=2)
    log = StringIO()

    def request(agent, body, start):
        test.assertTrue(body["stream_options"]["include_usage"])
        barrier.wait()
        return {
            **parse(tool if agent == "tool" else schema, agent),
            "start_ns": start,
            "end_ns": start + NS + 100,
        }

    collect(log, 1, request, iter((before, after)).__next__, iter(range(50)).__next__)
    test.assertEqual(summarize(BytesIO(log.getvalue().encode()))["status"], "smoke")
    test.assertEqual(decode(log.getvalue().splitlines()[0])["seed"], 42)
    events = [decode(line) for line in log.getvalue().splitlines()]
    test.assertEqual(
        len({event["start_ns"] for event in events if event["type"] == "request"}), 4
    )
    test.assertNotIn("Paris", log.getvalue())

    def failed(agent, *_):
        raise OSError("private")

    with test.assertRaisesRegex(
        Invalid, r"^(code|prose|schema|tool) request 0: OSError$"
    ):
        collect(StringIO(), 1, failed, lambda: before)
    with test.assertRaises(ValueError):
        collect(
            StringIO(),
            1,
            lambda *_: test.fail("busy server"),
            lambda: {**before, "stats": {**before["stats"], "running": 1}},
        )
    print("endurance self-test passed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="offline fixtures")
    mode.add_argument(
        "--validate", type=Path, metavar="DIRECTORY", help="offline full gate"
    )
    mode.add_argument(
        "--duration", type=int, metavar="SECONDS", help="authorized live run"
    )
    parser.add_argument("--output", type=Path, metavar="DIRECTORY")
    parser.add_argument(
        "--smoke", action="store_true", help="required for less than 24h"
    )
    parser.add_argument(
        "--gpu-pid", type=int, help="expected inference PID on the host"
    )
    args = parser.parse_args()
    if args.duration is None:
        if args.output or args.smoke or args.gpu_pid is not None:
            parser.error("live options require --duration")
        if args.self_test:
            return self_test()
        try:
            with (args.validate / "report.json").open("rb") as stream:
                data = stream.read(65537)
                require(len(data) <= 65536, "oversized report")
                report = decode(data)
            with (args.validate / "raw.jsonl").open("rb") as stream:
                validate(raw_lines(stream), report)
        except INPUT_ERRORS as exc:
            sys.exit(f"incomplete: {diagnostic(exc)}")
    else:
        if args.duration <= 0 or not args.output or args.smoke != (args.duration < DAY):
            parser.error(
                "provide positive --duration and new --output; use --smoke only below 86400 seconds"
            )
        if args.gpu_pid is not None and args.gpu_pid < 1:
            parser.error("expected a positive PID")
        try:
            report = live(args)
        except OSError as exc:
            sys.exit(f"cannot create fresh evidence: {diagnostic(exc)}")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] == "incomplete")


if __name__ == "__main__":
    sys.exit(main())
