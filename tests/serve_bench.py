"""Compare direct native and published Docker HTTP paths on one idle Spark."""

import hashlib
import json
import secrets
import statistics
import time
from urllib.error import HTTPError

from nano_http import BASE, KEY, send

INPUT = 4096
OUTPUT = 96
PAIRS = 5


def check_access():
    with send(BASE.removesuffix("/v1") + "/health", key=None) as res:
        assert json.load(res) == {"status": "ok"}
    if KEY is not None:
        for key in (None, "0" * len(KEY)):
            try:
                with send(BASE + "/models", key=key):
                    raise AssertionError("unauthorized model discovery")
            except HTTPError as err:
                assert err.code == 401 and err.headers["WWW-Authenticate"] == "Bearer"
                assert json.load(err)["error"]["type"] == "authentication_error"
    with send(BASE + "/models") as res:
        return json.load(res)["data"][0]["max_model_len"]


def tokens(text):
    with send(BASE + "/tokenize", {"prompt": text, "add_special_tokens": False}) as res:
        return json.load(res)["tokens"]


def measure(prompt, salt, cached):
    body = {
        "prompt": prompt,
        "add_special_tokens": False,
        "max_tokens": OUTPUT,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
        "cache_salt": salt,
    }
    start = time.perf_counter()
    chunks = []
    usage = None
    with send(BASE + "/completions", body) as res:
        for line in res:
            if line.strip() == b"data: [DONE]":
                end = time.perf_counter()
                break
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                if choice["text"]:
                    if not chunks:
                        first = time.perf_counter()
                    chunks.append(choice["text"])
        else:
            raise AssertionError("missing [DONE]")
    assert chunks and usage["completion_tokens"] == OUTPUT
    assert usage["prompt_tokens"] == INPUT
    assert usage["prompt_tokens_details"]["cached_tokens"] == cached
    return "".join(chunks), (first - start) * 1000, end - start


def run():
    context = check_access()
    filler = tokens("The tide rises and falls. The shore is quiet. " * 512)
    question = tokens("\nWrite a detailed explanation of the causes of tides.")
    task = question + [4, 34, 35]
    prompt = [1, 3] + filler[: INPUT - len(task) - 2] + task
    assert len(prompt) == INPUT
    reference, _, _ = measure(prompt, secrets.token_hex(16), 0)
    samples = {"cold": [], "cached": []}
    for _ in range(PAIRS):
        salt = secrets.token_hex(16)
        for name, count in (("cold", 0), ("cached", INPUT)):
            text, first_ms, total_s = measure(prompt, salt, count)
            assert text == reference
            samples[name].append((first_ms, total_s))
    result = {
        "context": context,
        "prompt": INPUT,
        "output": OUTPUT,
        "sha256": hashlib.sha256(reference.encode()).hexdigest(),
        "samples_ms_s": samples,
    }
    for name, rows in samples.items():
        first, total = map(statistics.median, zip(*rows))
        result[name] = {
            "first_ms": round(first, 2),
            "total_s": round(total, 4),
            "end_to_end_tokens_s": round(OUTPUT / total, 2),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
