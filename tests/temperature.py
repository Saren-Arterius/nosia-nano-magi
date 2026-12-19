"""Check sampling, cache replay and mixed streams on an idle HTTP server."""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError

from nano_http import BASE, send
from stream_tools import chat

PROMPT = "The traveler opened the door and discovered"


def complete(*, salt, prompt=PROMPT, **options):
    body = {
        "prompt": prompt,
        "max_tokens": 48,
        "ignore_eos": True,
        "cache_salt": salt,
        **options,
    }
    with send(BASE + "/completions", body) as response:
        reply = json.load(response)
    assert reply["usage"]["completion_tokens"] == body["max_tokens"]
    return reply["choices"][0]["text"], reply["usage"]


def run():
    salt = uuid.uuid4().hex
    greedy, usage = complete(salt=salt)
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0
    settings = [
        {"temperature": t, "seed": s} for t, s in [(0, 0), (0.7, -5), (1, 0), (2, 9)]
    ]

    def generate(params):
        return complete(salt=salt, **params)[0]

    expected = list(map(generate, settings))
    assert expected[0] == greedy and len(set(expected)) == len(settings)
    text, usage = complete(salt=salt, **settings[1])
    assert text == expected[1]
    assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"]
    assert complete(salt=salt, temperature=0.7, seed=3)[0] != text
    for k in (-1, 0, 262144):
        assert generate({**settings[1], "top_k": k, "top_p": 1}) == text
    assert generate({"temperature": 0, "top_k": 5, "top_p": 0.2}) == greedy
    leader = generate({**settings[3], "top_k": 1})
    assert generate({**settings[1], "top_k": 1}) == leader
    assert generate({**settings[2], "top_p": 0}) == leader
    filtered = [
        {**settings[3], "top_k": 5},
        {**settings[2], "top_p": 0.8},
        {**settings[1], "top_k": 40, "top_p": 0.9},
    ]
    for params, unfiltered in zip(filtered, reversed(expected[1:]), strict=True):
        result = generate(params)
        assert result != unfiltered
        assert result == complete(salt=uuid.uuid4().hex, **params)[0]
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(generate, [settings[1], params])) == [text, result]
    assert generate({"temperature": 1}) != generate({"temperature": 1})
    # An exact hit restores scores, not the previously selected first token.
    first = [
        complete(salt=salt, temperature=2, seed=seed, max_tokens=1)[0]
        for seed in range(8)
    ]
    assert len(set(first)) > 1
    for seed, token in enumerate(first):
        assert token == complete(salt=salt, temperature=2, seed=seed, max_tokens=1)[0]
    for start in (0, 2):
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert (
                list(pool.map(generate, settings[start : start + 2]))
                == expected[start : start + 2]
            )

    history = [{"role": "user", "content": "Describe a lighthouse during a storm."}]
    options = {
        "temperature": 0.7,
        "top_k": 40,
        "top_p": 0.9,
        "seed": 42,
        "max_tokens": 96,
        "tool_choice": "none",
        "cache_salt": salt,
    }
    plain = chat(history, False, **options)
    deltas, reason = chat(history, True, **options)
    assert reason == plain["finish_reason"]
    for field in ("reasoning_content", "content"):
        assert "".join(d.get(field, "") for d in deltas) == plain["message"].get(
            field, ""
        )

    # Warm an aligned checkpoint without saving logits at that position.
    prefix = [1] + [1200] * 2047
    complete(salt=salt, prompt=prefix + [1300], max_tokens=1)
    replay, usage = complete(salt=salt, prompt=prefix, **filtered[2])
    assert usage["prompt_tokens_details"]["cached_tokens"] == len(prefix)
    assert replay == complete(salt=uuid.uuid4().hex, prompt=prefix, **filtered[2])[0]

    # Each choice gets its own random stream. Reconstruct the two individual
    # requests independently, then compare buffered and multiplexed results.
    params = {
        **filtered[2],
        "n": 2,
        "prompt": PROMPT,
        "max_tokens": 48,
        "ignore_eos": True,
    }
    expected = []
    for i in range(2):
        seed = (params["seed"] + i * 0x9E3779B97F4A7C15 + 2**63) % 2**64 - 2**63
        expected.append(generate({**filtered[2], "seed": seed}))
    with send(BASE + "/completions", params) as response:
        group = json.load(response)
    assert [c["index"] for c in group["choices"]] == [0, 1]
    assert [c["text"] for c in group["choices"]] == expected
    assert group["usage"]["completion_tokens"] == 96
    with send(
        BASE + "/completions",
        {**params, "stream": True, "stream_options": {"include_usage": True}},
    ) as response:
        lines = [line[6:].strip() for line in response if line.startswith(b"data: ")]
    assert lines.pop() == b"[DONE]"
    frames = list(map(json.loads, lines))
    assert frames.pop()["usage"]["completion_tokens"] == 96
    for index in range(2):
        chunks = [
            c for frame in frames for c in frame["choices"] if c["index"] == index
        ]
        assert "".join(c["text"] for c in chunks) == expected[index]
        assert chunks[-1]["finish_reason"] == "length"

    for bad in [
        {"temperature": -1},
        {"temperature": 2.1},
        {"seed": 0.1},
        {"n": 5},
        {"top_k": 2.5},
        {"top_k": -2},
        {"top_k": 262145},
        {"top_p": -0.01},
        {"top_p": 1.01},
    ]:
        try:
            complete(salt=salt, **{"temperature": 0.7, **bad})
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError(bad)
    print(
        "Greedy, sampling, top-k/top-p, seed, SSE, cache, mixed batches and HTTP bounds passed."
    )


if __name__ == "__main__":
    run()
