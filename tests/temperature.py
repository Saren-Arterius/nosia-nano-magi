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
    replay, usage = complete(salt=salt, prompt=prefix, **settings[1])
    assert usage["prompt_tokens_details"]["cached_tokens"] == len(prefix)
    assert replay == complete(salt=uuid.uuid4().hex, prompt=prefix, **settings[1])[0]

    for bad in [
        {"temperature": -1},
        {"temperature": 2.1},
        {"seed": 0.1},
        {"n": 2},
        {"top_k": 5},
        {"top_p": 0.8},
    ]:
        try:
            complete(salt=salt, **{"temperature": 0.7, **bad})
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError(bad)
    print(
        "Greedy, sampling, seed, SSE, exact/aligned cache, mixed batches and HTTP bounds passed."
    )


if __name__ == "__main__":
    run()
