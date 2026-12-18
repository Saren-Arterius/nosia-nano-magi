"""Exercise a real 512K prefill, independent replays and the last decode position."""

import concurrent.futures
import json
import os
import secrets
import time
import urllib.error

from nano_http import BASE, send

CONTEXT = 524288
SESSIONS = int(os.environ.get("NANO_SESSIONS", "4"))


def request(url, **body):
    with send(url, body or None, timeout=1800) as response:
        return json.load(response)


def tokens(text):
    return request(
        BASE.removesuffix("/v1") + "/tokenize", prompt=text, add_special_tokens=False
    )["tokens"]


def complete(ids, salt, count, cached, force=False):
    start = time.monotonic()
    result = request(
        BASE + "/completions",
        prompt=ids,
        add_special_tokens=False,
        temperature=0,
        cache_salt=salt,
        max_tokens=count,
        ignore_eos=force,
    )
    usage = result["usage"]
    assert usage["prompt_tokens"] == len(ids)
    assert usage["prompt_tokens_details"]["cached_tokens"] == cached, usage
    if force:
        assert (
            usage["total_tokens"] == CONTEXT
            and result["choices"][0]["finish_reason"] == "length"
        )
    text = result["choices"][0]["text"]
    print(
        f"{len(ids)} input, {cached} cached, {usage['completion_tokens']} generated, "
        f"{time.monotonic() - start:.2f}s: {text[:80]!r}",
        flush=True,
    )
    return text


def run():
    model = request(BASE + "/models")["data"][0]
    assert model["max_model_len"] == CONTEXT, model
    assert 2 <= SESSIONS <= 4
    seed = secrets.token_hex(8)
    filler = tokens("The tide rises and falls. The shore is quiet. " * 128)
    marker = tokens("\nThe archive access code is BLUE-48217. Remember this code.\n")
    question = tokens(
        "\nWhat is the archive access code? Reply with the code only."
    ) + [4, 34, 35]
    prefix = [1, 3] + filler[:512] + marker
    size = CONTEXT - 64 - len(prefix) - len(question)
    ids = prefix + (filler * (size // len(filler) + 1))[:size] + question
    try:
        complete(ids, seed, 65, 0)
    except urllib.error.HTTPError as error:
        assert error.code == 400 and str(CONTEXT) in error.read().decode()
    else:
        raise AssertionError("accepted an overlong request")
    answer = complete(ids, seed, 64, 0)
    cases = [(ids, seed, answer)]
    for i in range(1, SESSIONS):
        other = (
            [1, 3]
            + filler[:128]
            + tokens(f"\nRepeat the number {100 + i}.")
            + [4, 34, 35]
        )
        salt = f"{seed}-{i}"
        cases.append((other, salt, complete(other, salt, 64, 0)))
    with concurrent.futures.ThreadPoolExecutor(SESSIONS) as pool:
        jobs = [pool.submit(complete, p, salt, 64, len(p)) for p, salt, _ in cases]
        for job, (_, _, expected) in zip(jobs, cases):
            assert job.result() == expected
    extended = ids[: -len(question)] + filler[:62] + question
    complete(extended, seed, 2, len(ids) // 2048 * 2048, force=True)
    assert "BLUE-48217" in answer, answer
    print(f"512K retrieval, boundary and {SESSIONS} independent cache replays passed.")


if __name__ == "__main__":
    run()
