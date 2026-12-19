"""Client half of the Rust socket test. Only contacts the test's ephemeral port."""

import os
import sys

import httpx
import openai
from compatibility import (
    SUPPORTED,
    UNSUPPORTED,
    check_client,
    check_schemas,
    reject,
    user,
)


def choices(client, model, n, chat, stream):
    create = client.chat.completions.create if chat else client.completions.create
    data = {"messages": [user("Hello")]} if chat else {"prompt": [1, 1000, 1001]}
    if chat:
        data["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        data["stream_options"] = {"include_usage": True}
    answer = create(
        model=model,
        temperature=0.7,
        seed=-1,
        n=n,
        max_tokens=n + 1,
        stream=stream,
        **data,
    )
    if not stream:
        assert [c.index for c in answer.choices] == list(range(n))
        assert all(c.finish_reason == "stop" for c in answer.choices)
        texts = [c.message.content if chat else c.text for c in answer.choices]
        usage = answer.usage
    else:
        texts = [""] * n
        usage = None
        finished = []
        ids = set()
        with answer:
            for event in answer:
                ids.add(event.id)
                assert usage is None
                if not event.choices:
                    usage = event.usage
                    assert usage and len(finished) == n
                    continue
                assert event.usage is None
                for c in event.choices:
                    i = c.index
                    assert 0 <= i < n and i not in finished
                    texts[i] += (c.delta.content if chat else c.text) or ""
                    if c.finish_reason is not None:
                        assert c.finish_reason == "stop"
                        finished.append(i)
        assert answer.response.is_closed and len(ids) == 1
        assert finished == list(reversed(range(n)))
    assert texts == ["abc" * (i + 1) for i in range(n)]
    assert usage and usage.completion_tokens == n * (n + 3) // 2
    assert (
        usage.prompt_tokens > 0
        and usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    )
    assert usage.prompt_tokens_details.cached_tokens == 0


def check_boundary(client, model, context, limit):
    # Reserve two tokens per choice. All choices share the same input IDs.
    prompt = [1] + [1200] * (context - 4) + [262143]
    create = client.completions.create
    response = create(model=model, prompt=prompt, max_tokens=2, n=limit)
    assert [choice.index for choice in response.choices] == list(range(limit))
    assert all(
        choice.text == "abc" and choice.finish_reason == "stop"
        for choice in response.choices
    )
    assert response.usage.prompt_tokens == context - 2
    assert response.usage.completion_tokens == 2 * limit
    assert response.usage.total_tokens == context - 2 + 2 * limit
    reject(
        create,
        f"expected a nonempty prompt, min_tokens <= max_tokens and total tokens <= {context}",
        model=model,
        prompt=prompt,
        max_tokens=3,
        n=limit,
    )
    prompt[-1] += 1
    reject(
        create,
        "unknown Tekken token 262144",
        model=model,
        prompt=prompt,
        max_tokens=2,
        n=limit,
    )
    print(
        f"Boundary: {context - 2} prompt IDs plus two tokens per choice, overflow and last ID checked"
    )


def main():
    if not __debug__:
        raise SystemExit("SDK tests require assertions")
    port, context, limit = map(int, sys.argv[1:])
    key = os.environ["NANO_SOCKET_FIXTURE"]
    assert 1024 <= port <= 65535 and limit in (2, 4) and len(key) == 64
    assert "NANO_API_KEY_FILE" not in os.environ and "OPENAI_API_KEY" not in os.environ
    total = 0

    def request(req):
        nonlocal total
        assert req.url.host == "127.0.0.1" and req.url.port == port
        total += 1

    with openai.OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key=key,
        http_client=httpx.Client(
            trust_env=False, follow_redirects=False, event_hooks={"request": [request]}
        ),
        max_retries=0,
        timeout=10,
    ) as client:
        try:
            client.with_options(api_key="invalid").models.list()
        except openai.AuthenticationError as e:
            assert e.status_code == 401
        else:
            raise AssertionError("invalid test key accepted")
        (model,) = client.models.list().data
        assert (
            model.max_model_len == context
            and model.id == "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        )
        check_client(client, model.id)
        check_schemas(client.chat.completions.create, model.id, SUPPORTED, UNSUPPORTED)
        reject(
            client.completions.create,
            "expected n in 1..=4"
            if limit == 4
            else "n exceeds the configured session count",
            model=model.id,
            prompt="Hi",
            n=limit + 1,
            max_tokens=5,
        )
        for n in range(2, limit + 1):
            for chat in (False, True):
                for stream in (False, True):
                    choices(client, model.id, n, chat, stream)
        check_boundary(client, model.id, context, limit)
    assert total == 25 + 4 * (limit - 1)
    print(
        f"SDK {openai.__version__}: {total} HTTP requests, context={context}, n=1..{limit}, simulated tokens OK"
    )


if __name__ == "__main__":
    main()
