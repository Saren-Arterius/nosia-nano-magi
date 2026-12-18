"""7.3 integration checks on an idle HTTP server, including GPU masks and cache forks."""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError

from nano_http import BASE, send
from stream_tools import MODEL

CHAT = "/chat/completions"
MESSAGES = [{"role": "user", "content": "Reply in JSON with city Paris and count 3."}]
SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "enum": ["Paris"]},
        "count": {"type": "integer", "enum": [3]},
    },
    "required": ["city", "count"],
    "additionalProperties": False,
}
FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "place", "strict": True, "schema": SCHEMA},
}
EXPECTED = {"city": "Paris", "count": 3}
CHAT_BODY = {
    "model": MODEL,
    "messages": MESSAGES,
    "max_tokens": 128,
    "chat_template_kwargs": {"enable_thinking": False},
}


def request(route, **body):
    with send(BASE + route, body) as response:
        return json.load(response)


def events(route, **body):
    with send(BASE + route, {**body, "stream": True}) as response:
        assert response.headers.get_content_type() == "text/event-stream"
        data = [line[6:].strip() for line in response if line.startswith(b"data: ")]
    if route != "/responses":
        assert data.pop() == b"[DONE]"
    items = [json.loads(chunk) for chunk in data]
    assert items and not any("error" in item and item["error"] for item in items)
    return items


def rejects(route, **body):
    try:
        request(route, **body)
    except HTTPError as exc:
        assert exc.code == 400 and json.load(exc)["error"]["message"]
        return
    raise AssertionError(f"unexpected success for {body}")


def structured():
    settings = dict(
        **CHAT_BODY,
        response_format=FORMAT,
        seed=-5,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        min_p=0.05,
        logit_bias={"2": 100},
    )
    one = request(CHAT, **settings)["choices"][0]
    assert one["finish_reason"] == "stop"
    assert json.loads(one["message"]["content"]) == EXPECTED
    stream = events(CHAT, **settings)
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in stream)
    assert text == one["message"]["content"]
    assert stream[-1]["choices"][0]["finish_reason"] == "stop"
    partial = request(CHAT, **{**settings, "max_tokens": 1})["choices"][0]
    assert partial["finish_reason"] == "length"
    obj = request(CHAT, **CHAT_BODY, response_format={"type": "json_object"})[
        "choices"
    ][0]
    assert obj["finish_reason"] == "stop" and isinstance(
        json.loads(obj["message"]["content"]), dict
    )
    rejects(CHAT, **settings, stop=["}"])
    rejects(
        CHAT,
        **CHAT_BODY,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "schema": {"type": "object", "not_a_keyword": 1},
            },
        },
    )
    print("JSON, schema, forced EOS bias, truncated completion and streaming OK")


def tools():
    def tool(name):
        return {
            "type": "function",
            "function": {"name": name, "parameters": SCHEMA, "strict": True},
        }

    body = {
        **CHAT_BODY,
        "tools": [tool("create"), tool("update")],
        "messages": [
            {"role": "user", "content": "Call create with city Paris and count 3."}
        ],
    }
    named = {"type": "function", "function": {"name": "update"}}
    for choice in ["required", named]:
        one = request(CHAT, **body, tool_choice=choice)["choices"][0]
        assert one["finish_reason"] == "tool_calls"
        call = one["message"]["tool_calls"][0]["function"]
        assert call["name"] in ("update", "create")
        if choice == named:
            assert call["name"] == "update"
        assert json.loads(call["arguments"]) == EXPECTED
    stream = events(CHAT, **body, tool_choice=named)
    assert stream[-1]["choices"][0]["finish_reason"] == "tool_calls"
    calls = [
        c
        for e in stream
        for c in e["choices"][0]["delta"].get("tool_calls", [])
        if c["index"] == 0
    ]
    assert calls[0]["function"]["name"] == "update"
    assert json.loads("".join(c["function"]["arguments"] for c in calls)) == EXPECTED
    rejects(
        CHAT, **body, tool_choice={"type": "function", "function": {"name": "missing"}}
    )
    rejects(CHAT, **CHAT_BODY, tool_choice="required")
    print(
        "Required and named strict tools, argument deltas and unknown tool rejection OK"
    )


def sampling():
    # A very large bias fixes the first token. min_p=1 then keeps only the leader.
    token = request("/tokenize", prompt=" Paris", add_special_tokens=False)["tokens"][0]
    params = {
        "prompt": "The capital of France is",
        "max_tokens": 4,
        "logprobs": 3,
        "logit_bias": {str(token): 100},
        "min_p": 1,
        "repetition_penalty": 1.2,
        "frequency_penalty": 0.5,
        "presence_penalty": 0.25,
        "temperature": 0.8,
        "seed": 7,
    }
    one = request("/completions", **params)["choices"][0]
    scores = one["logprobs"]
    assert len(scores["tokens"]) == 4 and len(set(scores["tokens"])) == 1
    assert scores["tokens"][0] in scores["top_logprobs"][0]
    assert (
        len(scores["top_logprobs"][0]) == 3
        and -0.01 <= scores["token_logprobs"][0] <= 0
    )
    stream = events("/completions", **params)
    assert [
        s
        for c in stream
        if (info := c["choices"][0]["logprobs"])
        for s in info["token_logprobs"]
    ] == scores["token_logprobs"]
    chat = {
        **CHAT_BODY,
        "logprobs": True,
        "top_logprobs": 2,
        "logit_bias": {str(token): 100},
        "max_tokens": 4,
    }
    scores = request(CHAT, **chat)["choices"][0]["logprobs"]["content"]
    assert (
        len(scores) == 4 and scores[0]["bytes"] and len(scores[0]["top_logprobs"]) == 2
    )
    assert [
        s
        for c in events(CHAT, **chat)
        if (info := c["choices"][0]["logprobs"])
        for s in info["content"]
    ] == scores
    for bad in [
        {"frequency_penalty": 3},
        {"presence_penalty": -3},
        {"repetition_penalty": 0},
        {"min_p": 1.1},
        {"logit_bias": {"262144": 1}},
        {"top_logprobs": 1},
        {"typo_penalty": 2},
    ]:
        rejects(CHAT, **CHAT_BODY, **bad)
    print("Penalties, bias, min-p, chat/text logprobs and bounds OK")


def responses():
    body = {
        "model": MODEL,
        "input": MESSAGES[0]["content"],
        "store": False,
        "max_output_tokens": 128,
        "text": {"format": {"type": "json_schema", **FORMAT["json_schema"]}},
    }
    response = request("/responses", **body)
    assert response["object"] == "response" and response["status"] == "completed"
    message = next(item for item in response["output"] if item["type"] == "message")
    assert json.loads(message["content"][0]["text"]) == EXPECTED
    stream = events("/responses", **body)
    assert (
        stream[0]["type"] == "response.created"
        and stream[-1]["type"] == "response.completed"
    )
    assert stream[-1]["response"]["usage"]["output_tokens"] > 0
    assert (
        json.loads(
            "".join(
                e["delta"] for e in stream if e["type"] == "response.output_text.delta"
            )
        )
        == EXPECTED
    )
    rejects("/responses", **{**body, "store": True})
    rejects("/responses", **body, previous_response_id="resp_unavailable")
    truncated = events("/responses", **{**body, "max_output_tokens": 1})
    assert truncated[-1]["type"] == "response.incomplete"
    assert (
        truncated[-1]["response"]["incomplete_details"]["reason"] == "max_output_tokens"
    )
    query = "Call record for Paris with count 3."
    tool = {
        "type": "function",
        "name": "record",
        "parameters": SCHEMA,
        "strict": True,
    }
    calls = events(
        "/responses",
        model=MODEL,
        input=query,
        max_output_tokens=128,
        tools=[tool],
        parallel_tool_calls=False,
        tool_choice={"type": "function", "name": "record"},
    )
    assert calls[-1]["type"] == "response.completed"
    call = calls[-1]["response"]["output"][0]
    assert call["name"] == "record" and json.loads(call["arguments"]) == EXPECTED
    arguments = "".join(
        e["delta"]
        for e in calls
        if e["type"] == "response.function_call_arguments.delta"
    )
    assert arguments == call["arguments"]
    history = [
        {"role": "user", "content": query},
        call,
        {
            "type": "function_call_output",
            "call_id": call["call_id"],
            "output": "Saved.",
        },
    ]
    replay = request("/responses", **{**body, "input": history, "top_logprobs": 2})
    assert replay["status"] == "completed"
    assert replay["output"][0]["content"][0]["logprobs"]
    print("Stateless Responses, structured format and SSE OK")


def cache():
    salt = uuid.uuid4().hex
    prompt = [1] + [1200] * 32767
    edit = prompt.copy()
    edit[24590] = 1234

    def run(ids, key):
        result = request(
            "/completions",
            prompt=ids,
            cache_salt=key,
            temperature=0.7,
            seed=42,
            max_tokens=8,
            ignore_eos=True,
        )
        return result["choices"][0]["text"], result["usage"]["prompt_tokens_details"][
            "cached_tokens"
        ]

    assert run(prompt, salt)[1] == 0
    text, hit = run(edit, salt)
    assert 0 < hit <= 24590 and hit % 2048 == 0, hit
    assert run(edit, uuid.uuid4().hex) == (text, 0)
    print(f"Edited 32K prompt: {hit} tokens reused, fresh salt and cold decoding agree")


def concurrent_cache():
    # Keep one stream decoding while a second slot forks from its prompt.
    prefix = [1] + [1200] * 6144
    params = {
        "prompt": prefix,
        "cache_salt": uuid.uuid4().hex,
        "ignore_eos": True,
        "max_tokens": 128,
        "temperature": 0.7,
        "seed": 42,
    }
    with send(BASE + "/completions", {**params, "stream": True}) as response:
        first = next(line for line in response if line.startswith(b"data: "))
        fork = request("/completions", **params)
        assert fork["usage"]["prompt_tokens_details"]["cached_tokens"] == len(prefix)
        deltas = [json.loads(first[6:])]
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if line.startswith(b"data: "):
                deltas.append(json.loads(line[6:]))
    original = "".join(delta["choices"][0]["text"] for delta in deltas)
    assert deltas[-1]["choices"][0]["finish_reason"] == "length"
    assert fork["choices"][0]["text"] == original
    print("Concurrent cache fork: exact prefix shared; both continuations agree")


def mixed():
    def draw(city):
        schema = {
            **SCHEMA,
            "properties": {
                **SCHEMA["properties"],
                "city": {"enum": [city], "type": "string"},
            },
        }
        fmt = {**FORMAT, "json_schema": {**FORMAT["json_schema"], "schema": schema}}
        one = request(
            CHAT, **CHAT_BODY, response_format=fmt, temperature=1.3, min_p=0.04, seed=5
        )["choices"][0]
        assert one["finish_reason"] == "stop"
        return json.loads(one["message"]["content"])["city"]

    cities = ["Paris", "Berlin", "Tokyo", "Oslo"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(draw, cities)) == cities
    print("Four simultaneous schema masks isolated OK")


if __name__ == "__main__":
    structured()
    tools()
    sampling()
    responses()
    mixed()
    cache()
    concurrent_cache()
