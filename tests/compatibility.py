"""7.6 OpenAI Python client and structured generation checks.

    python3 tests/compatibility.py --self-test
    uv run --no-project --with 'openai>=2,<3' python tests/compatibility.py --live

Live mode uses NANO_BASE_URL and optionally NANO_API_KEY_FILE, like advanced.py.
OpenCode integration runs separately. Add --suite PATH to either command for
local JSON-Schema-Test-Suite/tests/draft2020-12 data (JSON Schema contributors,
MIT, https://github.com/json-schema-org/JSON-Schema-Test-Suite). No downloads.
This samples generation and keyword rejection; it is not a full validator suite.
"""

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

ARGUMENTS = {"path": "example.txt"}
PARAMETERS = {
    "type": "object",
    "properties": {"path": {"type": "string", "enum": ["example.txt"]}},
    "required": ["path"],
    "additionalProperties": False,
}
QUERY = "Read example.txt with the supplied tool, then repeat its contents verbatim."
RESULT = "NANO-87B39"


def read_stream(chunks, *, interrupt=False):
    """Consume one choice through its usage event, or stop at the first text."""
    stream_id = None
    content = ""
    finished = accounted = False
    for chunk in chunks:
        assert not accounted and chunk.object == "chat.completion.chunk"
        if stream_id is None:
            assert (
                chunk.id
                and chunk.choices
                and chunk.choices[0].delta.role == "assistant"
            )
            stream_id = chunk.id
        assert chunk.id == stream_id
        if chunk.choices == []:
            usage = chunk.usage
            assert (
                finished
                and usage
                and usage.prompt_tokens > 0
                and usage.completion_tokens > 0
            )
            assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
            accounted = True
            continue
        assert not finished and len(chunk.choices) == 1 and chunk.usage is None
        choice = chunk.choices[0]
        assert choice.index == 0 and choice.finish_reason in (None, "stop")
        finished = choice.finish_reason == "stop"
        content += choice.delta.content or ""
        if interrupt and content.strip():
            assert not finished
            return stream_id
    assert not interrupt and accounted and content.strip(), "incomplete chat stream"
    return stream_id


def check_call(call_id, name, arguments, allowed):
    assert isinstance(call_id, str) and call_id.strip()
    assert name in allowed, f"unexpected tool: {name}"
    assert json.loads(arguments) == ARGUMENTS, "wrong tool arguments"


def check_response(response, *, previous=None):
    assert response.object == "response" and response.id
    assert response.status == "completed" and response.error is None
    assert response.store is False and response.previous_response_id is None
    if previous is not None:
        assert response.id != previous, "reused Responses ID"
        assert RESULT in response.output_text, "missing Responses tool result"


def check_rejection(status, error, expected):
    assert status == 400 and error.get("type") == "invalid_request_error", error
    assert error.get("message") == expected, error


def reject(create, expected, **options):
    from openai import BadRequestError

    try:
        create(**options)
    except BadRequestError as exc:
        check_rejection(exc.status_code, exc.response.json()["error"], expected)
        return
    raise AssertionError(f"request succeeded; expected HTTP 400: {expected}")


def user(text):
    return {"role": "user", "content": text}


def chat_options(model):
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": 256,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }


def check_streams(chat, model):
    def stream(prompt, interrupt=False):
        with chat.create(
            **chat_options(model),
            messages=[user(prompt)],
            stream=True,
            stream_options={"include_usage": True},
        ) as chunks:
            stream_id = read_stream(chunks, interrupt=interrupt)
        assert chunks.response.is_closed
        return stream_id

    interrupted = stream("List the numbers 1 through 100.", interrupt=True)
    # Verify client recovery. Only a separate server-side check can prove cancellation.
    completed = stream("Reply OK.")
    assert interrupted != completed
    print("Chat: early stream close and fresh complete stream with usage passed")


def check_tools(chat, model):
    names = ["read", "read_file"]
    tools = [
        {
            "type": "function",
            "function": {"name": name, "parameters": PARAMETERS, "strict": True},
        }
        for name in names
    ]
    options = dict(**chat_options(model), tools=tools, parallel_tool_calls=False)
    named = {"type": "function", "function": {"name": "read_file"}}
    for choice in ("required", named):
        request = dict(**options, messages=[user(QUERY)], tool_choice=choice)
        if choice == "required":
            completion = chat.create(**request)
        else:
            # Let the SDK reassemble the name, ID and argument deltas.
            with chat.stream(**request) as stream:
                completion = stream.get_final_completion()
        (reply,) = completion.choices
        assert reply.finish_reason == "tool_calls" and reply.message.role == "assistant"
        (call,) = reply.message.tool_calls
        assert call.type == "function"
        allowed = names if choice == "required" else ["read_file"]
        check_call(call.id, call.function.name, call.function.arguments, allowed)
        history = [
            user(QUERY),
            reply.message.model_dump(exclude_none=True),
            {"role": "tool", "tool_call_id": call.id, "content": RESULT},
        ]
        (answer,) = chat.create(**options, messages=history, tool_choice="none").choices
        assert answer.finish_reason == "stop" and not answer.message.tool_calls
        assert RESULT in answer.message.content, "missing Chat tool result"
    print("Chat: required and streamed named tool round trips passed")


def check_responses(create, model):
    options = {
        "model": model,
        "temperature": 0,
        "max_output_tokens": 256,
        "reasoning": {"effort": "none"},
    }
    tool = {
        "type": "function",
        "name": "read",
        "parameters": PARAMETERS,
        "strict": True,
    }
    first = create(
        **options,
        input=QUERY,
        store=False,
        tools=[tool],
        tool_choice={"type": "function", "name": "read"},
        parallel_tool_calls=False,
    )
    check_response(first)
    (call,) = [item for item in first.output if item.type == "function_call"]
    check_call(call.call_id, call.name, call.arguments, ["read"])
    history = [
        user(QUERY),
        *(item.model_dump(exclude_none=True) for item in first.output),
        {"type": "function_call_output", "call_id": call.call_id, "output": RESULT},
    ]
    replay = create(**options, input=history, store=False)
    check_response(replay, previous=first.id)
    for key, value in [("store", True), ("previous_response_id", first.id)]:
        reject(
            create,
            f"unsupported field or value for stateless Responses: {key}",
            **options,
            input="Hi",
            **{key: value},
        )
    print(
        "Responses: explicit history, store:true and previous_response_id refusals passed"
    )


def check_client(client, model):
    chat = client.chat.completions
    check_streams(chat, model)
    check_tools(chat, model)
    check_responses(client.responses.create, model)


# JSON integers include 3.0, and booleans are distinct from numbers.
TYPES = {
    "integer": lambda x: type(x) is int or (type(x) is float and x.is_integer()),
    "number": lambda x: type(x) is int or (type(x) is float and math.isfinite(x)),
    "boolean": lambda x: type(x) is bool,
    "string": lambda x: isinstance(x, str),
    "array": lambda x: isinstance(x, list),
    "object": lambda x: isinstance(x, dict),
    "null": lambda x: x is None,
}


class Case(NamedTuple):
    name: str
    schema: dict
    good: object
    bad: object
    accepts: Callable


SUPPORTED = [
    Case(
        "closed object",
        PARAMETERS,
        ARGUMENTS,
        {**ARGUMENTS, "extra": 0},
        lambda x: x == ARGUMENTS,
    ),
    Case(
        "bounded local reference",
        {
            "$ref": "#/$defs/count",
            "$defs": {"count": {"type": "integer", "minimum": 2, "maximum": 4}},
        },
        3,
        5,
        lambda x: TYPES["integer"](x) and 2 <= x <= 4,
    ),
    Case(
        "fixed array",
        {"type": "array", "items": {"const": "x"}, "minItems": 2, "maxItems": 2},
        ["x", "x"],
        ["y"],
        lambda x: x == ["x", "x"],
    ),
    Case("boolean constant", {"const": True}, True, 1, lambda x: x is True),
]
KEYWORD = "unsupported JSON schema keyword: "
UNSUPPORTED = [
    ({"type": "array", "uniqueItems": True}, KEYWORD + "uniqueItems"),
    ({"oneOf": [{"type": "string"}, {"type": "integer"}]}, KEYWORD + "oneOf"),
    ({"properties": {"n": {"typo": 1}}}, KEYWORD + "typo"),
    (
        {"$ref": "https://example.invalid/x"},
        "only local schema references are supported",
    ),
    ({"$defs": {"x": {"$ref": "#/$defs/x"}}}, "JSON schema too complex or recursive"),
]


def check_schema(choice, case):
    def invalid_number(token):
        raise ValueError(f"{case.name}: invalid JSON number {token}")

    assert choice.finish_reason == "stop", f"{case.name}: incomplete generation"
    value = json.loads(choice.message.content, parse_constant=invalid_number)
    assert case.accepts(value) is True, f"{case.name}: invalid output {value!r}"


def standalone(schema, keyword):
    if not isinstance(schema, dict):
        return False
    if (
        "$schema" in schema
        and schema["$schema"] != "https://json-schema.org/draft/2020-12/schema"
    ):
        raise ValueError("unexpected upstream schema draft")
    return schema.keys() - {"$schema"} == {keyword}


def type_cases(groups):
    cases = []
    for group in groups:
        schema = group["schema"]
        if not standalone(schema, "type"):
            continue
        kind = schema["type"]
        if not isinstance(kind, str):
            continue
        accepts = TYPES[kind]
        examples = group["tests"]
        for item in examples:
            assert accepts(item["data"]) is item["valid"], (
                f"inconsistent {kind} fixture"
            )
        good = [item["data"] for item in examples if item["valid"]]
        bad = [item["data"] for item in examples if not item["valid"]]
        assert good and bad, f"missing positive or negative {kind} fixture"
        cases.append(Case(f"type/{kind}", schema, good[0], bad[0], accepts))
    return cases


def select_groups(groups):
    supported = type_cases(groups["type"])
    assert supported, "no single-type schema groups"
    rejected = []
    for key in ("oneOf", "uniqueItems"):
        for group in groups[key]:
            schema = group["schema"]
            if standalone(schema, key) and schema[key]:
                rejected.append((schema, KEYWORD + key))
                break
        else:
            raise AssertionError(f"no standalone {key} group")
    return supported, rejected


def schema_cases(path):
    supported, rejected = SUPPORTED.copy(), UNSUPPORTED.copy()
    if path:
        nested = path / "tests" / "draft2020-12"
        if nested.is_dir():
            path = nested
        groups = {
            key: json.loads((path / f"{key}.json").read_text(encoding="utf-8"))
            for key in ("type", "oneOf", "uniqueItems")
        }
        cases, failures = select_groups(groups)
        supported.extend(cases)
        rejected.extend(failures)
        print(
            f"Upstream draft2020-12: selected {len(cases)} type groups and "
            f"{len(failures)} unsupported groups out of {sum(map(len, groups.values()))} "
            "in type.json, oneOf.json and uniqueItems.json only"
        )
    else:
        print("Upstream draft2020-12: skipped (no --suite)")
    return supported, rejected


def check_schemas(create, model, supported, rejected):
    def options(schema, candidate):
        return {
            **chat_options(model),
            "messages": [user("Repeat this JSON exactly: " + json.dumps(candidate))],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "probe", "schema": schema, "strict": True},
            },
        }

    # An invalid example challenges the mask; judge the completed value independently.
    for case in supported:
        (choice,) = create(**options(case.schema, case.bad)).choices
        check_schema(choice, case)
    for schema, message in rejected:
        reject(create, message, **options(schema, []))
    print(
        f"Generation probes: {len(supported)} valid outputs, {len(rejected)} explicit rejections"
    )


def live(supported, rejected):
    try:
        import httpx
        import openai
    except ImportError as exc:
        raise SystemExit("Install openai 2.x for --live; see --help") from exc

    from nano_http import BASE, KEY
    from stream_tools import MODEL

    print(f"OpenAI Python SDK {openai.__version__}")
    with openai.OpenAI(
        base_url=BASE,
        api_key=KEY or "nano-local",
        http_client=httpx.Client(trust_env=False, follow_redirects=False),
        timeout=180,
        max_retries=0,
    ) as client:
        check_client(client, MODEL)
        check_schemas(client.chat.completions.create, MODEL, supported, rejected)


def self_test(supported, rejected):
    from types import SimpleNamespace as Record
    from unittest import TestCase

    test = TestCase()

    def chunk(content=None, role=None, finish=None):
        delta = Record(role=role, content=content)
        choice = Record(index=0, delta=delta, finish_reason=finish)
        return Record(
            id="a", object="chat.completion.chunk", choices=[choice], usage=None
        )

    first, text, last = chunk(role="assistant"), chunk("OK"), chunk(finish="stop")
    usage = chunk()
    usage.choices = []
    usage.usage = Record(prompt_tokens=5, completion_tokens=1, total_tokens=6)
    test.assertEqual(read_stream([first, text, last, usage]), "a")
    partial = iter([first, text, last])
    test.assertEqual(read_stream(partial, interrupt=True), "a")
    test.assertIs(next(partial), last)
    for broken in (
        [],
        [first, text],
        [first, text, last],
        [first, text, usage],
        [first, last, usage],
        [first, text, chunk(finish="length"), usage],
        [first, text, last, usage, text],
    ):
        with test.assertRaises(AssertionError):
            read_stream(broken)
    with test.assertRaises(AssertionError):
        read_stream([first, last], interrupt=True)
    text.id = "b"
    with test.assertRaises(AssertionError):
        read_stream([first, text, last, usage])
    text.id = "a"
    usage.usage.total_tokens = 20
    with test.assertRaises(AssertionError):
        read_stream([first, text, last, usage])

    args = '{"path":"example.txt"}'
    check_call("c", "read", args, ["read"])
    for call in [("", "read", args), ("c", "other", args), ("c", "read", "{}")]:
        with test.assertRaises(AssertionError):
            check_call(*call, ["read"])
    with test.assertRaises(json.JSONDecodeError):
        check_call("c", "read", "{", ["read"])

    response = Record(
        object="response",
        status="completed",
        error=None,
        store=False,
        id="resp_a",
        previous_response_id=None,
        output_text=RESULT,
    )
    check_response(response)
    check_response(response, previous="resp_b")
    for field, value in [
        ("store", True),
        ("status", "incomplete"),
        ("error", "failed"),
        ("previous_response_id", "resp_b"),
        ("output_text", "unknown"),
        ("id", "resp_b"),
    ]:
        with test.assertRaises(AssertionError):
            check_response(
                Record(**{**vars(response), field: value}), previous="resp_b"
            )
    for _, expected in rejected:
        error = {"type": "invalid_request_error", "message": expected}
        check_rejection(400, error, expected)
        for status, body in [
            (200, error),
            (500, error),
            (400, {}),
            (400, {**error, "message": "busy"}),
        ]:
            with test.assertRaises(AssertionError):
                check_rejection(status, body, expected)

    group = {
        "schema": {"type": "integer"},
        "tests": [{"data": 3.0, "valid": True}, {"data": True, "valid": False}],
    }
    test.assertEqual(len(type_cases([group, {"schema": {"type": ["null"]}}])), 1)
    declared = {
        **group,
        "schema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "integer",
        },
    }
    test.assertEqual(len(type_cases([declared])), 1)
    with test.assertRaises(ValueError):
        type_cases(
            [{**declared, "schema": {"$schema": "unrecognized", "type": "integer"}}]
        )
    group["tests"][1]["valid"] = True
    with test.assertRaises(AssertionError):
        type_cases([group])
    group["tests"][1]["valid"] = False
    data = {
        "type": [group, {"schema": {"type": ["boolean", "integer"]}}],
        "oneOf": [{"schema": {"oneOf": [True, False]}}],
        "uniqueItems": [{"schema": {"uniqueItems": True}}],
    }
    valid, unsupported = select_groups(data)
    test.assertEqual((len(valid), len(unsupported)), (1, 2))
    for key in data:
        with test.assertRaises(AssertionError):
            select_groups({**data, key: []})
    for case in [*supported, *valid]:
        message = Record(content=json.dumps(case.good))
        reply = Record(finish_reason="stop", message=message)
        check_schema(reply, case)
        reply.finish_reason = "length"
        with test.assertRaises(AssertionError):
            check_schema(reply, case)
        reply.finish_reason = "stop"
        message.content = json.dumps(case.bad)
        with test.assertRaises(AssertionError):
            check_schema(reply, case)
        message.content = "[NaN]"
        with test.assertRaises(ValueError):
            check_schema(reply, case)
    print("Offline compatibility fixtures passed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--self-test", action="store_true", help="stdlib offline fixtures"
    )
    mode.add_argument(
        "--live", action="store_true", help="exercise an idle Nano server"
    )
    parser.add_argument(
        "--suite", type=Path, help="local suite root or tests/draft2020-12 directory"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python assertions (remove -O)")
    try:
        supported, rejected = schema_cases(args.suite)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"cannot load schema suite: {exc}")
    print(
        f"Schema cases: {len(supported)} supported, {len(rejected)} expected rejections"
    )
    if args.self_test:
        self_test(supported, rejected)
    else:
        live(supported, rejected)


if __name__ == "__main__":
    main()
