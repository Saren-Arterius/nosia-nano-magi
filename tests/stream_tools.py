"""Exercise the OpenAI tool protocol against the running Nano server."""

import json

from nano_http import BASE, send

MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read one file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def chat(messages, stream, **options):
    body = {
        "model": MODEL,
        "messages": messages,
        "tools": [READ],
        "tool_choice": "auto",
        "reasoning_effort": "low",
        "temperature": 0,
        "max_tokens": 512,
        "stream": stream,
        **options,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    with send(BASE + "/chat/completions", body, timeout=90) as response:
        if not stream:
            return json.load(response)["choices"][0]
        assert response.headers.get_content_type() == "text/event-stream"
        parts = [line[6:].strip() for line in response if line.startswith(b"data: ")]
    assert parts.pop() == b"[DONE]"
    events = [json.loads(data) for data in parts]
    assert len({event["id"] for event in events}) == 1
    assert all(event["object"] == "chat.completion.chunk" for event in events)
    usage = events.pop()
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] > 0
    choices = [event["choices"][0] for event in events]
    assert choices[0]["delta"] == {"role": "assistant"}
    assert all(c["finish_reason"] is None for c in choices[:-1])
    assert choices[-1]["delta"] == {}
    return [c["delta"] for c in choices[1:-1]], choices[-1]["finish_reason"]


def run():
    history = [
        {
            "role": "user",
            "content": "Read example.txt using the read tool. Do not guess its contents.",
        }
    ]
    plain = chat(history, False)
    assert plain["finish_reason"] == "tool_calls"
    deltas, reason = chat(history, True)
    assert reason == "tool_calls"
    calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
    assert len(calls) > 2 and all(call["index"] == 0 for call in calls)
    header = calls[0]
    assert header["type"] == "function" and header["id"]
    assert header["function"] == {"name": "read", "arguments": ""}
    assert all(
        "id" not in call and "name" not in call["function"] for call in calls[1:]
    )
    arguments = "".join(call["function"]["arguments"] for call in calls)
    assert json.loads(arguments) == {"path": "example.txt"}
    function = {"name": "read", "arguments": arguments}
    assert function == plain["message"]["tool_calls"][0]["function"]
    message = {
        "role": "assistant",
        "content": "".join(d.get("content", "") for d in deltas) or None,
        "reasoning_content": "".join(d.get("reasoning_content", "") for d in deltas),
        "tool_calls": [{"type": "function", "id": header["id"], "function": function}],
    }
    assert message["content"] == plain["message"].get("content")
    assert message["reasoning_content"] == plain["message"].get("reasoning_content", "")
    result = {"role": "tool", "tool_call_id": header["id"], "content": "NANO-87B39"}
    answer, reason = chat([*history, message, result], True)
    assert reason == "stop" and "NANO-87B39" in "".join(
        d.get("content", "") for d in answer
    )
    truncated, reason = chat(history, True, max_tokens=1)
    assert reason == "length" and not any("tool_calls" in d for d in truncated)
    text, reason = chat(
        [{"role": "user", "content": "Reply OK."}], True, tool_choice="none"
    )
    assert reason == "stop" and not any("tool_calls" in d for d in text)
    print(
        "Streamed arguments, non-streaming parity, tool results, usage, length and opt-out passed."
    )


if __name__ == "__main__":
    run()
