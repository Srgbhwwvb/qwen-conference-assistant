"""Scripted OpenAI-compatible responses for deterministic local tests."""

import json
from collections import deque
import httpx
from openai import AsyncOpenAI


def scripted_client(*steps):
    queue = deque(steps)
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        if not queue:
            raise AssertionError("Unexpected model call")
        step = queue.popleft()
        if isinstance(step, int):
            return httpx.Response(
                step,
                headers={"Retry-After": "1"},
                json={"error": {"message": "Simulated failure"}},
            )
        if calls[-1].get("stream") and isinstance(step, str):
            events = []
            for part in [step[i : i + 5] for i in range(0, len(step), 5)] + [""]:
                row = dict(
                    id="local",
                    created=0,
                    model="fixture",
                    object="chat.completion.chunk",
                    choices=[
                        dict(
                            index=0,
                            delta=dict(content=part),
                            finish_reason=None if part else "stop",
                        )
                    ],
                )
                events.append("data: " + json.dumps(row) + "\n\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="".join(events) + "data: [DONE]\n\n",
            )
        message = {"role": "assistant", "content": None}
        if isinstance(step, str):
            message["content"] = step
        else:
            name, arguments = step
            message["tool_calls"] = [
                {
                    "id": f"call-{len(calls)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
        return httpx.Response(
            200,
            json={
                "id": "local",
                "created": 0,
                "model": "fixture",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": (
                            "stop" if isinstance(step, str) else "tool_calls"
                        ),
                    }
                ],
            },
        )

    transport = httpx.MockTransport(respond)
    return (
        AsyncOpenAI(
            api_key="local",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=transport),
        ),
        calls,
    )
