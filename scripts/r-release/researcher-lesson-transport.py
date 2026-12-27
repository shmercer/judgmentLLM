"""Offline transport for the installed generative researcher lessons."""

from __future__ import annotations

import json
import sys
from typing import Any

import httpx2


def offline(event: str, args: tuple[Any, ...]) -> None:
    if event.startswith("socket.") and event not in {
        "socket.__new__",
        "socket.gethostname",
    }:
        raise RuntimeError("Researcher lesson fixture forbids network access")


sys.addaudithook(offline)
case = sys.argv.pop(1)


def respond(request: httpx2.Request) -> httpx2.Response:
    payload = request.content.decode()
    if request.method != "POST":
        raise AssertionError(f"Unexpected synthetic request method: {request.method}")
    body: dict[str, object]
    if request.url.path.endswith("/responses"):
        answer = {
            "scores": [
                {
                    "trait_id": "reason",
                    "category_label": "Specific",
                    "explanation": "Names a concrete school crossing benefit.",
                }
            ]
        }
        body = {
            "id": "resp-offline",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "offline-fixture",
            "service_tier": "default",
            "output": [
                {
                    "id": "msg-offline",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(answer),
                            "annotations": [],
                        }
                    ],
                }
            ],
            "usage": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
        }
    elif request.url.path.endswith("/messages"):
        # The fixture uses the invented response texts in the lesson. The third
        # response has no valid admitted comparisons in the partial case.
        prompt = json.loads(payload)["messages"][0]["content"]
        first, second = prompt.split("## Essays\n\n", 1)[1].split("\nessay_02:\n", 1)
        if "uneven boards" in first + second:
            winner = (
                "outside-the-pair"
                if case == "partial"
                else ("essay_01" if "uneven boards" in first else "essay_02")
            )
        else:
            winner = "essay_01" if "Pupils cross" in first else "essay_02"
        answer = {"winner_id": winner}
        body = {
            "id": "msg-offline",
            "type": "message",
            "role": "assistant",
            "model": "offline-fixture",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "content": [{"type": "text", "text": json.dumps(answer)}],
            "usage": {"input_tokens": 20, "output_tokens": 0},
        }
    else:
        raise AssertionError(f"Unexpected synthetic endpoint: {request.url.path}")
    return httpx2.Response(200, json=body, request=request)


httpx2.AsyncHTTPTransport = lambda **options: httpx2.MockTransport(respond)  # type: ignore[assignment]
httpx2.HTTPTransport = lambda **options: httpx2.MockTransport(respond)  # type: ignore[assignment]

from judgmentllm.cli import app  # noqa: E402

app()
