"""Count SDK forwards and return synthetic initial failures and follow-up outcomes."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx2


def offline(event: str, args: tuple[Any, ...]) -> None:
    if event in {"socket.connect", "socket.bind"} and sys.platform == "win32":
        if args[1][0] in {"127.0.0.1", "::1"}:
            return
    if event.startswith("socket.") and event not in {
        "socket.__new__",
        "socket.gethostname",
    }:
        raise AssertionError("Provider network is disabled in this synthetic test")


def respond(request: httpx2.Request) -> httpx2.Response:
    from test_bulk_live_sdk import _response  # pyright: ignore[reportPrivateUsage]
    from test_openai_lifecycle import envelope

    from judgmentllm.config import RunSpecV3, load_run_spec

    spec = load_run_spec(Path(os.environ["G4_SYNTHETIC_CONFIG"]))
    assert isinstance(spec, RunSpecV3)
    ledger = Path(os.environ["G4_SYNTHETIC_LEDGER"])
    attempts = (
        ledger.read_text(encoding="utf-8").splitlines() if ledger.is_file() else []
    )
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps({"path": request.url.path, "body": request.content.decode()})
            + "\n"
        )
    if not attempts:
        if spec.provider == "openai":
            rejected = {
                "error": {
                    "message": "SYNTHETIC",
                    "code": "rate_limit_exceeded",
                    "type": "rate_limit_error",
                }
            }
        elif spec.provider == "anthropic":
            rejected = {
                "type": "error",
                "request_id": "req_synthetic",
                "error": {
                    "message": "SYNTHETIC",
                    "type": "rate_limit_error",
                    "details": {"error_code": "ramp_limit_exceeded"},
                },
            }
        else:
            rejected = {
                "error": {
                    "message": "SYNTHETIC",
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "0s",
                        }
                    ],
                }
            }
        return httpx2.Response(429, json=rejected, headers={"retry-after": "0"})
    if spec.task_kind == "pairwise":
        winner = os.environ.get("G4_SYNTHETIC_WINNER", "essay_01")
        return httpx2.Response(
            200,
            json={
                **envelope("responses", json.dumps({"winner_id": winner})),
                "service_tier": "default",
            },
        )
    result = _response(spec, request, partial=False)
    if spec.provider == "openai":
        return httpx2.Response(200, json={**result.json(), "service_tier": "default"})
    return result


sys.addaudithook(offline)
httpx2.AsyncHTTPTransport = lambda **_options: httpx2.MockTransport(respond)  # type: ignore[assignment]
