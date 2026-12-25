"""Count SDK forwards and return synthetic initial failures and follow-up outcomes."""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic, sleep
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


def wait_for_stop() -> None:
    root = Path(os.environ["HOME"])
    (root / "stop-ready").touch()
    deadline = monotonic() + 20
    while not (root / "stop-recorded").is_file():
        if monotonic() >= deadline:
            raise AssertionError("Fixture did not receive the local stop")
        sleep(0.02)


def respond(request: httpx2.Request) -> httpx2.Response:
    from test_bulk_live_sdk import _response  # pyright: ignore[reportPrivateUsage]
    from test_openai_lifecycle import envelope

    from judgmentllm.config import RunSpecV3, load_run_spec

    assert request.method == "POST"
    spec = load_run_spec(Path(os.environ["G4_SYNTHETIC_CONFIG"]))
    assert isinstance(spec, RunSpecV3)
    ledger = Path(os.environ["G4_SYNTHETIC_LEDGER"])
    case = os.environ.get("G4_SYNTHETIC_CASE", "")
    attempts = (
        ledger.read_text(encoding="utf-8").splitlines() if ledger.is_file() else []
    )
    forwarded = json.dumps({"path": request.url.path, "body": request.content.decode()})
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(forwarded + "\n")
    if request.url.path == "/v1beta/cachedContents" and case.startswith("cache_"):
        generation = 1 + sum(
            json.loads(line)["path"] == request.url.path for line in attempts
        )
        assert spec.provider == "gemini"
        request_body = json.loads(request.content)
        ttl = int(request_body["ttl"].removesuffix("s"))
        expires_in = 5 if generation == 1 or case == "cache_insufficient" else ttl
        now = datetime.now(UTC).replace(microsecond=0)
        return httpx2.Response(
            200,
            json={
                "name": f"cachedContents/g4-synthetic-{generation}",
                "model": request_body["model"],
                "createTime": now.isoformat().replace("+00:00", "Z"),
                "expireTime": (now + timedelta(seconds=expires_in))
                .isoformat()
                .replace("+00:00", "Z"),
                "usageMetadata": {"totalTokenCount": 42},
            },
            request=request,
        )
    if case == "stop-after" and not attempts:
        wait_for_stop()
    if (not attempts and case != "stop-after") or (
        case == "pacing_each_request" and forwarded not in attempts
    ):
        if case == "uncertain":
            raise httpx2.ReadError("Synthetic response loss", request=request)
        if case == "terminal_conflict":
            return httpx2.Response(
                200,
                json={
                    "id": "resp_synthetic",
                    "object": "response",
                    "status": "failed",
                    "output": [],
                    "error": {
                        "code": "server_error",
                        "type": "insufficient_quota",
                        "message": "PRIVATE_SYNTHETIC_CAUSE",
                    },
                },
            )
        rejected: dict[str, object]
        if spec.provider == "openai":
            error: dict[str, object] = {
                "message": "SYNTHETIC",
                "code": "rate_limit_exceeded",
                "type": "rate_limit_error",
            }
            if case == "openai_conflict":
                error["details"] = {"error_code": "insufficient_quota"}
            rejected = {"error": error}
        elif spec.provider == "anthropic":
            details = {"error_code": "ramp_limit_exceeded"}
            if case == "anthropic_conflict":
                details["reason"] = "spend_limit_exceeded"
            rejected = {
                "type": "error",
                "request_id": "req_synthetic",
                "error": {
                    "message": "SYNTHETIC",
                    "type": "rate_limit_error",
                    "details": details,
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
        headers = (
            {"retry-after-ms": "30000"}
            if case == "milliseconds"
            else {"retry-after": "0"}
        )
        return httpx2.Response(429, json=rejected, headers=headers)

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

if os.environ.get("G4_SYNTHETIC_CASE") == "stop-before":
    from judgmentllm.persistence.authority_execution import _DispatchPermit  # pyright: ignore[reportPrivateUsage]

    _consume = _DispatchPermit.consume

    def _pause_before_forward(self: _DispatchPermit, submission_id: str) -> None:
        wait_for_stop()
        _consume(self, submission_id)

    _DispatchPermit.consume = _pause_before_forward  # type: ignore[method-assign]
