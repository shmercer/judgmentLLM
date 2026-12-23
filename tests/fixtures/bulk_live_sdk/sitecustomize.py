"""Record only synthetic scoring request bodies after the real SDK transport guard."""

import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2


def _offline(event: str, args: tuple[Any, ...]) -> None:
    if event in ("socket.connect", "socket.bind") and sys.platform == "win32":
        # Windows asyncio uses a loopback socket pair for its wakeup channel.
        if args[1][0] in ("127.0.0.1", "::1"):
            return
    if event.startswith("socket.") and event not in (
        "socket.__new__",
        "socket.gethostname",
    ):
        raise AssertionError("Provider sockets are blocked in the CLI fixture")


def respond(request: httpx2.Request) -> httpx2.Response:
    from test_bulk_live_sdk import _response  # pyright: ignore[reportPrivateUsage]

    from judgmentllm.config import RunSpecV3, load_run_spec

    with Path("wire.jsonl").open("a", encoding="utf-8") as log:
        log.write(
            json.dumps({"path": request.url.path, "body": request.content.decode()})
            + "\n"
        )
    assert request.method == "POST"
    if os.environ.get("JUDGMENTLLM_SDK_FIXTURE_CRASH_AFTER_FORWARD") == "1":
        os._exit(97)
    if request.url.path == "/v1beta/cachedContents":
        body = json.loads(request.content)
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=int(body["ttl"].removesuffix("s")))
        return httpx2.Response(
            200,
            json={
                "name": "cachedContents/synthetic-original",
                "model": body["model"],
                "createTime": now.isoformat().replace("+00:00", "Z"),
                "expireTime": expires.isoformat().replace("+00:00", "Z"),
                "usageMetadata": {"totalTokenCount": 1024},
            },
            request=request,
        )
    spec = load_run_spec(Path("run.json"))
    assert isinstance(spec, RunSpecV3)
    if spec.task_kind == "pairwise":
        from test_openai_lifecycle import envelope

        assert request.url.path == "/v1/responses"
        call = len(Path("wire.jsonl").read_text(encoding="utf-8").splitlines())
        if call in (3, 4):
            raise httpx2.ReadTimeout("Synthetic acceptance is unknown", request=request)
        winner = {2: "essay_02", 5: "invalid"}.get(call, "essay_01")
        body = envelope(spec.endpoint, json.dumps({"winner_id": winner}))
        return httpx2.Response(200, json=body, request=request)
    return _response(spec, request, partial=False)


sys.addaudithook(_offline)
httpx2.AsyncHTTPTransport = lambda **_kwargs: httpx2.MockTransport(respond)  # type: ignore[assignment]
