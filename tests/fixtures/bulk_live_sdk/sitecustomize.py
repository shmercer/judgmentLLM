"""Record only synthetic scoring request bodies after the real SDK transport guard."""

import json
import sys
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
    spec = load_run_spec(Path("run.json"))
    assert isinstance(spec, RunSpecV3)
    return _response(spec, request, partial=False)


sys.addaudithook(_offline)
httpx2.AsyncHTTPTransport = lambda **_kwargs: httpx2.MockTransport(respond)  # type: ignore[assignment]
