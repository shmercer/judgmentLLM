"""Explicit-cache contracts through the CLI, durable run and pinned SDK."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import json
import socket
from base64 import b64encode
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from threading import local
from types import SimpleNamespace
from typing import Any, Literal, cast

import httpx2
import pytest
from durable_evidence_fixture import specification
from native_transport_fixture import context_for
from test_openai_lifecycle import envelope, production_spec
from typer.testing import CliRunner

from judgmentllm import (
    _auth,
    cache_advisory,
    lifecycle,
    production_prompts,
    production_transport,
)
from judgmentllm.cache_policy import CacheBreakpoint, validate_openai_explicit_scope
from judgmentllm.cli import app
from judgmentllm.config import RunSpecV3, load_run_spec
from judgmentllm.execution import execute_run
from judgmentllm.output_contracts import RubricOutputContract, wire_winner_ids
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.persistence.transport_receipts import transport_reference
from judgmentllm.planning import PlannedRequest
from judgmentllm.preparation import PreparedRun, open_prepared_run, prepare_run
from judgmentllm.preparation.freezing import PreparationError
from judgmentllm.production_transport import (
    CachePrefixV1,
    PreparedRequestV4,
    TransportCommitmentV2,
    production_context,
)
from judgmentllm.prompts import PromptError, _ProtectedSpan
from judgmentllm.providers import openai
from judgmentllm.results import PairwiseResult, RubricResult
from judgmentllm.transport import TransportIntegrityError

_STUDENTS = ("Student canary α e\u0301 雪", "Student canary β 👩🏽‍💻")
_IDS = ("source-student-0001", "source-student-0002")
_RUBRIC = "Criterion 雪"
_EXEMPLAR = "Frozen synthetic reference e\u0301 👩🏽‍💻"
_METADATA = "Approved public example metadata 雪"
_RUN_ID = "exact-advisory-fixture"


def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("test must never reach credentials or the external network")


def _synthetic_credentials(_provider: str) -> SimpleNamespace:
    return SimpleNamespace(_api_key=lambda: "synthetic-sdk-key")


@pytest.fixture(autouse=True)
def blocked_network_and_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    stdlib_socketpair = socket.socketpair
    original_connect = socket.socket.connect
    pair_scope = local()
    loopback = {socket.AF_INET: "127.0.0.1", socket.AF_INET6: "::1"}

    def scoped_socketpair(
        *args: Any, **kwargs: Any
    ) -> tuple[socket.socket, socket.socket]:
        previous = getattr(pair_scope, "active", False)
        pair_scope.active = True
        try:
            return stdlib_socketpair(*args, **kwargs)
        finally:
            pair_scope.active = previous

    def guarded_connect(current: socket.socket, address: object) -> None:
        # Windows Proactor wakeups use the stdlib TCP socketpair fallback.
        if getattr(pair_scope, "active", False) and type(address) is tuple:
            endpoint = cast(tuple[object, ...], address)
            if (
                len(endpoint) in (2, 4)
                and type(endpoint[0]) is str
                and endpoint[0] == loopback.get(current.family)
            ):
                original_connect(current, cast(Any, endpoint))
                return
        _forbidden()

    monkeypatch.setattr(socket, "socketpair", scoped_socketpair)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _forbidden)
    for name in (
        "create_connection",
        "getaddrinfo",
        "gethostbyname",
        "gethostbyname_ex",
        "gethostbyaddr",
        "getnameinfo",
    ):
        monkeypatch.setattr(socket, name, _forbidden)
    monkeypatch.setattr(openai, "_resolve_credentials", _forbidden)
    monkeypatch.setattr(_auth, "_resolve_credentials", _forbidden)
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)


def test_network_guard_limits_connect_to_stdlib_socketpair() -> None:
    asyncio.new_event_loop().close()
    sender, receiver = socket.socketpair()
    with sender, receiver:
        receiver.settimeout(1)
        sender.sendall(b"a")
        assert receiver.recv(1) == b"a"

    with pytest.raises((ValueError, OSError)):
        socket.socketpair(type=-1)
    with socket.socket() as probe:
        probe.close()
        for host in ("127.0.0.1", "::1", "203.0.113.1"):
            with pytest.raises(AssertionError, match="external network"):
                probe.connect((host, 0))
        with pytest.raises(AssertionError, match="external network"):
            probe.connect_ex(("127.0.0.1", 0))

    with pytest.raises(AssertionError, match="external network"):
        socket.getaddrinfo("127.0.0.1", 0, flags=socket.AI_NUMERICHOST)
    for resolve in (openai._resolve_credentials, _auth._resolve_credentials):
        assert resolve is _forbidden
        with pytest.raises(AssertionError, match="credentials"):
            resolve("openai")


def _config(
    tmp_path: Path,
    *,
    pairwise: bool = False,
    capture: Literal["full", "minimal"] = "minimal",
) -> Path:
    config = specification(
        tmp_path / "source", capture=capture, pairwise=pairwise, explanations=False
    )
    data = json.loads(config.read_text(encoding="utf-8"))
    data.update(
        schema_version=3,
        provider="openai",
        endpoint="responses",
        model="gpt-6-luna",
        account_scope="synthetic-account",
        strict_capabilities=True,
        exemplars=[
            {
                "exemplar_id": "stable-example",
                "text": _EXEMPLAR,
                "metadata": {"public": _METADATA},
            }
        ],
    )
    data["execution"]["cache_policy"] = "explicit"
    data["prompt"].update(
        structured_output="native",
        native_mechanism="openai.responses.text.format",
        cache_breakpoints=[
            {"after": "assessment"},
            {"after": "exemplar", "exemplar_id": "stable-example"},
        ],
    )
    records = [
        {"item_id": ident, "text": value}
        for ident, value in zip(_IDS, _STUDENTS, strict=True)
    ]
    Path(data["input"]).write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    if pairwise:
        pairs = Path(data["pairs"])
        standard = json.loads(pairs.read_text(encoding="utf-8"))
        standard.update(
            left_item_id=_IDS[0], right_item_id=_IDS[1], presented_order=list(_IDS)
        )
        reversed_pair = {
            **standard,
            "pair_uid": "private-reversed-occurrence",
            "source_pair_uid": standard["pair_uid"],
            "presented_order": list(reversed(_IDS)),
            "is_reversal": True,
            "reversal_group": "private-reversal-group",
        }
        pairs.write_text(
            json.dumps(standard) + "\n" + json.dumps(reversed_pair) + "\n",
            encoding="utf-8",
        )
        data["criteria"][0]["description"] = _RUBRIC
    else:
        data["rubric"]["description"] = _RUBRIC
    config.write_text(json.dumps(data), encoding="utf-8")
    return config


def _estimated(
    joined: int, blocks: int, *, second_long: bool = False
) -> cache_advisory.Estimator:
    def count(text: str) -> int:
        assert all(value not in text for value in (*_IDS, *_STUDENTS))
        if _METADATA in text and _RUBRIC not in text:
            return 1000 if second_long else blocks - joined
        if _METADATA in text:
            return 2023 if second_long else joined
        return joined

    return "ready", count


def _counting_fault(text: str) -> int:
    if _METADATA in text and _RUBRIC not in text:
        raise ValueError("local encoding failed at one block")
    return 1025


def _cli(args: list[str], *, expected: int = 0) -> dict[str, Any]:
    result = CliRunner().invoke(app, [*args, "--json"], catch_exceptions=False)
    assert result.exit_code == expected, result.output
    body = json.loads(result.stdout)
    serialized = json.dumps(body, ensure_ascii=False) + result.stderr
    assert all(s not in serialized for s in (*_STUDENTS, *_IDS, _EXEMPLAR, _METADATA))
    return body


def _sdk_fixture(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_first_group: bool = False,
    reject: int | None = None,
) -> list[tuple[PreparedRequestV4, dict[str, Any]]]:
    sdk_calls: list[tuple[PreparedRequestV4, dict[str, Any]]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        wire = openai._INVOKING.get()
        assert isinstance(wire, PreparedRequestV4)
        assert request.url.path == "/v1/responses"
        assert request.content == wire.payload
        assert bytes_digest(request.content) == wire.transport_commitment.payload_sha256
        sdk_calls.append((wire, json.loads(request.content)))
        if reject is not None:
            return httpx2.Response(
                reject,
                json={"error": {"message": "synthetic provider rejection"}},
                request=request,
            )
        contract = wire.output_commitment.contract
        if isinstance(contract, RubricOutputContract):
            output = {
                "scores": [
                    {
                        "trait_id": trait.trait_id,
                        "category_label": "synthetic-invalid"
                        if fail_first_group and len(sdk_calls) == 1 and index == 1
                        else trait.levels[0].label,
                    }
                    for index, trait in enumerate(contract.traits)
                ]
            }
        else:
            output = {"winner_id": wire_winner_ids(contract)[0]}
        reply = envelope("responses", json.dumps(output))
        reply["service_tier"] = "default"
        reply["id"] = f"synthetic-{len(sdk_calls)}"
        details = reply["usage"]["input_tokens_details"]
        if len(sdk_calls) == 1:
            details["cached_tokens"] = 0
        else:
            details.pop("cached_tokens")
        if len(sdk_calls) > 1:
            details["cache_write_tokens"] = 0
        return httpx2.Response(200, json=reply, request=request)

    def adapter(
        provider: str, endpoint: str, model: str, *args: Any, **kwargs: Any
    ) -> openai.OpenAIAdapter:
        assert (provider, endpoint, model) == ("openai", "responses", "gpt-6-luna")
        return openai.OpenAIAdapter(
            endpoint, model, http_transport=httpx2.MockTransport(respond)
        )

    monkeypatch.setattr(lifecycle, "_execution_adapter", adapter)
    monkeypatch.setattr(
        lifecycle, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=_RUN_ID))
    )

    monkeypatch.setattr(openai, "_resolve_credentials", _synthetic_credentials)
    monkeypatch.setattr(_auth, "_resolve_credentials", _synthetic_credentials)
    return sdk_calls


def _assert_wire(wire: PreparedRequestV4, body: dict[str, Any]) -> list[dict[str, Any]]:
    assert body["model"] == "gpt-6-luna"
    assert body["service_tier"] == "default"
    assert body["store"] is False and body["stream"] is False
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    assert not any("retention" in key for key in body)
    assert len(body["input"]) == 1 and body["input"][0]["role"] == "user"
    blocks = body["input"][0]["content"]
    assert all(block["type"] == "input_text" for block in blocks)
    assert all(
        block["prompt_cache_breakpoint"] == {"mode": "explicit"}
        for block in blocks[:-1]
    )
    assert "prompt_cache_breakpoint" not in blocks[-1]
    assert "".join(block["text"] for block in blocks) == wire.rendered_text
    assert all(
        value not in "".join(b["text"] for b in blocks[:-1])
        for value in (*_STUDENTS, *_IDS)
    )
    projection = wire.output_commitment.projection
    assert projection is not None
    assert body["text"] == json.loads(projection.format_fragment_text)["text"]
    layout = wire.transport_commitment.explicit_cache
    assert layout is not None and layout.effective_ttl == "30m"
    for index, prefix in enumerate(layout.prefixes, 1):
        encoded = "".join(block["text"] for block in blocks[:index]).encode()
        assert prefix.prefix_bytes == len(encoded)
        assert prefix.prefix_sha256 == bytes_digest(encoded)
    return blocks


def _prepare(config: Path, store: Path) -> PreparedRun:
    spec = load_run_spec(config)
    assert isinstance(spec, RunSpecV3)
    return prepare_run(
        config,
        store=store,
        run_id=_RUN_ID,
        capabilities=openai.OpenAIAdapter(spec.endpoint, spec.model).capabilities(spec),
        transport_context=production_context(spec),
    )


def _manifest_bytes(prepared: PreparedRun) -> bytes:
    manifest = prepared.store.reference_path("manifest.json").read_bytes()
    assert manifest == canonical_bytes(prepared.manifest)
    assert bytes_digest(manifest) == prepared.manifest_sha256
    return manifest


def _seal(
    store: Path, spec: RunSpecV3
) -> tuple[bytes, tuple[TransportCommitmentV2, ...]]:
    with open_prepared_run(
        _RUN_ID,
        store=store,
        spec=spec,
        transport_context=production_context(spec),
        capability_resolver=openai.OpenAIAdapter(
            spec.endpoint, spec.model
        ).capabilities,
    ) as prepared:
        manifest = _manifest_bytes(prepared)
        attempts = tuple(prepared.repository.iter_attempts(_RUN_ID))
        receipts = tuple(prepared.transport_for_attempt(x.attempt_id) for x in attempts)
    assert all(isinstance(receipt, TransportCommitmentV2) for receipt in receipts)
    return manifest, tuple(
        receipt for receipt in receipts if isinstance(receipt, TransportCommitmentV2)
    )


@pytest.mark.parametrize(
    "estimator, first_warning",
    [
        (_estimated(1023, 1023, second_long=True), ["short"]),
        (_estimated(1024, 1024), ["borderline"]),
        (_estimated(1025, 1025), ["borderline"]),
        (_estimated(1022, 1025), ["short"]),
        (("asset_unavailable", None), ["unknown"]),
        (("ready", _counting_fault), ["borderline"]),
    ],
    ids=[
        "short-then-long",
        "borderline",
        "near-minimum",
        "disagreement",
        "unknown",
        "count-fault",
    ],
)
def test_advisory_never_changes_wire_or_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    estimator: cache_advisory.Estimator,
    first_warning: list[str],
) -> None:
    config = _config(tmp_path)
    spec = load_run_spec(config)
    assert isinstance(spec, RunSpecV3)
    calls = _sdk_fixture(monkeypatch)
    monkeypatch.setattr(cache_advisory, "_estimator", lambda: estimator)
    report = _cli(["templates", "preview", "--config", str(config)])["data"]
    assert report["qualification"] == "offline_candidate"
    assert report["physical_requests"] == 2
    assert report["requests"][0]["estimator_version"] == 2
    markers = report["requests"][0]["markers"]
    assert markers[0]["warnings"] == first_warning
    if estimator[1] is not None:
        expected = estimator[1](_RUBRIC)
        assert markers[0]["joined_estimate"] == markers[0]["block_estimate"] == expected
    if estimator[1] is _counting_fault:
        assert markers[0]["joined_estimate"] == markers[0]["block_estimate"] == 1025
        assert markers[1]["joined_estimate"] is markers[1]["block_estimate"] is None
        assert markers[1]["warnings"] == ["unknown"]
    if first_warning == ["short"] and estimator[1] is not None:
        if estimator[1](_RUBRIC + _METADATA) == 2023:
            assert [marker["joined_estimate"] for marker in markers] == [1023, 2023]
            assert markers[1]["warnings"] == []
        else:
            assert markers[1]["warnings"] == ["borderline", "disagreement"]

    first_store = tmp_path / "first"
    run = ["run", "--config", str(config), "--store"]
    assert _cli([*run, str(first_store)])["run_status"] == "completed"
    first_calls = tuple(calls)
    assert len(first_calls) == 2
    for wire, body in first_calls:
        blocks = _assert_wire(wire, body)
        assert len(blocks) == 3
        assert blocks[0]["text"].endswith("**Category `low`**")
        assert _EXEMPLAR in blocks[1]["text"] and blocks[1]["text"].endswith('雪"}')
        assert any(student in blocks[2]["text"] for student in _STUDENTS)
    assert (
        first_calls[0][0].transport_commitment.explicit_cache
        == first_calls[1][0].transport_commitment.explicit_cache
    )

    monkeypatch.setattr(
        cache_advisory, "_estimator", lambda: ("tokenizer_unavailable", None)
    )
    second_store = tmp_path / "second"
    assert _cli([*run, str(second_store)])["run_status"] == "completed"
    assert {wire.request_uid: wire.payload for wire, _ in first_calls} == {
        wire.request_uid: wire.payload for wire, _ in calls[2:]
    }
    assert _seal(first_store, spec) == _seal(second_store, spec)


@pytest.mark.parametrize("fault", ["missing", "unreadable", "corrupt", "write"])
def test_optional_companion_faults_across_public_preflight_submit_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    config = _config(tmp_path)
    spec = load_run_spec(config)
    assert isinstance(spec, RunSpecV3)
    calls = _sdk_fixture(monkeypatch, fail_first_group=True)
    monkeypatch.setattr(cache_advisory, "_estimator", lambda: _estimated(1023, 1023))
    baseline = tmp_path / "baseline"
    with _prepare(config, baseline):
        pass
    baseline_seal = _seal(baseline, spec)
    original_publish = ArtifactStore.publish_reference
    original_open = Path.open
    publications: list[tuple[str, bool, bool]] = []

    def publish(store: ArtifactStore, identity: Any, name: str) -> Path:
        if not name.startswith("cache-advisories/"):
            return original_publish(store, identity, name)
        with ReadOnlyRepository(store.root.parents[1]) as repo:
            (run_id,) = repo.connection.execute("SELECT run_id FROM runs").fetchone()
            sealed = repo.get_run(run_id).manifest_sha256 is not None
            published_retry = bool(
                repo.connection.execute(
                    "SELECT 1 FROM submissions JOIN attempts USING (run_id, attempt_id) "
                    "WHERE run_id = ? AND attempt_number = 2",
                    (run_id,),
                ).fetchone()
            )
        publications.append((name, sealed, published_retry))
        path = store.reference_path(name)
        if fault == "write":
            raise OSError("private advisory write failure")
        if fault == "missing":
            return path
        path = original_publish(store, identity, name)
        if fault == "corrupt":
            path.write_bytes(b"corrupt private diagnostic")
        return path

    def open_path(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if (
            fault == "unreadable"
            and mode == "rb"
            and path.parent.name == "cache-advisories"
        ):
            raise PermissionError("private diagnostic read failure")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(ArtifactStore, "publish_reference", publish)
    monkeypatch.setattr(Path, "open", open_path)
    for args in (["validate"], ["plan"], ["templates", "preview"]):
        data = _cli([*args, "--config", str(config)])["data"]
        assert data.get("valid", True) is True
        report = data.get("cache_advisory", data)
        assert len(report["requests"]) == 2
        for diagnostic in report["requests"]:
            assert diagnostic["asset_status"] == "advisory_unavailable"
            assert all(
                marker["warnings"] == ["unknown"] for marker in diagnostic["markers"]
            )
    assert calls == []

    store = tmp_path / "run"
    options = ["--store", str(store), "--config", str(config)]
    _cli(["run", *options], expected=3)
    assert len(calls) == 2
    before = _seal(store, spec)
    assert before == baseline_seal
    _, receipts_before = before
    for wire, body in calls:
        _assert_wire(wire, body)
        assert wire.transport_commitment in receipts_before
    with ReadOnlyRepository(store) as repo:
        (failed,) = [
            row.task_id for row in repo.iter_results(_RUN_ID) if row.status == "invalid"
        ]
    _cli(["resume", "--run", _RUN_ID, *options], expected=3)
    assert len(calls) == 2 and _seal(store, spec) == before

    retry = [
        "resume",
        "--run",
        _RUN_ID,
        *options,
        "--retry-task",
        failed,
        "--retry-id",
        "one-subset",
    ]
    assert _cli(retry)["run_status"] == "completed"
    assert len(calls) == 3
    assert _seal(store, spec)[0] == before[0]
    subset, body = calls[-1]
    _assert_wire(subset, body)
    prior = next(
        receipt
        for receipt in receipts_before
        if receipt.identity.request_uid == subset.request_uid
    )
    committed = subset.transport_commitment
    assert committed.identity.attempt_id != prior.identity.attempt_id
    assert committed.explicit_cache != prior.explicit_cache
    assert committed.payload_sha256 != prior.payload_sha256
    assert committed.parent_commitment_sha256 == prior.commitment_sha256
    assert all(sealed for _, sealed, _ in publications)
    name = f"cache-advisories/{committed.commitment_sha256}.json"
    assert [published for path, _, published in publications if path == name] == [True]
    assert _cli(retry)["run_status"] == "completed"
    assert len(calls) == 3
    with ReadOnlyRepository(store) as repo:
        evidence = tuple(repo.iter_evidence(_RUN_ID))
        assert len(evidence) == 3
        usage = [row.usage for row in evidence]
        assert all(row is not None for row in usage)
        assert [
            row.cache_read_tokens
            for row in usage
            if row and row.cache_read_tokens is not None
        ] == [0]
        assert sorted(
            row.cache_write_tokens
            for row in usage
            if row and row.cache_write_tokens is not None
        ) == [0, 0]


def test_reversal_native_parity_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, pairwise=True)
    calls = _sdk_fixture(monkeypatch)
    store = tmp_path / "run"
    _cli(["run", "--config", str(config), "--store", str(store)])
    first, second = (_assert_wire(wire, body) for wire, body in calls)
    assert first[:-1] == second[:-1]
    assert first[-1]["text"].index(_STUDENTS[0]) < first[-1]["text"].index(_STUDENTS[1])
    assert second[-1]["text"].index(_STUDENTS[0]) > second[-1]["text"].index(
        _STUDENTS[1]
    )
    for wire, body in calls:
        assert (
            "private-reversed-occurrence" not in body["input"][0]["content"][0]["text"]
        )
        assert "private-reversal-group" not in wire.rendered_text
    with ReadOnlyRepository(store) as repo:
        normal, reverse = tuple(repo.iter_results(_RUN_ID))
        assert isinstance(normal, PairwiseResult) and isinstance(
            reverse, PairwiseResult
        )
        assert normal.original_order == reverse.original_order == list(_IDS)
        assert normal.presented_order == list(_IDS)
        assert reverse.presented_order == list(reversed(_IDS))
        assert (normal.winner_id, reverse.winner_id) == _IDS
    assert lifecycle.export_run_results(
        _RUN_ID, store=store, format="csv", view="r"
    ).files


def test_four_markers_and_damaged_rank_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    data = json.loads(config.read_text(encoding="utf-8"))
    data["exemplars"].append(
        {"exemplar_id": "second-example", "text": "Another frozen exemplar"}
    )
    data["prompt"]["cache_breakpoints"].extend(
        [
            {"after": "exemplar", "exemplar_id": "second-example"},
            {"after": "output_instructions"},
        ]
    )
    config.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "fb374d419588a4632f3f557e76b4b70aebbca790").write_bytes(
        b"bad rank file"
    )
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache_advisory, "import_module", _forbidden)
    report = _cli(["templates", "preview", "--config", str(config)])["data"]
    first = report["requests"][0]
    assert first["asset_status"] == "asset_invalid"
    assert [(m["anchor"], m["warnings"]) for m in first["markers"]] == [
        (anchor, ["unknown"])
        for anchor in ("assessment", "exemplar", "exemplar", "output_instructions")
    ]
    calls = _sdk_fixture(monkeypatch)
    _cli(["run", "--config", str(config), "--store", str(tmp_path / "store")])
    assert len(calls) == 2
    for wire, body in calls:
        blocks = _assert_wire(wire, body)
        assert len(blocks) == 5
        assert "Another frozen exemplar" in blocks[2]["text"]
        assert blocks[3]["text"].startswith("\n\n## Output Format")
        assert any(student in blocks[4]["text"] for student in _STUDENTS)


@pytest.mark.parametrize(
    "fault, status",
    [
        ("missing", "asset_unavailable"),
        ("unreadable", "asset_unavailable"),
        ("wrong-version", "tokenizer_incompatible"),
        ("missing-tokenizer", "tokenizer_unavailable"),
        ("broken-ranks", "asset_invalid"),
    ],
)
def test_local_rank_faults_return_no_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, status: str
) -> None:
    asset = tmp_path / "fb374d419588a4632f3f557e76b4b70aebbca790"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    ranks = b"not trusted rank syntax" if fault == "broken-ranks" else b"YQ== 0\n"
    if fault != "missing":
        asset.write_bytes(ranks)
        # Deliberately isolate parser faults from the earlier digest check.
        monkeypatch.setattr(cache_advisory, "_ASSET_SHA256", bytes_digest(ranks))
    original_open = Path.open

    def open_path(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if fault == "unreadable" and path == asset:
            raise PermissionError("synthetic unreadable local rank")
        return original_open(path, mode, *args, **kwargs)

    def installed(_package: str) -> str:
        if fault == "missing-tokenizer":
            raise PackageNotFoundError("tiktoken")
        return "0.13.0" if fault == "wrong-version" else "0.14.0"

    with monkeypatch.context() as local:
        local.setattr(Path, "open", open_path)
        local.setattr(cache_advisory, "version", installed)
        local.setattr(cache_advisory, "import_module", _forbidden)
        assert cache_advisory._estimator() == (status, None)
    if fault != "missing":
        assert asset.read_bytes() == ranks


def test_local_synthetic_ranks_produce_ready_preview_estimates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    data = json.loads(config.read_text(encoding="utf-8"))
    data["exemplars"][0]["text"] += " zz"
    config.write_text(json.dumps(data), encoding="utf-8")

    # All UTF-8 bytes are encodable, with exactly one merge in the exemplar.
    tokens = [bytes([value]) for value in range(256)] + [b"zz"]
    ranks = b"".join(
        b64encode(token) + f" {rank}\n".encode("ascii")
        for rank, token in enumerate(tokens)
    )
    (tmp_path / "fb374d419588a4632f3f557e76b4b70aebbca790").write_bytes(ranks)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache_advisory, "_ASSET_SHA256", bytes_digest(ranks))

    report = _cli(["templates", "preview", "--config", str(config)])["data"]
    assert report["physical_requests"] == len(report["requests"]) == 2
    for request in report["requests"]:
        assert request["asset_status"] == "ready"
        assert request["tokenizer_version"] == "0.14.0"
        assert [marker["anchor"] for marker in request["markers"]] == [
            "assessment",
            "exemplar",
        ]
        for marker, merges in zip(request["markers"], (0, 1), strict=True):
            expected = marker["prefix_bytes"] - merges
            assert marker["joined_estimate"] == marker["block_estimate"] == expected
            assert marker["warnings"] == ["short"]


def test_companion_bounds_and_canonical_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _prepare(_config(tmp_path), tmp_path / "run") as prepared:
        first = _frozen_wires(prepared)[0].transport_commitment
        path = prepared.store.reference_path(
            f"cache-advisories/{first.commitment_sha256}.json"
        )
        original = path.read_bytes()
        monkeypatch.setattr(cache_advisory, "_MAX_REPORTS", 1)
        for malformed in (
            original + b"\n",
            b"x" * (cache_advisory._MAX_COMPANION_BYTES + 1),
        ):
            path.write_bytes(malformed)
            report = cache_advisory.cache_advisory_report(prepared)
            assert (
                report is not None
                and report.physical_requests == 2
                and report.truncated
            )
            (unavailable,) = report.requests
            assert unavailable.asset_status == "advisory_unavailable"
            assert all(
                marker.warnings == ("unknown",) for marker in unavailable.markers
            )


def test_advisory_iteration_failure_does_not_fail_plain_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)

    def unavailable(_prepared: PreparedRun) -> Any:
        raise OSError("private diagnostic iteration failure")

    monkeypatch.setattr(cache_advisory, "_initial_receipts", unavailable)
    result = CliRunner().invoke(
        app, ["templates", "preview", "--config", str(config)], catch_exceptions=False
    )
    assert result.exit_code == 0 and result.stderr == ""
    report = json.loads(result.stdout)
    assert report["physical_requests"] == 2 and report["truncated"]
    assert report["requests"] == []
    selected = CliRunner().invoke(
        app,
        ["templates", "preview", "--config", str(config), "--item-id", _IDS[0]],
        catch_exceptions=False,
    )
    assert selected.exit_code == 2 and selected.stdout == ""
    assert selected.stderr == "Error: Invalid configuration or prompt selection.\n"


def test_explicit_preview_pricing_guidance_is_redacted_and_display_only(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    args = ["templates", "preview", "--config", str(config)]
    plain = CliRunner().invoke(app, args, catch_exceptions=False)
    assert plain.exit_code == 0 and plain.stderr == ""
    report = json.loads(plain.stdout)
    assert report.pop("schema_version") == 1
    assert report == _cli(args)["data"]
    assert report["requests"]
    assert report["pricing_guidance"] == (
        "Cached reads use the cached-input rate. New cache writes can be charged "
        "even without a later hit. Cost is unknown without complete, consistent "
        "provider usage and applicable model and tier rates."
    )
    assert all(
        value not in json.dumps(report, ensure_ascii=False)
        for value in (*_STUDENTS, *_IDS, _EXEMPLAR, _METADATA)
    )
    plan = _cli(["plan", "--config", str(config)])["data"]
    assert "pricing_guidance" not in plan["cache_advisory"]


def test_legacy_plain_preview_rethrows_explicit_cache_error(tmp_path: Path) -> None:
    config = _config(tmp_path)
    data = json.loads(config.read_text(encoding="utf-8"))
    data["strict_capabilities"] = False
    data["prompt"] = {"structured_output": "text"}
    config.write_text(json.dumps(data), encoding="utf-8")
    assert load_run_spec(config).cache_policy_version == 2

    with pytest.raises(lifecycle.LifecycleError) as rejected:
        CliRunner().invoke(
            app,
            [
                "templates",
                "preview",
                "--config",
                str(config),
                "--item-id",
                _IDS[0],
                "--trait",
                "01",
            ],
            catch_exceptions=False,
        )

    error = rejected.value
    assert error.category == "unsupported_capability"
    assert error.message == (
        "Unsupported or unverified OpenAI settings: execution.cache_policy; "
        "revise these settings or obtain reviewed exact-scope evidence"
    )
    assert error.run_id is None and error.store is None


def test_advisory_skips_an_incompatible_transport_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    off = production_spec(
        tmp_path / "off-sources", capture="minimal", explanations=False
    )
    with prepare_run(
        off,
        store=tmp_path / "off",
        run_id=_RUN_ID,
        capabilities=openai.OpenAIAdapter(off.endpoint, off.model).capabilities(off),
        transport_context=production_context(off),
    ) as uncached:
        attempt = next(uncached.repository.iter_attempts(_RUN_ID))
        off_receipt = uncached.transport_for_attempt(attempt.attempt_id)
    assert isinstance(off_receipt, TransportCommitmentV2)
    assert off_receipt.explicit_cache is None

    with _prepare(_config(tmp_path), tmp_path / "run") as prepared:
        expected = cache_advisory.cache_advisory_report(prepared)
        assert expected is not None and len(expected.requests) == 2
        first = next(prepared.repository.iter_attempts(_RUN_ID))
        read_receipt = prepared.transport_for_attempt

        def misrouted(attempt_id: str):
            return (
                off_receipt
                if attempt_id == first.attempt_id
                else read_receipt(attempt_id)
            )

        with monkeypatch.context() as advisory:
            advisory.setattr(prepared, "transport_for_attempt", misrouted)
            report = cache_advisory.cache_advisory_report(prepared)
        assert report == expected.model_copy(
            update={"requests": expected.requests[1:], "truncated": True}
        )
        assert cache_advisory.cache_advisory_report(prepared) == expected


def test_wire_rejects_damaged_cache_layout_and_scope(tmp_path: Path) -> None:
    with _prepare(_config(tmp_path), tmp_path / "run") as prepared:
        wire = _frozen_wires(prepared)[0]
        receipt, output = wire.transport_commitment, wire.output_commitment
        layout = receipt.explicit_cache
        assert layout is not None
        first, second = layout.prefixes

        # A self-consistent attempt still requires the correct marks and text.
        for damage in (
            None,
            layout.model_copy(
                update={
                    "prefixes": (
                        first.model_copy(update={"anchor": "output_instructions"}),
                        second,
                    )
                }
            ),
            layout.model_copy(
                update={
                    "prefixes": (
                        first.model_copy(update={"prefix_sha256": "f" * 64}),
                        second,
                    )
                }
            ),
        ):
            with pytest.raises(TransportIntegrityError):
                production_transport.build_openai_request_body(
                    endpoint=wire.endpoint,
                    model=wire.model,
                    prompt=wire.rendered_text,
                    output=output,
                    generation=wire.generation,
                    cache=damage,
                )
        for update in ({"cache_breakpoints": None}, {"service_policy": None}):
            with pytest.raises(ValueError):
                type(output).model_validate({**dict(output), **update})
        for update in ({"explicit_cache": None}, {"bulk_live": True}):
            damaged = {**dict(receipt), **update}
            damaged.pop("commitment_sha256")
            damaged["commitment_sha256"] = semantic_digest(
                "transport-commitment-v2", damaged
            )
            with pytest.raises(ValueError):
                TransportCommitmentV2.model_validate(damaged)

        with pytest.raises(ValueError, match="requires OpenAI Responses SDK"):
            validate_openai_explicit_scope(
                receipt.scope.model_copy(update={"sdk_version": "3.42.0"})
            )

        spec = prepared.spec
        assert isinstance(spec, RunSpecV3) and spec.prompt.cache_breakpoints is not None
        with pytest.raises(
            PreparationError, match="unsupported for this live transport"
        ):
            prepare_run(
                spec,
                store=tmp_path / "foreign-context",
                run_id=_RUN_ID,
                capabilities=prepared.capabilities,
                transport_context=context_for("openai.responses.text.format"),
            )
        with pytest.raises(ValueError):
            type(prepared.manifest).model_validate(
                {
                    **dict(prepared.manifest),
                    "execution": spec.execution.model_copy(
                        update={"mode": "batch_native"}
                    ),
                }
            )
        probe = production_transport._qualification_context(
            spec, source_commit="a" * 40
        )
        with pytest.raises(TransportIntegrityError):
            production_transport.build_output_commitment_v4(
                spec, wire.logical_request, probe
            )
        config = spec.model_copy(deep=True)
        assert config.prompt.cache_breakpoints is not None
        config.prompt.cache_breakpoints.reverse()
        with pytest.raises(PromptError):
            production_prompts.render_production_request(
                config,
                None,
                wire.logical_request,
                lambda _, value: prepared.get_response(value),
                output,
            )


@pytest.mark.parametrize(
    "setting, value",
    [
        ("provider", "anthropic"),
        ("provider", "gemini"),
        ("endpoint", "chat.completions"),
        ("endpoint", "decisions"),
        ("execution.mode", "batch_native"),
        ("execution.tier", "flex"),
        ("prompt.structured_output", "auto"),
        ("prompt.advanced", True),
        ("prompt.cache_ttl", "2h"),
        ("prompt.cache_breakpoints", []),
        ("prompt.cache_breakpoints", [{"after": "response"}]),
        ("prompt.cache_breakpoints", [{"after": "exemplar"}]),
        ("prompt.cache_breakpoints", [{"after": "assessment"}] * 5),
        ("execution.cache_policy", "off"),
        ("execution.cache_policy", "auto"),
    ],
)
def test_unsupported_explicit_cache_controls_fail_preflight(
    tmp_path: Path, setting: str, value: Any
) -> None:
    config = _config(tmp_path)
    data = json.loads(config.read_text(encoding="utf-8"))
    parent, _, child = setting.rpartition(".")
    (data[parent] if parent else data)[child] = value
    config.write_text(json.dumps(data), encoding="utf-8")
    _cli(["validate", "--config", str(config)], expected=2)


@pytest.mark.parametrize(
    "variant", ["missing", "order", "student", "duplicate", "cohort"]
)
def test_unsafe_structures_fail_before_required_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    config = _config(tmp_path)
    data = json.loads(config.read_text(encoding="utf-8"))
    markers = data["prompt"]["cache_breakpoints"]
    if variant == "missing":
        markers[1]["exemplar_id"] = "missing-exemplar"
    elif variant == "order":
        markers.reverse()
    elif variant == "duplicate":
        markers.append(markers[0])
    elif variant == "student":
        responses = Path(data["input"])
        records = [
            json.loads(line)
            for line in responses.read_text(encoding="utf-8").splitlines()
        ]
        for record in records:
            record["text"] = _STUDENTS[0]
        responses.write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        template = tmp_path / "unsafe.jinja"
        template.write_text(
            "{{ response }}\n{{ rubric }}\n{{ exemplars }}\n{{ output_instructions }}",
            encoding="utf-8",
        )
        data["prompt"]["file"] = str(template)
    config.write_text(json.dumps(data), encoding="utf-8")
    if variant == "cohort":
        original = production_prompts._render_text_v3
        count = 0

        def unstable(*args: Any, **kwargs: Any) -> str:
            nonlocal count
            rendered = original(*args, **kwargs)
            count += 1
            return rendered.replace(_RUBRIC, "Criterion 雨") if count == 2 else rendered

        monkeypatch.setattr(production_prompts, "_render_text_v3", unstable)

    def no_estimator() -> cache_advisory.Estimator:
        pytest.fail("unsafe preflight must fail before any estimator is called")

    monkeypatch.setattr(cache_advisory, "_estimator", no_estimator)
    _cli(["plan", "--config", str(config)], expected=2 if variant == "duplicate" else 1)
    if variant == "student":
        result = CliRunner().invoke(
            app,
            ["templates", "preview", "--config", str(config)],
            catch_exceptions=False,
        )
        assert result.exit_code == 2 and result.stdout == ""
        assert result.stderr == "Error: Explicit cache preview could not be prepared.\n"


def test_installed_sdk_mismatch_and_missing_execution_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm import planning

    config = _config(tmp_path)

    def wrong_sdk(_package: str) -> str:
        return "3.42.0"

    with monkeypatch.context() as bad_sdk:
        bad_sdk.setattr(planning, "version", wrong_sdk)
        _cli(["validate", "--config", str(config)], expected=2)
    _cli(["plan", "--config", str(config)])

    def missing_credential(_provider: str) -> Any:
        raise ValueError("No configured synthetic credential")

    monkeypatch.setattr(openai, "_resolve_credentials", missing_credential)
    monkeypatch.setattr(_auth, "_resolve_credentials", missing_credential)
    no_store = tmp_path / "no-store"
    _cli(["run", "--config", str(config), "--store", str(no_store)], expected=2)
    assert not no_store.exists()

    spec = load_run_spec(config)
    assert isinstance(spec, RunSpecV3)
    store = tmp_path / "prepared"
    with prepare_run(
        spec,
        store=store,
        run_id=_RUN_ID,
        transport_context=production_context(spec),
        capabilities=openai.OpenAIAdapter(spec.endpoint, spec.model).capabilities(spec),
    ):
        pass
    args = ["resume", "--run", _RUN_ID, "--config", str(config), "--store", str(store)]
    _cli(args, expected=2)
    status = lifecycle.get_run(_RUN_ID, store=store)
    assert status.attempts == 2 and not status.executor_active
    assert status.unresolved_submissions == 0


def _frozen_wires(prepared: PreparedRun) -> tuple[PreparedRequestV4, ...]:
    wires: list[PreparedRequestV4] = []
    for attempt in prepared.repository.iter_attempts(_RUN_ID):
        receipt = prepared.transport_for_attempt(attempt.attempt_id)
        assert isinstance(receipt, TransportCommitmentV2)
        wire = prepared.prepare_transport_attempt(
            prepared.dependency_for_request(attempt.request_uid),
            receipt.identity,
            frozen=receipt,
        )
        assert isinstance(wire, PreparedRequestV4)
        wires.append(wire)
    return tuple(wires)


@pytest.mark.parametrize("damage", ["none", "layout", "wrong-sdk", "missing-sdk"])
def test_full_capture_replay_uses_exact_seal_without_estimator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    config = _config(tmp_path, capture="full")
    store = tmp_path / "run"
    calls = _sdk_fixture(monkeypatch)
    with _prepare(config, store) as prepared:
        wires = _frozen_wires(prepared)
        manifest_path = prepared.store.reference_path("manifest.json")
        manifest = _manifest_bytes(prepared)
        receipt = wires[0].transport_commitment
        receipt_path = prepared.store.reference_path(
            transport_reference(receipt.identity.attempt_id)
        )
        repaired = receipt_path.read_bytes()
        advisory = prepared.store.reference_path(
            f"cache-advisories/{receipt.commitment_sha256}.json"
        )
        advisory.unlink()
        if damage == "layout":
            data = json.loads(repaired)
            data["explicit_cache"]["prefixes"][1]["prefix_bytes"] = data[
                "explicit_cache"
            ]["prefixes"][0]["prefix_bytes"]
            # Keep the outer commitment consistent so geometry is rejected on its own.
            data.pop("commitment_sha256")
            data["commitment_sha256"] = semantic_digest("transport-commitment-v2", data)
            receipt_path.write_bytes(canonical_bytes(data))
    config.parent.rename(tmp_path / "originals-unavailable")

    def forbid_estimation() -> cache_advisory.Estimator:
        pytest.fail("replay must not initialize the advisory estimator")

    def installed(_package: str) -> str:
        if damage == "missing-sdk":
            raise PackageNotFoundError("openai")
        return "3.42.0"

    monkeypatch.setattr(cache_advisory, "_estimator", forbid_estimation)
    resume = [
        "resume",
        "--run",
        _RUN_ID,
        "--store",
        str(store),
        "--use-frozen-snapshot",
    ]
    if damage != "none":
        with monkeypatch.context() as unavailable:
            if damage != "layout":
                unavailable.setattr(production_transport, "version", installed)
            _cli(resume, expected=1)
        assert calls == []
        status = lifecycle.get_run(_RUN_ID, store=store)
        assert status.attempts == len(wires) and status.unresolved_submissions == 0
        if damage == "layout":
            receipt_path.write_bytes(repaired)
    assert _cli(resume)["run_status"] == "completed"
    assert [(wire.payload, wire.transport_commitment) for wire, _ in calls] == [
        (wire.payload, wire.transport_commitment) for wire in wires
    ]
    assert manifest_path.read_bytes() == manifest and not advisory.exists()


def test_failed_changed_subset_leaves_no_new_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    instructions = "{{ rubric }}\n{{ exemplars }}\n{{ output_instructions }}"
    response = "{{ response }}"
    valid_template = f"{instructions}\n{response}\n"
    template_file = config.with_name("custom.jinja")
    template_file.write_text(valid_template, encoding="utf-8")
    document = json.loads(config.read_text(encoding="utf-8"))
    document["prompt"]["file"] = str(template_file)
    config.write_text(json.dumps(document), encoding="utf-8")

    spec = load_run_spec(config)
    assert isinstance(spec, RunSpecV3)
    store = tmp_path / "run"
    calls = _sdk_fixture(monkeypatch, fail_first_group=True)
    options = ["--store", str(store), "--config", str(config)]
    _cli(["run", *options], expected=3)
    before = _seal(store, spec)
    before_status = lifecycle.get_run(_RUN_ID, store=store)
    with ReadOnlyRepository(store) as repo:
        (failed,) = [
            row for row in repo.iter_results(_RUN_ID) if row.status == "invalid"
        ]
        directory = repo.run_directory(_RUN_ID)
    assert isinstance(failed, RubricResult)

    def receipt_files() -> set[Path]:
        return {
            path.relative_to(directory)
            for name in ("transports", "cache-advisories")
            for path in (directory / name).iterdir()
        }

    files = receipt_files()
    original_render = production_prompts._render_text_v3
    original_layout = production_prompts.cache_prefixes
    changed: list[str] = []
    layout_failures: list[str] = []

    def misplaced(
        spec: RunSpecV3,
        template: str | None,
        request: PlannedRequest,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        if request.trait_ids == (failed.trait_id,):
            assert template == valid_template
            assert tuple(task.task_id for task in request.tasks) == (failed.task_id,)
            changed.append(request.request_uid)
            template = f"{response}\n{instructions}\n"
        return original_render(spec, template, request, *args, **kwargs)

    def observe_layout(
        text: str, spans: list[_ProtectedSpan], selectors: tuple[CacheBreakpoint, ...]
    ) -> tuple[CachePrefixV1, ...]:
        try:
            return original_layout(text, spans, selectors)
        except PromptError as error:
            student = next(span for span in spans if span.kind == "response")
            assessment_end = max(
                span.end
                for span in spans
                if span.kind in {"rubric", "trait", "criterion"}
            )
            assert selectors[0].after == "assessment"
            assert 0 <= student.start < assessment_end < len(text.encode("utf-8"))
            layout_failures.append(str(error))
            raise

    retry = [
        "resume",
        "--run",
        _RUN_ID,
        *options,
        "--retry-task",
        failed.task_id,
        "--retry-id",
        "changed-subset",
    ]
    with monkeypatch.context() as invalid:
        invalid.setattr(production_prompts, "_render_text_v3", misplaced)
        invalid.setattr(production_prompts, "cache_prefixes", observe_layout)
        _cli(retry, expected=2)
    assert changed == [failed.request_uid]
    assert layout_failures == [
        "Cache breakpoint is out of order or crosses student input."
    ]
    assert len(calls) == 2 and _seal(store, spec) == before
    after = lifecycle.get_run(_RUN_ID, store=store)
    assert after.retry_operations == before_status.retry_operations == 0
    assert after.submission_certainty == before_status.submission_certainty
    assert receipt_files() == files
    assert template_file.read_text(encoding="utf-8") == valid_template

    def unavailable() -> cache_advisory.Estimator:
        raise OSError("private retry-estimator initialization failure")

    monkeypatch.setattr(cache_advisory, "_estimator", unavailable)
    assert _cli(retry)["run_status"] == "completed" and len(calls) == 3
    new_receipt = calls[-1][0].transport_commitment
    assert not (
        directory / "cache-advisories" / f"{new_receipt.commitment_sha256}.json"
    ).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["live", "bulk_live"])
@pytest.mark.parametrize(
    "cache,controls",
    [
        ("explicit", {"reasoning": {"effort": "low"}}),
        ("explicit", {"temperature": 0.25, "top_p": 0.8}),
        ("off", {"temperature": 0.25, "top_p": 0.8}),
    ],
)
async def test_sdk_shape_controls_with_optional_responses_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    cache: str,
    controls: dict[str, object],
) -> None:
    config = _config(tmp_path)
    data = json.loads(config.read_text())
    data.update(model="gpt-6.3-astra", account_scope=None)
    data["execution"]["mode"] = mode
    data["execution"]["cache_policy"] = cache
    if cache == "off":
        del data["prompt"]["cache_breakpoints"]
    data["generation"] = {"max_output_tokens": 256, **controls}
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "run"
    with _prepare(config, store) as prepared:
        wire = _frozen_wires(prepared)[0]
        spec = prepared.spec
    policy = wire.output_commitment.reasoning_policy
    if "reasoning" in controls:
        assert policy is not None and policy.capabilities.sdk_shape_only
        assert policy.capabilities.documented_default_effort is None
    else:
        assert policy is None
    body = json.loads(wire.payload)
    assert body["model"] == "gpt-6.3-astra"
    assert body["max_output_tokens"] == 256
    for field in ("reasoning", "temperature", "top_p"):
        if field in controls:
            assert body[field] == controls[field]
        else:
            assert field not in body
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    if cache == "explicit":
        assert body["input"][0]["content"][0]["prompt_cache_breakpoint"] == {
            "mode": "explicit"
        }
    else:
        assert "prompt_cache_breakpoint" not in body["input"][0]["content"][0]

    calls: list[httpx2.Request] = []

    def receive(request: httpx2.Request) -> httpx2.Response:
        sending = openai._INVOKING.get()
        assert isinstance(sending, PreparedRequestV4)
        calls.append(request)
        assert request.content == sending.payload
        request_body = json.loads(request.content)
        for field in ("reasoning", "temperature", "top_p", "prompt_cache_options"):
            if field in body:
                assert request_body[field] == body[field]
            else:
                assert field not in request_body
        contract = sending.output_commitment.contract
        assert isinstance(contract, RubricOutputContract)
        response = envelope(
            "responses",
            json.dumps(
                {
                    "scores": [
                        {
                            "trait_id": trait.trait_id,
                            "category_label": trait.levels[0].label,
                        }
                        for trait in contract.traits
                    ]
                }
            ),
        )
        response["service_tier"] = "default"
        return httpx2.Response(200, json=response)

    monkeypatch.setattr(openai, "_resolve_credentials", _synthetic_credentials)
    monkeypatch.setattr(_auth, "_resolve_credentials", _synthetic_credentials)
    adapter = openai.OpenAIAdapter(
        wire.endpoint, wire.model, http_transport=httpx2.MockTransport(receive)
    )
    try:
        report = await execute_run(_RUN_ID, spec=spec, store=store, adapter=adapter)
        assert not report.recovery_required
        assert report.summary.successful_results > 0 and len(calls) == 2
    finally:
        await adapter.aclose()

    data["model"] = "gpt-6-luna"
    if "reasoning" in controls:
        data["generation"]["reasoning"]["effort"] = "minimal"
    config.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises((PreparationError, ValueError)):
        _prepare(config, tmp_path / "known-incompatibility")
    if "temperature" in controls:
        data["model"] = "gpt-6.3-astra"
        data["generation"]["temperature"] = 2.25
        config.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises((PreparationError, ValueError)):
            _prepare(config, tmp_path / "invalid-temperature")
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_sdk_transport_rejects_changed_explicit_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _prepare(_config(tmp_path), tmp_path / "run") as prepared:
        wire = _frozen_wires(prepared)[0]
    adapter = openai.OpenAIAdapter(
        wire.endpoint, wire.model, http_transport=httpx2.MockTransport(_forbidden)
    )
    identity = wire.transport_commitment.identity
    try:
        with pytest.raises(openai.ProviderIntegrityError, match="invocation identity"):
            await adapter.submit(
                wire,
                submission_id="different-submission",
                correlation_id=identity.correlation_id,
            )
        assert adapter._client is None

        monkeypatch.setattr(openai, "_resolve_credentials", _synthetic_credentials)
        monkeypatch.setattr(_auth, "_resolve_credentials", _synthetic_credentials)
        # Exercise the SDK transport directly with a changed sealed request.
        client = await adapter._execution_client()
        state: dict[str, Any] = {"invoked": False}
        invoking = openai._INVOKING.set(wire)
        invocation_state = openai._INVOCATION_STATE.set(state)
        try:
            body = json.loads(wire.payload)
            body["model"] = "different-model"
            with pytest.raises(
                openai.ProviderIntegrityError, match="SDK request bytes"
            ):
                await client.responses.with_raw_response.create(**body)
        finally:
            openai._INVOCATION_STATE.reset(invocation_state)
            openai._INVOKING.reset(invoking)
        assert state == {"invoked": False} and adapter.actual_call_count == 0

    finally:
        await adapter.aclose()


@pytest.mark.parametrize("http_status, unresolved", [(400, 0), (500, 2)])
def test_provider_rejection_and_ambiguous_submission_do_not_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, http_status: int, unresolved: int
) -> None:
    config = _config(tmp_path)
    calls = _sdk_fixture(monkeypatch, reject=http_status)
    store = tmp_path / "run"
    options = ["--store", str(store), "--config", str(config)]
    result = _cli(["run", *options], expected=3)
    assert result["data"]["unresolved_submissions"] == unresolved
    assert len(calls) == 2
    for wire, body in calls:
        _assert_wire(wire, body)
    resume = _cli(["resume", "--run", _RUN_ID, *options], expected=3)
    assert resume["data"]["unresolved_submissions"] == unresolved
    assert resume["data"]["attempts"] == 2 and len(calls) == 2


def test_compiled_cold_warm_off_sdk_bytes_and_physical_usage(tmp_path: Path) -> None:
    """Generic synthetic SDK/receipt parity, without production send authority."""
    from judgmentllm.evidence import EvidenceIdentity, UsageContext
    from judgmentllm.evidence.usage import ProviderUsage
    from judgmentllm.execution.evidence import committed_authorization
    from judgmentllm.persistence.evidence import (
        EvidenceReceipt,
        publish_evidence_receipt,
    )
    from judgmentllm.persistence.models import SubmissionRecord
    from judgmentllm.persistence.ownership import ExecutorOwnership
    from judgmentllm.persistence.receipts import (
        AcknowledgmentReceipt,
        ResponseReceipt,
        publish_acknowledgment,
        publish_receipt,
    )
    from judgmentllm.providers.evidence import prepare_evidence

    parser = openai.OpenAIAdapter("responses", "gpt-6-luna")
    store = tmp_path / "explicit"
    off_store = tmp_path / "off"
    with _prepare(_config(tmp_path), store) as prepared:
        cold, warm = _frozen_wires(prepared)
        document = prepared.spec.model_dump()
        document["execution"]["cache_policy"] = "off"
        document["prompt"].pop("cache_breakpoints")
        off_spec = RunSpecV3.model_validate(document)
        assert off_spec.cache_policy_version == 2
        context = production_transport._qualification_context(
            off_spec, source_commit="a" * 40
        )
        with prepare_run(
            off_spec,
            store=off_store,
            run_id=_RUN_ID,
            capabilities=prepared.capabilities,
            transport_context=context,
        ) as off_prepared:
            off = _frozen_wires(off_prepared)[1]
            bodies = [json.loads(wire.payload) for wire in (cold, warm, off)]
            cold_blocks = _assert_wire(cold, bodies[0])
            warm_blocks = _assert_wire(warm, bodies[1])
            assert len(cold_blocks) == len(warm_blocks) == 3
            assert cold_blocks[:2] == warm_blocks[:2]
            assert (
                cold_blocks[2]["text"].replace(_STUDENTS[0], _STUDENTS[1])
                == (warm_blocks[2]["text"])
            )
            assert cold.payload_sha256 != warm.payload_sha256 != off.payload_sha256
            assert bodies[2]["input"] == [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": warm.rendered_text}],
                }
            ]
            assert bodies[2]["prompt_cache_options"] == {"mode": "explicit"}
            assert b"prompt_cache_breakpoint" not in off.payload
            assert (
                {k: v for k, v in bodies[0].items() if k != "input"}
                == {k: v for k, v in bodies[1].items() if k != "input"}
                == {k: v for k, v in bodies[2].items() if k != "input"}
            )
            assert (
                off.output_commitment.schema_sha256
                == warm.output_commitment.schema_sha256
            )
            assert off.transport_commitment.explicit_cache is None
            assert (
                off.transport_commitment.context_kind
                == "openai-qualification-candidate-v1"
            )

            rows = (
                (prepared, cold, 1513, 0),
                (prepared, warm, 0, 1513),
                (off_prepared, off, 0, 0),
            )
            seen: list[bytes] = []

            def respond(request: httpx2.Request) -> httpx2.Response:
                _, wire, written, read = rows[len(seen)]
                assert request.method == "POST"
                assert str(request.url) == "https://api.openai.com/v1/responses"
                assert request.content == wire.payload
                assert (
                    bytes_digest(request.content)
                    == wire.transport_commitment.payload_sha256
                )
                seen.append(request.content)
                contract = wire.output_commitment.contract
                assert isinstance(contract, RubricOutputContract)
                reply = envelope(
                    "responses",
                    json.dumps(
                        {
                            "scores": [
                                {
                                    "trait_id": trait.trait_id,
                                    "category_label": trait.levels[0].label,
                                }
                                for trait in contract.traits
                            ]
                        }
                    ),
                )
                reply["id"] = f"synthetic-cache-{len(seen)}"
                reply["service_tier"] = "default"
                if len(seen) == 3:
                    reply.pop("model")
                    reply.pop("service_tier")
                # Only the cache counts mirror the report; all other usage is invented.
                reply["usage"] = {
                    "input_tokens": 2000,
                    "output_tokens": 20,
                    "total_tokens": 2020,
                    "input_tokens_details": {
                        "cached_tokens": read,
                        "cache_write_tokens": written,
                    },
                    "output_tokens_details": {"reasoning_tokens": 5},
                }
                return httpx2.Response(200, json=reply, request=request)

            async def exercise() -> None:
                sdk, _ = openai._sdk()
                client = openai._protected_client(
                    sdk,
                    api_key="synthetic-sdk-key",
                    base_url="https://api.openai.com/v1",
                    max_retries=0,
                    http_client=httpx2.AsyncClient(
                        transport=httpx2.MockTransport(respond),
                        trust_env=False,
                        follow_redirects=False,
                    ),
                )
                try:
                    for current, wire, written, read in rows:
                        physical = wire.transport_commitment.identity
                        repo = current.repository
                        repo.create_submission(
                            SubmissionRecord(
                                run_id=_RUN_ID,
                                attempt_id=physical.attempt_id,
                                submission_id=physical.submission_id,
                                correlation_id=physical.correlation_id,
                                payload_sha256=wire.payload_sha256,
                            )
                        )
                        for state in ("claimed", "submitting"):
                            repo.transition(
                                "attempt", _RUN_ID, physical.attempt_id, state
                            )
                        repo.transition(
                            "submission", _RUN_ID, physical.submission_id, "submitting"
                        )
                        raw = await client.responses.with_raw_response.create(
                            **json.loads(wire.payload)
                        )
                        body = json.loads(raw.content)
                        response = parser._response(
                            bytes(raw.content), body, body["id"], prepared=wire
                        )
                        assert parser.parse(response).kind == "response"
                        identity = EvidenceIdentity(
                            run_id=_RUN_ID,
                            request_uid=wire.request_uid,
                            attempt_id=physical.attempt_id,
                            submission_id=physical.submission_id,
                            observation_id=f"observation-{body['id']}",
                        )
                        authorization, authorization_sha256 = committed_authorization(
                            current.store,
                            run_id=_RUN_ID,
                            manifest_sha256=current.manifest_sha256,
                            provider="openai",
                            capture="minimal",
                            adapter=parser,
                        )
                        evidence = prepare_evidence(
                            identity=identity,
                            context=UsageContext(
                                provider="openai",
                                endpoint="responses",
                                requested_model="gpt-6-luna",
                                observation_kind="response",
                            ),
                            commitment=wire.output_commitment,
                            response=response,
                            capture="minimal",
                            authorization=authorization,
                            transport_context=current.transport_context,
                        )
                        assert (
                            evidence.usage.cache_write_tokens,
                            evidence.usage.cache_read_tokens,
                        ) == (written, read)
                        assert evidence.usage.requested_model == "gpt-6-luna"
                        assert evidence.usage.reported_model == (
                            None if wire is off else "reported-fixture-model"
                        )
                        assert evidence.service_tier is not None
                        assert evidence.service_tier.reported_tier == (
                            None if wire is off else "default"
                        )
                        assert evidence.service_tier.outcome == (
                            "unknown" if wire is off else "matched"
                        )
                        assert len(wire.task_ids) == 2
                        ack = AcknowledgmentReceipt(
                            run_id=_RUN_ID,
                            attempt_id=physical.attempt_id,
                            submission_id=physical.submission_id,
                            correlation_id=physical.correlation_id,
                            payload_sha256=wire.payload_sha256,
                            remote_id=body["id"],
                            observation_key=body["id"],
                        )
                        publish_acknowledgment(current.store, ack)
                        safe = evidence.retained_response
                        assert safe is not None
                        assert evidence.disposition == "exact"
                        assert identity.observation_id is not None
                        retained = ArtifactStore.hash_only(
                            bytes_digest(safe), len(safe), "application/json"
                        )
                        receipt = ResponseReceipt(
                            run_id=_RUN_ID,
                            attempt_id=physical.attempt_id,
                            submission_id=physical.submission_id,
                            correlation_id=physical.correlation_id,
                            payload_sha256=wire.payload_sha256,
                            observation_id=identity.observation_id,
                            observation_key=body["id"],
                            kind="response",
                            raw=retained,
                            capture="minimal",
                            received_at="2026-11-20T00:00:00Z",
                        )
                        publish_receipt(current.store, receipt)
                        companion = EvidenceReceipt(
                            identity=identity,
                            correlation_id=physical.correlation_id,
                            payload_sha256=wire.payload_sha256,
                            acknowledgment_sha256=bytes_digest(canonical_bytes(ack)),
                            response_receipt_sha256=bytes_digest(
                                canonical_bytes(receipt)
                            ),
                            response_receipt=receipt,
                            observation_key=body["id"],
                            remote_id=body["id"],
                            capture="minimal",
                            authorization=authorization,
                            authorization_sha256=authorization_sha256,
                            usage=evidence.usage,
                            service_tier=evidence.service_tier,
                            order=evidence.order,
                            retained=retained,
                            original=ArtifactStore.hash_only(
                                bytes_digest(response.raw),
                                len(response.raw),
                                "application/json",
                            ),
                            response_retention=evidence.disposition,
                        )
                        publish_evidence_receipt(current.store, companion)
                        with ExecutorOwnership(repo, _RUN_ID) as owner:
                            assert owner.owner is not None
                            repo.transition(
                                "submission",
                                _RUN_ID,
                                physical.submission_id,
                                "acknowledged",
                                remote_id=body["id"],
                            )
                            repo.transition(
                                "attempt", _RUN_ID, physical.attempt_id, "acknowledged"
                            )
                            repo.register_artifact(_RUN_ID, retained)
                            repo.record_observation(receipt.observation())
                            repo.record_evidence(
                                companion, owner_token=owner.owner.token
                            )
                            repo.record_evidence(
                                companion, owner_token=owner.owner.token
                            )
                        assert (
                            len(
                                list(
                                    repo.usage_revision_history(
                                        _RUN_ID, physical.submission_id
                                    )
                                )
                            )
                            == 1
                        )
                finally:
                    await client.close()

            asyncio.run(exercise())
            assert seen == [wire.payload for _, wire, _, _ in rows]
            assert openai._resolve_credentials is _forbidden
            assert parser.actual_call_count == 0 and parser._client is None

    usage: list[ProviderUsage] = []
    for directory, count in ((store, 2), (off_store, 1)):
        with ReadOnlyRepository(directory) as reader:
            receipts = tuple(reader.iter_evidence(_RUN_ID))
            assert len(receipts) == count
            for receipt in receipts:
                assert (
                    reader.authoritative_usage(_RUN_ID, receipt.identity.submission_id)
                    == receipt.usage
                )
                usage.append(receipt.usage)
    assert [
        (u.input_tokens, u.output_tokens, u.total_tokens, u.reasoning_tokens)
        for u in usage
    ] == [(2000, 20, 2020, 5)] * 3
    assert len({u.submission_id for u in usage}) == 3
    assert (
        sum(u.cache_read_tokens for u in usage if u.cache_read_tokens is not None)
        == 1513
    )
    assert (
        sum(u.cache_write_tokens for u in usage if u.cache_write_tokens is not None)
        == 1513
    )
    assert all(u.reported_cost is None and u.estimated_cost is None for u in usage)
