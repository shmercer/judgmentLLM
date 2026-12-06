"""Offline physical dispatch checks at the private Developer Batch boundary."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import hmac
import json
import os
import shutil
import ssl
import subprocess
import sys
from base64 import b64encode
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock

import httpx2
import pytest
from batch_clock import batch_clock
from httpx2 import MockTransport, ReadError, Request, Response
from test_gemini_batch import facts
from typer.testing import CliRunner

from judgmentllm import _auth, _gemini_batch_keyring, keyring, native_batch
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchRunStatusV1,
    GeminiBatchExecutionContextV1,
)
from judgmentllm.cli import app
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.execution import gemini_batch as batch_execution
from judgmentllm.execution.batch_exports import export_batch_audit
from judgmentllm.execution.gemini_batch import GeminiBatchSession
from judgmentllm.gemini_batch_models import (
    GeminiBatchHTTPV1,
    GeminiBatchKeyringGrantV1,
    GeminiBatchKeyringItemV1,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import ArtifactIdentity, IntegrityError
from judgmentllm.persistence.native_batch import read_reference
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.providers import gemini_batch as batch_adapter
from judgmentllm.providers.gemini_batch import FIXTURE_KEY, GeminiBatchAdapter
from judgmentllm.providers.protocol import ProviderError
from judgmentllm.study.execution import CredentialBinding
from scripts.gemini_batch_fixture import (
    HOST,
    MODEL,
    OUTPUT,
    SESSION_ID,
    UPLOAD,
    Parts,
    Service,
    developer_exchange,
    write_case,
)

KEY = FIXTURE_KEY
PROJECT = "synthetic-developer-project"
LIVE_KEY = "synthetic-keyring-developer-key-12345"
KEYRING_ITEM = GeminiBatchKeyringItemV1(
    bus_id="a" * 32,
    owner=":1.123",
    path="/org/freedesktop/secrets/collection/mock/123",
    created=42,
)


def test_gemini_keyring_fetches_only_the_recorded_object_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dbus = pytest.importorskip("jeepney")
    storage = pytest.importorskip("secretstorage")
    calls: list[tuple[str, str, str]] = []
    bus_id = KEYRING_ITEM.bus_id

    def reply(message: Any, *, timeout: float) -> Any:
        assert 0 < timeout <= 10
        body: tuple[object, ...]
        fields = message.header.fields
        method = fields[dbus.HeaderFields.member]
        destination = fields[dbus.HeaderFields.destination]
        path = fields[dbus.HeaderFields.path]
        calls.append((method, destination, path))
        if method == "GetId":
            body = (bus_id,)
        elif method == "GetNameOwner":
            body = (KEYRING_ITEM.owner,)
        elif method == "SearchItems":
            assert message.body == ({"provider": "gemini"},)
            body = ([KEYRING_ITEM.path], [])
        elif method == "OpenSession":
            assert destination == KEYRING_ITEM.owner
            body = ()
        else:
            assert method == "GetSecret"
            body = ()
        return SimpleNamespace(
            body=body,
            header=SimpleNamespace(
                fields={dbus.HeaderFields.sender: destination},
                message_type=dbus.MessageType.method_return,
            ),
        )

    class Connection:
        def __init__(self, _deadline: float) -> None:
            pass

        def __enter__(self) -> Mock:
            return Mock(send_and_get_reply=reply)

        def __exit__(self, *_args: object) -> None:
            pass

    class Item:
        def __init__(self, connection: Any, path: str) -> None:
            self.connection = connection
            self.address = dbus.DBusAddress(
                path, "org.freedesktop.secrets", "org.freedesktop.Secret.Item"
            )

        def get_created(self) -> int:
            return KEYRING_ITEM.created

        def get_attributes(self) -> dict[str, str]:
            return {"provider": "gemini"}

        def get_secret(self) -> bytes:
            service = dbus.DBusAddress(
                "/org/freedesktop/secrets",
                "org.freedesktop.secrets",
                "org.freedesktop.Secret.Service",
            )
            self.connection.send_and_get_reply(
                dbus.new_method_call(
                    service,
                    "OpenSession",
                    "sv",
                    ("dh-ietf1024-sha256-aes128-cbc-pkcs7", ("ay", b"inert")),
                )
            )
            self.connection.send_and_get_reply(
                dbus.new_method_call(self.address, "GetSecret", "o", ("/mock/session",))
            )
            return b"inert-value"

    monkeypatch.setattr(_gemini_batch_keyring, "_bounded_gemini_bus", Connection)
    monkeypatch.setattr(storage, "Item", Item)
    assert _gemini_batch_keyring._gemini_batch_key(None) == (
        KEYRING_ITEM,
        "inert-value",
    )
    assert _gemini_batch_keyring._gemini_batch_key(KEYRING_ITEM) == (
        KEYRING_ITEM,
        "inert-value",
    )
    bus_id = "b" * 32
    with pytest.raises(
        _gemini_batch_keyring.GeminiBatchKeyringError, match="service differs"
    ):
        _gemini_batch_keyring._gemini_batch_key(KEYRING_ITEM)
    assert [call for call in calls if call[0] in ("SearchItems", "GetSecret")] == [
        ("SearchItems", KEYRING_ITEM.owner, "/org/freedesktop/secrets"),
        ("GetSecret", KEYRING_ITEM.owner, KEYRING_ITEM.path),
        ("GetSecret", KEYRING_ITEM.owner, KEYRING_ITEM.path),
    ]


@pytest.mark.parametrize("hello_timeout", [False, True])
def test_gemini_keyring_bus_shares_one_deadline(
    monkeypatch: pytest.MonkeyPatch, hello_timeout: bool
) -> None:
    dbus = pytest.importorskip("jeepney")
    blocking = pytest.importorskip("jeepney.io.blocking")
    now = 100.0
    deadline = now + 10
    socket_timeouts: list[float] = []
    select_timeouts: list[float] = []
    closed: set[str] = set()

    def advance() -> None:
        nonlocal now
        now += 1

    class Socket:
        response = b"OK inert\r\n"

        def __init__(self, _family: int, _kind: int) -> None:
            pass

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

        def settimeout(self, timeout: float) -> None:
            assert timeout == deadline - now and timeout > 0
            socket_timeouts.append(timeout)

        def connect(self, address: str) -> None:
            assert address == "inert-session-bus"
            advance()

        def sendall(self, data: bytes, _flags: int) -> None:
            if not data.startswith(b"\0AUTH ") and data != b"BEGIN\r\n":
                parser = dbus.Parser()
                parser.add_data(data)
                hello = parser.get_next_message()
                assert hello.header.fields[dbus.HeaderFields.member] == "Hello"
                self.response = dbus.new_method_return(hello, "s", (":1.8",)).serialise(
                    serial=1
                )
            advance()

        def recv(self, _size: int, _flags: int) -> bytes:
            advance()
            return self.response

        def close(self) -> None:
            closed.add("socket")

    class Selector:
        def register(self, _socket: Socket, _event: int) -> str:
            return "inert-socket"

        def select(self, timeout: float) -> list[tuple[str, int]]:
            nonlocal now
            assert timeout == deadline - now and timeout > 0
            select_timeouts.append(timeout)
            if hello_timeout:
                now = deadline
                return []
            return [("inert-socket", 1)]

        def close(self) -> None:
            closed.add("selector")

    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(_gemini_batch_keyring, "time", clock)
    monkeypatch.setattr(blocking, "time", clock)
    monkeypatch.setattr(
        _gemini_batch_keyring,
        "socket",
        SimpleNamespace(socket=Socket, AF_UNIX=1, SOCK_STREAM=1),
    )
    monkeypatch.setattr(dbus, "find_session_bus", lambda: "inert-session-bus")
    monkeypatch.setattr(blocking, "DefaultSelector", Selector)
    if hello_timeout:
        with (
            pytest.raises(TimeoutError),
            _gemini_batch_keyring._bounded_gemini_bus(deadline),
        ):
            pytest.fail("An expired Hello opened a connection")
    else:
        with _gemini_batch_keyring._bounded_gemini_bus(deadline) as connection:
            assert connection.unique_name == ":1.8"
            now = deadline
            with pytest.raises(TimeoutError):
                connection.send(dbus.message_bus.GetId())

    assert select_timeouts == [5]
    assert socket_timeouts == (
        [10, 9, 8, 7, 6] if hello_timeout else [10, 9, 8, 7, 6, 5]
    )
    assert closed == {"socket", "selector"}


@pytest.fixture
def developer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> tuple[native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service]:
    root = tmp_path / "store"
    count = getattr(request, "param", 2)
    assert isinstance(count, int)
    config = write_case(tmp_path, count=count)
    settings = json.loads(config.read_bytes())
    settings["generation"] = {"max_output_tokens": 64}
    config.write_bytes(canonical_bytes(settings))
    native_batch.prepare_batch(config, store=root, run_id="001", enable_remote=True)
    with ReadOnlyRepository(root) as repository:
        manifest = repository.get_manifest("001").artifact.sha256
    scope = native_batch._GeminiDeveloperBatchScope(
        source_commit="a" * 40,
        project=PROJECT,
        model=MODEL.removeprefix("models/"),
        run_id="001",
        root=root,
        manifest_sha256=manifest,
        options=BatchControlOptionsV1(),
    )
    binding = CredentialBinding(
        provider="gemini",
        account_scope=PROJECT,
        credential_source="GEMINI_API_KEY",
        credential_fingerprint_sha256=bytes_digest(
            canonical_bytes(["study-account-binding-v1", PROJECT, KEY])
        ),
        account_evidence_sha256="b" * 64,
        verified_on=datetime(2026, 1, 1, tzinfo=UTC),
        reviewed_by="synthetic-reviewer",
    )
    service = Service(tmp_path)

    async def physical(request: Request) -> Response:
        return await developer_exchange(service, KEY, request)

    def admit(context: GeminiBatchExecutionContextV1) -> GeminiBatchAdapter:
        return GeminiBatchAdapter(
            context, transport=MockTransport(physical), developer_wire=True
        )

    monkeypatch.setattr(native_batch, "_admit_gemini_fixture", admit)
    return scope, binding, service


@dataclass
class KeyringBatch:
    scope: native_batch._GeminiDeveloperBatchScope
    service: Service
    key: str = LIVE_KEY
    selections: list[GeminiBatchKeyringItemV1 | None] = field(
        default_factory=list[GeminiBatchKeyringItemV1 | None]
    )
    transports: int = 0

    @property
    def lookups(self) -> int:
        return len(self.selections)

    def approval_args(self, selector: str = "provider=gemini") -> list[str]:
        return [
            "approve-gemini-batch-submit",
            "--run",
            self.scope.run_id,
            "--store",
            str(self.scope.root),
            "--manifest-sha256",
            self.scope.manifest_sha256,
            "--credential-selector",
            selector,
        ]


@pytest.fixture
def keyring_batch(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> KeyringBatch:
    if sys.platform != "linux":
        pytest.skip("Gemini Batch keyring transport requires Linux")
    scope, _, service = developer
    scope.root.chmod(0o700)
    test = KeyringBatch(scope, service)

    def lookup(
        item: GeminiBatchKeyringItemV1 | None,
        *,
        timeout_seconds: float = 10,
    ) -> tuple[GeminiBatchKeyringItemV1, str]:
        assert timeout_seconds > 0
        assert item == (KEYRING_ITEM if test.selections else None)
        assert "GOOGLE_API_KEY" not in os.environ and "GEMINI_API_KEY" not in os.environ
        with ReadOnlyRepository(scope.root) as repository:
            assert repository.get_owner(scope.run_id) is not None
        test.selections.append(item)
        return KEYRING_ITEM, test.key

    async def physical(request: Request) -> Response:
        with ReadOnlyRepository(scope.root) as repository:
            directory = repository.run_directory(scope.run_id)
            assert (directory / "batch/gemini-keyring-grant.json").is_file()
            if request.headers.get("x-goog-upload-command") == "start":
                assert (
                    repository.connection.execute(
                        "SELECT 1 FROM batch_operations WHERE run_id=? AND kind='upload'",
                        (scope.run_id,),
                    ).fetchone()
                    is not None
                )
            if request.url.path.endswith(":batchGenerateContent"):
                assert (
                    repository.connection.execute(
                        "SELECT 1 FROM batch_operations WHERE run_id=? AND kind='create'",
                        (scope.run_id,),
                    ).fetchone()
                    is not None
                )
        if str(request.url) == UPLOAD:
            for line in request.content.splitlines():
                payload = json.loads(line)["request"]
                assert set(payload) == {"contents", "generationConfig"}
                assert payload["generationConfig"] == {
                    "candidateCount": 1,
                    "maxOutputTokens": 64,
                }
        return await developer_exchange(service, LIVE_KEY, request)

    def transport(
        *, retries: int, trust_env: bool, verify: ssl.SSLContext
    ) -> MockTransport:
        assert retries == 0 and not trust_env
        assert verify.check_hostname and verify.verify_mode == ssl.CERT_REQUIRED
        assert (
            verify.keylog_filename is None and verify.cert_store_stats()["x509_ca"] > 0
        )
        test.transports += 1
        return MockTransport(physical)

    monkeypatch.setattr(_gemini_batch_keyring, "_gemini_batch_key", lookup)
    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", transport)
    return test


@pytest.mark.parametrize(
    "platform",
    [
        pytest.param(
            "linux",
            marks=pytest.mark.skipif(
                sys.platform != "linux", reason="requires real Linux store permissions"
            ),
        ),
        "win32",
        "darwin",
    ],
)
def test_keyring_first_use_without_approval_or_platform_fails_before_lookup(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    platform: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope, _, service = developer
    scope.root.chmod(0o700)

    def forbidden(_item: GeminiBatchKeyringItemV1 | None) -> None:
        pytest.fail("Unapproved or unsupported Gemini Batch reached key lookup")

    monkeypatch.setattr(_gemini_batch_keyring, "_gemini_batch_key", forbidden)
    monkeypatch.setattr(batch_execution, "sys", SimpleNamespace(platform=platform))
    with pytest.raises(
        LifecycleError,
        match="key-safe runner" if platform == "linux" else "requires Linux",
    ):
        native_batch.submit_batch(
            scope.run_id, store=scope.root, gemini_keyring_seal=scope.manifest_sha256
        )
    assert service.calls() == [] and not facts(scope.root, "gemini-carrier")


@pytest.mark.parametrize("submitted", [False, True])
def test_keyring_rejects_a_replaced_grant_and_matching_object(
    keyring_batch: KeyringBatch,
    submitted: bool,
) -> None:
    test = keyring_batch
    scope = test.scope
    args = native_batch.BatchContinuationV1(
        store=scope.root, gemini_keyring_seal=scope.manifest_sha256
    )
    assert keyring.main(test.approval_args()) == 0
    if submitted:
        assert native_batch.submit_batch(scope.run_id, **args).batch.accepted_jobs == 1
    with ReadOnlyRepository(scope.root) as repository:
        ref = "batch/gemini-keyring-grant.json"
        grant = read_reference(repository, scope.run_id, ref, GeminiBatchKeyringGrantV1)
        assert grant is not None
        store = ArtifactStore(repository.run_directory(scope.run_id), create=False)
        (anchor,) = facts(scope.root, "gemini-carrier")
        assert anchor["grant_sha256"] == bytes_digest(canonical_bytes(grant))
        test.key = "synthetic-substituted-keyring-key-24680"
        mac = hmac.digest(
            test.key.encode("ascii"),
            canonical_bytes([grant.scope_sha256, grant.nonce]),
            "sha256",
        ).hex()
        substitute = grant.model_copy(update={"key_mac": mac})
        store.reference_path(ref).unlink()
        store.publish_reference(
            store.put(canonical_bytes(substitute), "application/json"), ref
        )
        assert (
            read_reference(repository, scope.run_id, ref, GeminiBatchKeyringGrantV1)
            == substitute
        )
    assert facts(scope.root, "gemini-carrier") == [anchor]
    with pytest.raises(LifecycleError, match="differs from the original carrier"):
        if submitted:
            native_batch.resume_batch(scope.run_id, **args)
        else:
            native_batch.submit_batch(scope.run_id, **args)
    assert test.lookups == 1 + submitted and test.transports == submitted
    assert test.service.calls() == (
        ["start", "finalize", "input", "create"] if submitted else []
    )


def test_keyring_approval_is_local_and_pins_the_selected_key(
    keyring_batch: KeyringBatch, capsys: pytest.CaptureFixture[str]
) -> None:
    test = keyring_batch
    scope = test.scope
    args = native_batch.BatchContinuationV1(
        store=scope.root, gemini_keyring_seal=scope.manifest_sha256
    )
    inspected = CliRunner().invoke(
        app,
        [
            "batch",
            "status",
            "--run",
            scope.run_id,
            "--store",
            str(scope.root),
            "--json",
        ],
    )
    assert inspected.exit_code == 0, inspected.output
    manifest = Path(json.loads(inspected.stdout)["artifacts"]["manifest"])
    assert bytes_digest(manifest.read_bytes()) == scope.manifest_sha256
    rejected = CliRunner().invoke(
        app,
        [
            "batch",
            "approve-gemini-submit",
            *test.approval_args("provider=vertex")[1:],
            "--json",
        ],
    )
    assert rejected.exit_code == 2
    assert json.loads(rejected.stdout)["error"]["category"] == "validation"
    assert "requires provider=gemini" in rejected.stderr
    assert "provider=vertex" not in rejected.output
    assert test.lookups == test.transports == 0
    approved = CliRunner().invoke(
        app, ["batch", "approve-gemini-submit", *test.approval_args()[1:], "--json"]
    )
    assert approved.exit_code == 0, approved.output
    assert json.loads(approved.stdout) == {
        "schema_version": 1,
        "command": "batch approve-gemini-submit",
        "status": "ok",
        "run_id": scope.run_id,
        "run_status": None,
        "artifacts": {},
        "data": {"approved": True},
        "error": None,
    }
    assert approved.stderr == ""
    assert not test.service.calls() and not facts(scope.root, "gemini-http:")
    with ReadOnlyRepository(scope.root) as repository:
        assert (
            repository.connection.execute("SELECT 1 FROM batch_operations").fetchone()
            is None
        )
    assert native_batch.resume_batch(scope.run_id, **args).batch.accepted_jobs == 0
    assert test.lookups == 1 and test.transports == 0
    test.key = "synthetic-replacement-keyring-key-54321"
    with pytest.raises(LifecycleError, match="differs from the original grant"):
        native_batch.submit_batch(scope.run_id, **args)
    assert keyring.main(test.approval_args()) == 2
    rejected_message = capsys.readouterr().err
    assert (
        "no prior grant or operation" in rejected_message
        and test.key not in rejected_message
    )
    assert test.lookups == 2 and test.transports == 0 and not test.service.calls()
    test.key = LIVE_KEY
    assert native_batch.submit_batch(scope.run_id, **args).batch.accepted_jobs == 1
    assert test.service.calls() == ["start", "finalize", "input", "create"]


@pytest.mark.parametrize("interrupted", [True, False])
def test_keyring_grant_without_carrier_cannot_authorize_submit(
    keyring_batch: KeyringBatch, monkeypatch: pytest.MonkeyPatch, interrupted: bool
) -> None:
    test = keyring_batch
    scope = test.scope

    def interrupt(
        _session: GeminiBatchSession, entity: str, _record: EvidenceModel
    ) -> str:
        assert entity == "gemini-carrier"
        if interrupted:
            raise OSError("synthetic interruption before carrier commitment")
        return "a" * 64

    with monkeypatch.context() as patch:
        patch.setattr(GeminiBatchSession, "_fact", interrupt)
        assert keyring.main(test.approval_args()) == 2
    with ReadOnlyRepository(scope.root) as repository:
        grant = read_reference(
            repository,
            scope.run_id,
            "batch/gemini-keyring-grant.json",
            GeminiBatchKeyringGrantV1,
        )
        assert grant is not None
    assert not facts(scope.root, "gemini-carrier")
    assert keyring.main(test.approval_args()) == 2
    with pytest.raises(LifecycleError, match="original approval"):
        native_batch.submit_batch(
            scope.run_id, store=scope.root, gemini_keyring_seal=scope.manifest_sha256
        )
    assert test.lookups == 1 and test.transports == 0 and not test.service.calls()


def test_keyring_approval_success_uses_the_owned_commit(
    keyring_batch: KeyringBatch,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = GeminiBatchSession._fact

    def commit(session: GeminiBatchSession, entity: str, record: EvidenceModel) -> str:
        assert entity == "gemini-carrier"
        digest = original(session, entity, record)
        session.io.closed = True
        return digest

    def unrelated_status(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Approval consulted a Batch status projection")

    monkeypatch.setattr(GeminiBatchSession, "_fact", commit)
    monkeypatch.setattr(native_batch, "get_batch_status", unrelated_status)
    assert keyring.main(keyring_batch.approval_args()) == 0
    assert capsys.readouterr().out == "Gemini Batch submit approved.\n"
    assert facts(keyring_batch.scope.root, "gemini-carrier")
    assert keyring_batch.transports == 0


def test_keyring_approval_cancellation_does_not_stop_the_run(
    keyring_batch: KeyringBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    test = keyring_batch
    original = GeminiBatchSession.open_sources

    def cancel(session: GeminiBatchSession, spec: object, frozen: bool) -> None:
        assert spec is None
        original(session, None, frozen)
        task = asyncio.current_task()
        assert task is not None
        task.cancel()

    with monkeypatch.context() as patch:
        patch.setattr(GeminiBatchSession, "open_sources", cancel)
        with pytest.raises(asyncio.CancelledError):
            keyring.main(test.approval_args())
    with ReadOnlyRepository(test.scope.root) as repository:
        assert (
            repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE kind IN ('stop','remote_stop')"
            ).fetchone()
            is None
        )
        assert repository.get_owner(test.scope.run_id) is None
    assert not facts(test.scope.root, "gemini-carrier") and test.lookups == 0
    assert keyring.main(test.approval_args()) == 0


@pytest.mark.parametrize("fault", ["missing-sdk", "http-version"])
def test_keyring_submit_runtime_error_preserves_approval(
    keyring_batch: KeyringBatch, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    test = keyring_batch
    scope = test.scope
    assert keyring.main(test.approval_args()) == 0
    with ReadOnlyRepository(scope.root) as repository:
        grant = (
            repository.run_directory(scope.run_id) / "batch/gemini-keyring-grant.json"
        )
    original = grant.read_bytes()
    carrier = facts(scope.root, "gemini-carrier")
    command = [
        "batch",
        "submit",
        "--run",
        scope.run_id,
        "--store",
        str(scope.root),
        "--gemini-keyring-seal",
        scope.manifest_sha256,
        "--json",
    ]

    def missing_sdk() -> None:
        raise ProviderError("synthetic private runtime detail")

    installed_version = batch_adapter.version

    def incompatible_http_version(name: str) -> str:
        return "0.0.0" if name == "httpx2" else installed_version(name)

    with monkeypatch.context() as patch:
        if fault == "missing-sdk":
            patch.setattr(batch_adapter, "_sdk", missing_sdk)
        else:
            patch.setattr(batch_adapter, "version", incompatible_http_version)
        denied = CliRunner().invoke(app, command)
    assert denied.exit_code == 2, denied.output
    error = json.loads(denied.stdout)["error"]
    assert error["category"] == "unsupported_capability" and not error["retryable"]
    assert "gemini-batch-keyring extra" in error["message"]
    for marker in (LIVE_KEY, KEYRING_ITEM.path, "synthetic private runtime detail"):
        assert marker not in denied.output
    assert not test.service.calls() and test.transports == 0
    assert (
        grant.read_bytes() == original
        and facts(scope.root, "gemini-carrier") == carrier
    )
    with ReadOnlyRepository(scope.root) as repository:
        assert (
            repository.connection.execute("SELECT 1 FROM batch_operations").fetchone()
            is None
        )
    status = native_batch.get_batch_status(scope.run_id, store=scope.root)
    assert status.batch.unresolved_operations == status.batch.accepted_jobs == 0

    submitted = CliRunner().invoke(app, command)
    assert submitted.exit_code == 0, submitted.output
    assert test.service.calls() == ["start", "finalize", "input", "create"]
    assert (
        grant.read_bytes() == original
        and facts(scope.root, "gemini-carrier") == carrier
    )


@pytest.mark.parametrize("cut", ["intent", "upload-receipt", "create-receipt"])
def test_keyring_submit_consumes_approval_and_recovers_only_original_job(
    keyring_batch: KeyringBatch, cut: str
) -> None:
    test = keyring_batch
    scope = test.scope
    assert keyring.main(test.approval_args()) == 0
    accepted = cut == "create-receipt"

    def interrupt(stage: str, _identity: str) -> None:
        if (
            cut == "intent"
            and stage == "after_batch_intent"
            or stage == "after_batch_operation_receipt"
            and test.service.calls()[-1] == ("create" if accepted else "finalize")
        ):
            raise OSError("synthetic interruption after durable intent or receipt")

    args = native_batch.BatchContinuationV1(
        store=scope.root, gemini_keyring_seal=scope.manifest_sha256
    )
    first = native_batch.submit_batch(
        scope.run_id,
        store=scope.root,
        gemini_keyring_seal=scope.manifest_sha256,
        _fault=interrupt,
    )
    assert first.outcome == "partial" and first.batch.accepted_jobs == 0
    calls = test.service.calls()
    assert (
        calls
        == {
            "intent": [],
            "upload-receipt": ["start", "finalize"],
            "create-receipt": ["start", "finalize", "input", "create"],
        }[cut]
    )
    assert keyring.main(test.approval_args()) == 2
    assert (
        native_batch.resume_batch(scope.run_id, **args).batch.accepted_jobs == accepted
    )
    assert (
        native_batch.submit_batch(scope.run_id, **args).batch.accepted_jobs == accepted
    )
    recovered_calls = test.service.calls()
    assert recovered_calls[: len(calls)] == calls
    reads = recovered_calls[len(calls) :]
    if accepted:
        assert reads[0] == "job" and set(reads) <= {"job", "file", "media"}
    else:
        assert reads == []
    assert test.lookups == 2 + accepted


def test_keyring_media_withholds_echoes_and_audits_safe_sibling_without_a_key(
    keyring_batch: KeyringBatch,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    test = keyring_batch
    scope, service = test.scope, test.service
    args = native_batch.BatchContinuationV1(
        store=scope.root, gemini_keyring_seal=scope.manifest_sha256
    )
    poisoned_file = tmp_path / "poisoned-root.pem"
    poisoned_file.write_text("synthetic invalid certificate", encoding="ascii")
    poisoned_dir = tmp_path / "missing-cert-dir"
    keylog = tmp_path / "ambient-tls.keys"
    monkeypatch.setenv("SSL_CERT_FILE", str(poisoned_file))
    monkeypatch.setenv("SSL_CERT_DIR", str(poisoned_dir))
    monkeypatch.setenv("SSLKEYLOGFILE", str(keylog))
    initialize = GeminiBatchAdapter._initialize

    def check_sdk_tls(adapter: GeminiBatchAdapter) -> None:
        initialize(adapter)
        tls = adapter._client._api_client._websocket_ssl_ctx["ssl"]
        assert isinstance(tls, ssl.SSLContext)
        assert tls.keylog_filename is None
        assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
        assert tls.cert_store_stats()["x509_ca"] > 0

    monkeypatch.setattr(GeminiBatchAdapter, "_initialize", check_sdk_tls)
    assert keyring.main(test.approval_args()) == 0
    assert native_batch.submit_batch(scope.run_id, **args).batch.accepted_jobs == 1
    service.scenario = "success"
    good, bad = [json.loads(line) for line in service.results().splitlines()]
    good["response"]["modelVersion"] = FIXTURE_KEY

    def media(detail: str) -> bytes:
        bad["response"]["modelVersion"] = detail
        return canonical_bytes(bad) + b"\n" + canonical_bytes(good) + b"\n"

    transfers = (media(LIVE_KEY), media("%73" + LIVE_KEY[1:]))

    def metadata(stage: str, _raw: bytes) -> Response | None:
        if stage != "file":
            return None
        assert service.raw_result is not None
        checksum = b64encode(bytes.fromhex(bytes_digest(service.raw_result))).decode(
            "ascii"
        )
        return Response(
            200,
            stream=Parts(
                canonical_bytes(
                    {"name": OUTPUT, "source": "GENERATED", "sha256Hash": checksum}
                )
            ),
        )

    def interrupt(stage: str, _identity: str) -> None:
        if stage == "after_gemini_batch_eof":
            raise OSError("synthetic interruption before member persistence")

    service.override = metadata
    service.raw_result = transfers[0]
    assert (
        native_batch.resume_batch(
            scope.run_id,
            store=scope.root,
            gemini_keyring_seal=scope.manifest_sha256,
            _fault=interrupt,
        ).outcome
        == "partial"
    )
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"]["withheld_rows"] == 1
    assert proof["scan"]["invalid_keys"] == [bad["key"]]
    assert proof["scan"]["provider_checksum_verified"] is True
    assert "local_sha256" not in proof["scan"]
    assert [row["key"] for row in proof["rows"]] == [good["key"]]
    service.raw_result = transfers[1]
    result = native_batch.resume_batch(scope.run_id, **args)
    assert result.outcome == "partial" and result.collection is not None
    assert "row_withheld" in result.collection.codes and facts(
        scope.root, "gemini-eof:"
    ) == [proof]
    assert service.calls().count("media") == 2 and service.calls().count("create") == 1
    with ReadOnlyRepository(scope.root) as repository:
        assert [row.status for row in repository.iter_results(scope.run_id)] == [
            "complete",
            "complete",
        ]

    def no_lookup(_provider: str) -> str:
        pytest.fail("Offline audit reached the keyring")

    monkeypatch.setattr(keyring, "_lookup", no_lookup)
    audit = native_batch.export_batch_provenance(scope.run_id, store=scope.root)
    assert (
        native_batch.export_batch_provenance(
            scope.run_id, store=scope.root, bundle_id=audit.manifest.bundle_id
        )
        == audit
    )
    store = ArtifactStore(Path(audit.manifest_path).parents[2], create=False)
    unreviewed = good | {
        "response": good["response"] | {"debug": "synthetic unapproved metadata"}
    }
    identity = store.put(canonical_bytes(unreviewed), "application/json")
    with pytest.raises(IntegrityError, match="retained member digest differs"):
        batch_execution.read_retained_member(
            store, identity, good["key"], fixture=False
        )
    forbidden = {LIVE_KEY.encode(), ("%73" + LIVE_KEY[1:]).encode()}
    for transfer in transfers:
        for content in (transfer, transfer.splitlines()[0]):
            digest = bytes_digest(content)
            forbidden.update((digest.encode(), b64encode(bytes.fromhex(digest))))
    for path in scope.root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert all(
                value not in content and value not in path.name.encode()
                for value in forbidden
            )
    assert os.environ["SSL_CERT_FILE"] == str(poisoned_file) and os.environ[
        "SSL_CERT_DIR"
    ] == str(poisoned_dir)
    assert os.environ["SSLKEYLOGFILE"] == str(keylog) and not keylog.exists()


def first_gemini_poll_pending(service: Service) -> None:
    def pending(stage: str, raw: bytes) -> Response | None:
        if stage == "job" and service.calls().count("job") == 1:
            fields = json.loads(raw)
            fields["done"] = False
            del fields["response"]
            fields["metadata"]["state"] = "BATCH_STATE_RUNNING"
            del fields["metadata"]["output"]
            return Response(200, stream=Parts(canonical_bytes(fields)))
        return None

    service.override = pending


def test_extended_keyring_wait_rechecks_the_original_gemini_grant(
    keyring_batch: KeyringBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    test = keyring_batch
    scope, service = test.scope, test.service
    service.scenario = "success"
    assert keyring.main(test.approval_args()) == 0
    arguments = native_batch.BatchContinuationV1(
        store=scope.root, gemini_keyring_seal=scope.manifest_sha256
    )

    first_gemini_poll_pending(service)
    assert native_batch.submit_batch(scope.run_id, **arguments).outcome == "ok"

    async def wait() -> BatchRunStatusV1:
        with batch_clock(monkeypatch) as clock:

            async def idle(seconds: float) -> None:
                assert seconds == 30
                clock.advance(seconds)

            monkeypatch.setattr(native_batch, "sleep", idle)
            return await native_batch.acollect_batch(
                scope.run_id, wait=True, wait_seconds=120, **arguments
            )

    collected = asyncio.run(wait())
    assert collected.outcome == "ok" and not collected.batch.recovery_required
    assert service.calls().count("create") == 1
    assert test.selections == [None, KEYRING_ITEM, KEYRING_ITEM, KEYRING_ITEM]


@pytest.mark.parametrize("overall", [37, 60])
def test_extended_keyring_lookup_uses_remaining_budget(
    keyring_batch: KeyringBatch,
    monkeypatch: pytest.MonkeyPatch,
    overall: int,
) -> None:
    test = keyring_batch
    scope, service = test.scope, test.service
    service.scenario = "success"
    first_gemini_poll_pending(service)
    assert keyring.main(test.approval_args()) == 0
    arguments = native_batch.BatchContinuationV1(
        store=scope.root, gemini_keyring_seal=scope.manifest_sha256
    )
    assert native_batch.submit_batch(scope.run_id, **arguments).outcome == "ok"
    original_lookup = _gemini_batch_keyring._gemini_batch_key
    offered: list[float] = []
    before = service.calls()

    async def wait() -> BatchRunStatusV1:
        # The first pass crosses a floating-point precision boundary.
        with batch_clock(monkeypatch, origin=1_020.0000000000001) as clock:
            second_pass = clock.start + 35
            deadline = min(clock.start + overall, second_pass + 5)

            def lookup(
                item: GeminiBatchKeyringItemV1 | None, *, timeout_seconds: float
            ):
                offered.append(timeout_seconds)
                if len(offered) == 2:
                    clock.advance(timeout_seconds)
                    raise _gemini_batch_keyring.GeminiBatchKeyringError(
                        "synthetic lookup exhausted the offered time"
                    )
                return original_lookup(item, timeout_seconds=timeout_seconds)

            async def idle(seconds: float) -> None:
                assert seconds == 35
                clock.advance(seconds)

            monkeypatch.setattr(_gemini_batch_keyring, "_gemini_batch_key", lookup)
            monkeypatch.setattr(native_batch, "sleep", idle)
            result = await native_batch.acollect_batch(
                scope.run_id,
                store=scope.root,
                gemini_keyring_seal=scope.manifest_sha256,
                wait=True,
                wait_seconds=overall,
                options=BatchControlOptionsV1(
                    deadline_seconds=5, poll_interval_seconds=35
                ),
            )
            assert offered == [
                (clock.start + 5) - clock.start,
                deadline - second_pass,
            ]
            assert clock.time() == deadline
            return result

    result = asyncio.run(wait())
    assert result.outcome == "partial" and result.batch.missing_members == 2
    assert service.calls() == [*before, "job"]
    with ReadOnlyRepository(scope.root) as repo:
        assert repo.get_owner(scope.run_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [True, False])
async def test_extended_gemini_idles_only_for_an_actionable_source(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
    missing: bool,
) -> None:
    scope, _, service = developer
    assert (await invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    service.scenario = "success"
    if missing:
        service.raw_result = service.results().splitlines(keepends=True)[0]
    sleeps: list[float] = []
    with batch_clock(monkeypatch) as clock:

        async def idle(seconds: float) -> None:
            sleeps.append(seconds)
            assert len(sleeps) == 1 and not missing
            clock.advance(seconds)

        monkeypatch.setattr(native_batch, "sleep", idle)
        result = await native_batch.acollect_batch(
            scope.run_id,
            store=scope.root,
            wait=True,
            wait_seconds=100,
            options=BatchControlOptionsV1(max_result_rows=1, poll_interval_seconds=35),
        )
    assert result.outcome == ("partial" if missing else "ok")
    assert result.batch.missing_members == int(missing)
    assert sleeps == ([] if missing else [35])
    assert service.calls().count("media") == (1 if missing else 2)


@pytest.mark.parametrize(
    "scenario", ["success", "mixed", pytest.param("r", marks=pytest.mark.r_interop)]
)
def test_owned_keyring_batch_submit_and_collect(
    keyring_batch: KeyringBatch, scenario: str
) -> None:
    test = keyring_batch
    scope, service = test.scope, test.service
    service.scenario = "mixed" if scenario == "mixed" else "success"
    service.override = omit_media_metadata
    command = [
        "--run",
        scope.run_id,
        "--store",
        str(scope.root),
        "--gemini-keyring-seal",
        scope.manifest_sha256,
        "--json",
    ]
    assert keyring.main(test.approval_args()) == 0
    submitted = CliRunner().invoke(app, ["batch", "submit", *command])
    assert submitted.exit_code == 0, submitted.output
    collected = CliRunner().invoke(app, ["batch", "collect", "--wait", *command])
    assert collected.exit_code == (3 if scenario == "mixed" else 0), collected.output
    assert service.calls() == [
        "start",
        "finalize",
        "input",
        "create",
        "job",
        "job",
        "file",
        "media",
        "file",
        "job",
    ]
    assert test.lookups == 3 and test.transports == 2
    (carrier,) = facts(scope.root, "gemini-carrier")
    assert (
        carrier["route"] == "developer_live" and carrier["carrier"] == "local_keyring"
    )
    with ReadOnlyRepository(scope.root) as repository:
        (create,) = repository.connection.execute(
            "SELECT record_json FROM batch_facts WHERE run_id=? AND kind='operation' AND json_extract(record_json,'$.record_type')='gemini_batch_create_v1'",
            (scope.run_id,),
        ).fetchone()
        assert json.loads(create)["carrier_sha256"] == bytes_digest(
            canonical_bytes(carrier)
        )
        assert sorted(row.status for row in repository.iter_results(scope.run_id)) == (
            ["complete"] * 2 + ["errored"] * 2
            if scenario == "mixed"
            else ["complete"] * 4
        )
    audit = native_batch.export_batch_provenance(scope.run_id, store=scope.root)
    assert (
        native_batch.export_batch_provenance(
            scope.run_id, store=scope.root, bundle_id=audit.manifest.bundle_id
        )
        == audit
    )
    for path in scope.root.rglob("*"):
        if path.is_file():
            assert LIVE_KEY.encode() not in path.read_bytes()
    run_directory = Path(audit.manifest_path).parents[2]
    for file in audit.manifest.files:
        assert file.artifact.relative_path is not None
        retained = (run_directory / file.artifact.relative_path).read_bytes()
        assert b"key_mac" not in retained and KEYRING_ITEM.path.encode() not in retained
    if scenario == "r":
        rscript = shutil.which("Rscript")
        assert rscript is not None
        checked = subprocess.run(
            [
                rscript,
                "--vanilla",
                "-e",
                """
          path <- commandArgs(TRUE)[[1L]]
          bundle <- jsonlite::fromJSON(path, simplifyVector=FALSE)
          controls <- Filter(function(x) x$name == 'controls.jsonl', bundle$files)[[1L]]
          rows <- lapply(readLines(file.path(dirname(dirname(dirname(path))),
            controls$artifact$relative_path)), jsonlite::fromJSON, simplifyVector=FALSE)
          carrier <- Filter(function(x) x$entity_id == 'gemini-carrier', rows)[[1L]]$record
          stopifnot(carrier$run_id == '001', carrier$route == 'developer_live',
            carrier$carrier == 'local_keyring', is.null(carrier$key_mac))
        """,
                audit.manifest_path,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert checked.returncode == 0, checked.stderr


def test_keyring_batch_rejects_unscoped_or_substituted_authority(
    keyring_batch: KeyringBatch,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    test = keyring_batch
    scope = test.scope
    args = native_batch.BatchContinuationV1(
        store=scope.root, gemini_keyring_seal=scope.manifest_sha256
    )
    invalid_approval = test.approval_args()
    invalid_approval[invalid_approval.index("--manifest-sha256") + 1] = "0" * 64
    assert keyring.main(invalid_approval) == 2
    assert "exact V16 seal" in capsys.readouterr().err
    with pytest.raises(LifecycleError, match="exact V16 seal"):
        native_batch.submit_batch(
            scope.run_id, store=scope.root, gemini_keyring_seal="0" * 64
        )
    with pytest.raises(SystemExit) as rejected:
        keyring.main(
            [
                "--provider",
                "gemini",
                "--",
                "batch",
                "submit",
                f"--gemini-keyring-seal={scope.manifest_sha256}",
            ]
        )
    assert rejected.value.code == 2
    with (
        Repository(scope.root) as repository,
        ExecutorOwnership(repository, scope.run_id),
    ):
        assert keyring.main(test.approval_args()) == 2
        assert "ownership" in capsys.readouterr().err
        with pytest.raises(LifecycleError, match="ownership"):
            native_batch.submit_batch(scope.run_id, **args)
    with monkeypatch.context() as patch:
        patch.setenv("GOOGLE_API_KEY", "synthetic-ambient-key")
        assert keyring.main(test.approval_args()) == 2
        assert "no ambient Gemini key" in capsys.readouterr().err
        with pytest.raises(LifecycleError, match="no ambient Gemini key"):
            native_batch.submit_batch(scope.run_id, **args)
    scope.root.chmod(0o755)
    assert keyring.main(test.approval_args()) == 2
    assert "owner-only store" in capsys.readouterr().err
    with pytest.raises(LifecycleError, match="owner-only store"):
        native_batch.submit_batch(scope.run_id, **args)
    scope.root.chmod(0o700)
    assert test.lookups == test.transports == 0
    assert keyring.main(test.approval_args()) == 0
    assert native_batch.submit_batch(scope.run_id, **args).batch.accepted_jobs == 1

    copied = shutil.copytree(scope.root, scope.root.with_name("copied-store"))
    with pytest.raises(LifecycleError, match="differs from the owned scope"):
        native_batch.resume_batch(
            scope.run_id, store=copied, gemini_keyring_seal=scope.manifest_sha256
        )
    assert test.lookups == 2 and test.transports == 1
    test.key = "synthetic-replacement-keyring-key-54321"
    with pytest.raises(LifecycleError, match="differs from the original grant"):
        native_batch.resume_batch(scope.run_id, **args)
    assert test.lookups == 3 and test.transports == 1
    test.key = LIVE_KEY
    with ReadOnlyRepository(scope.root) as repository:
        (operation,) = repository.connection.execute(
            "SELECT instance_id FROM batch_operations WHERE run_id=? AND kind='create'",
            (scope.run_id,),
        ).fetchone()
        receipt = repository.run_directory(
            scope.run_id
        ) / GeminiBatchSession.receipt_reference(operation)
    receipt.unlink()
    with pytest.raises(LifecycleError, match="original named create receipt"):
        native_batch.resume_batch(scope.run_id, **args)
    assert test.lookups == 3 and test.transports == 1
    assert test.service.calls() == ["start", "finalize", "input", "create"]


def test_keyring_batch_checks_the_sealed_source_before_lookup(
    keyring_batch: KeyringBatch,
) -> None:
    test = keyring_batch
    scope = test.scope
    source = test.service.directory / "responses.jsonl"
    source.write_bytes(source.read_bytes() + b"\n")
    assert keyring.main(test.approval_args()) == 2
    with pytest.raises(LifecycleError, match="integrity"):
        native_batch.submit_batch(
            scope.run_id, store=scope.root, gemini_keyring_seal=scope.manifest_sha256
        )
    assert test.lookups == test.transports == 0 and test.service.calls() == []


def test_keyring_batch_will_not_recreate_an_ambiguous_job(
    keyring_batch: KeyringBatch,
) -> None:
    test = keyring_batch
    scope, service = test.scope, test.service

    def disconnect(stage: str, _raw: bytes) -> None:
        if stage == "create":
            raise ReadError("synthetic lost acknowledgment")

    service.override = disconnect
    args = native_batch.BatchContinuationV1(
        store=scope.root, gemini_keyring_seal=scope.manifest_sha256
    )
    assert keyring.main(test.approval_args()) == 0
    first = native_batch.submit_batch(scope.run_id, **args)
    assert first.outcome == "partial" and first.batch.unresolved_operations == 1
    assert native_batch.submit_batch(scope.run_id, **args).outcome == "partial"
    assert native_batch.resume_batch(scope.run_id, **args).outcome == "partial"
    assert test.lookups == 2 and test.transports == 1
    assert service.calls() == ["start", "finalize", "input", "create"]


async def invoke_fixture(
    action: Literal["submit", "resume"],
    scope: native_batch._GeminiDeveloperBatchScope,
) -> BatchRunStatusV1:
    return await native_batch._control(
        action, scope.run_id, store=scope.root, options=scope.options
    )


def omit_media_metadata(stage: str, raw: bytes) -> Response | None:
    if stage != "file":
        return None
    fields = json.loads(raw)
    return Response(
        200,
        stream=Parts(
            canonical_bytes({"name": fields["name"], "source": fields["source"]})
        ),
    )


def test_developer_guard_rejects_mismatched_scope_before_credentials_or_write(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope, binding, service = developer

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("scope rejection reached credentials or a writer")

    # Publish a synthetic acceptance first, so resume really has a job.
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    calls = service.calls()
    replacement = binding.model_copy(
        update={
            "credential_fingerprint_sha256": bytes_digest(
                canonical_bytes(
                    ["study-account-binding-v1", PROJECT, "synthetic-replacement-key"]
                )
            )
        }
    )
    monkeypatch.setattr(_auth, "_resolve_credentials", forbidden)
    monkeypatch.setattr(_auth, "_inspect_credentials", forbidden)
    monkeypatch.setattr(Repository, "__init__", forbidden)
    cases: tuple[
        tuple[
            Literal["submit", "resume"],
            native_batch._GeminiDeveloperBatchScope,
            CredentialBinding,
        ],
        ...,
    ] = (
        ("submit", replace(scope, project="different-project"), binding),
        ("submit", scope, binding),
        ("resume", scope, binding),
        ("resume", scope, replacement),
    )
    for action, candidate, claim in cases:
        with pytest.raises(
            LifecycleError, match="requires a trusted Batch credential binding"
        ):
            asyncio.run(
                native_batch._control_gemini_developer(action, candidate, claim)
            )
    assert service.calls() == calls


@pytest.mark.parametrize(
    "r_check", [False, pytest.param(True, marks=pytest.mark.r_interop)]
)
def test_developer_acceptance_survives_wait_timeout_and_collects_without_size_or_digest(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
    r_check: bool,
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1

    async def timed_wait() -> BatchRunStatusV1:
        with batch_clock(monkeypatch) as clock:

            def expire(stage: str, _raw: bytes) -> None:
                assert stage == "job"
                clock.advance(scope.options.deadline_seconds)

            service.override = expire
            return await invoke_fixture("resume", scope)

    timed = asyncio.run(timed_wait())
    assert timed.outcome == "partial" and timed.batch.accepted_jobs == 1
    service.scenario = "success"
    service.override = omit_media_metadata
    resumed = asyncio.run(invoke_fixture("resume", scope))
    assert resumed.outcome == "ok" and resumed.batch.accepted_jobs == 1
    assert resumed.collection is not None
    assert resumed.collection.codes == ("file_digest_omitted", "file_size_omitted")
    assert service.calls() == [
        "start",
        "finalize",
        "input",
        "create",
        "job",
        "job",
        "job",
        "file",
        "media",
        "file",
        "job",
    ]
    (proof,) = facts(scope.root, "gemini-eof:")
    assert (
        proof["binding"]["size"] is None and "provider_sha256" not in proof["binding"]
    )
    assert proof["scan"]["local_sha256"] == bytes_digest(service.results())
    with ReadOnlyRepository(scope.root) as repository:
        assert len(list(repository.iter_results(scope.run_id))) == 4
    cut = native_batch.export_batch_provenance(scope.run_id, store=scope.root)
    (carrier,) = facts(scope.root, "gemini-carrier")
    assert (carrier["carrier"], carrier["route"], carrier["manifest_sha256"]) == (
        "synthetic_fixture",
        "developer_wire_fixture",
        scope.manifest_sha256,
    )
    assert {row["carrier_sha256"] for row in facts(scope.root, "gemini-http:")} == {
        bytes_digest(canonical_bytes(carrier))
    }
    assert (
        native_batch.export_batch_provenance(
            scope.run_id, store=scope.root, bundle_id=cut.manifest.bundle_id
        )
        == cut
    )
    if r_check:
        rscript = shutil.which("Rscript")
        assert rscript is not None
        checked = subprocess.run(
            [
                rscript,
                "--vanilla",
                "-e",
                """
            path <- commandArgs(TRUE)[[1L]]
            bundle <- jsonlite::fromJSON(path, simplifyVector=FALSE)
            info <- Filter(function(x) x$name == 'controls.jsonl', bundle$files)[[1L]]
            rows <- lapply(readLines(file.path(dirname(dirname(dirname(path))),
                info$artifact$relative_path)), jsonlite::fromJSON, simplifyVector=FALSE)
            eof <- Filter(function(x) startsWith(x$entity_id, 'gemini-eof:'), rows)[[1L]]$record
            stopifnot(is.null(eof$binding$size), is.null(eof$binding$provider_sha256),
                      grepl('^[0-9a-f]{64}$', eof$scan$local_sha256),
                      eof$scan$byte_length > 0, length(eof$rows) == 2L)
            """,
                cut.manifest_path,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert checked.returncode == 0, checked.stderr


@pytest.mark.parametrize("developer", [6], indirect=True)
def test_developer_isolates_rows_and_replays_original_job(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    good, conflict, rpc, bad_output, invalid, missing = [
        json.loads(line) for line in service.results().splitlines()
    ]
    schema_invalid = {
        "key": bad_output["key"],
        "response": {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"role": "model", "parts": [{"text": "{}"}]},
                }
            ],
        },
    }
    service.raw_result = (
        b"\n".join(
            (
                b"{broken",
                canonical_bytes({"response": {}}),
                canonical_bytes(good | {"key": "f" * 64}),
                canonical_bytes(conflict),
                canonical_bytes({"key": rpc["key"], "status": {"code": 13}}),
                canonical_bytes(schema_invalid),
                canonical_bytes({"key": invalid["key"], "result": {}}),
                canonical_bytes({"key": conflict["key"], "status": {"code": 13}}),
                canonical_bytes(good),
                canonical_bytes(good),
            )
        )
        + b"\n"
    )
    service.override = omit_media_metadata

    def interrupted(stage: str, _identity: str) -> None:
        if stage == "after_batch_member_receipt":
            raise OSError("synthetic interruption after durable member receipt")

    first = asyncio.run(
        native_batch._control(
            "resume", scope.run_id, store=scope.root, _fault=interrupted
        )
    )
    assert first.outcome == "partial"
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"] == {
        "schema_version": 1,
        "malformed_rows": 1,
        "missing_key_rows": 1,
        "unknown_key_rows": 1,
        "invalid_keys": [invalid["key"]],
        "conflicting_keys": [conflict["key"]],
        "missing_keys": [missing["key"]],
    }
    assert {row["key"] for row in proof["rows"]} == {
        good["key"],
        rpc["key"],
        bad_output["key"],
    }
    recovered = asyncio.run(invoke_fixture("resume", scope))
    assert recovered.outcome == "partial"
    assert recovered.collection is not None and recovered.collection.failed_sources == 0
    assert set(recovered.collection.codes) == {
        "file_digest_omitted",
        "file_size_omitted",
        "row_malformed",
        "row_missing_key",
        "row_unknown_key",
        "row_invalid_envelope",
        "row_conflicting_key",
        "row_missing_member",
        "row_provider_error",
        "row_invalid_output",
    }
    with ReadOnlyRepository(scope.root) as repository:
        rows = list(repository.iter_results(scope.run_id))
        assert (
            sorted(result.status for result in rows)
            == ["complete"] * 2 + ["errored"] * 2 + ["invalid"] * 2
        )
        (receipt_count,) = repository.connection.execute(
            "SELECT count(*) FROM batch_member_receipts"
        ).fetchone()
        assert receipt_count == 3
    assert service.calls().count("create") == 1
    assert service.calls().count("media") == 2
    calls = service.calls()
    assert asyncio.run(invoke_fixture("resume", scope)).outcome == "partial"
    assert service.calls() == calls
    cut = native_batch.export_batch_provenance(scope.run_id, store=scope.root)
    assert (
        native_batch.export_batch_provenance(
            scope.run_id, store=scope.root, bundle_id=cut.manifest.bundle_id
        )
        == cut
    )


def test_developer_replay_refuses_changed_bytes_before_settlement(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    service.scenario = "success"
    service.override = omit_media_metadata

    def interrupted(stage: str, _identity: str) -> None:
        if stage == "after_gemini_batch_eof":
            raise OSError("synthetic interruption before settlement")

    first = asyncio.run(
        native_batch._control(
            "resume", scope.run_id, store=scope.root, _fault=interrupted
        )
    )
    assert first.outcome == "partial"
    original = service.results()
    service.raw_result = original.replace(b'": ', b'":\t', 1)
    assert len(service.raw_result) == len(original) and service.raw_result != original
    assert asyncio.run(invoke_fixture("resume", scope)).outcome == "error"
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"]["local_sha256"] == bytes_digest(original)
    assert service.calls().count("media") == 2 and service.calls().count("create") == 1
    with ReadOnlyRepository(scope.root) as repository:
        assert list(repository.iter_results(scope.run_id)) == []


@pytest.mark.parametrize("kind", ["provider_error", "redacted_response"])
def test_developer_replay_ignores_withheld_details_and_transfer_digests(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    kind: str,
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    service.scenario = "success"
    good, response = [json.loads(line) for line in service.results().splitlines()]

    def result(detail: str) -> bytes:
        if kind == "provider_error":
            row = {
                "key": response["key"],
                "status": {"code": 13, "details": [{"debug": detail}]},
            }
        else:
            row = response | {"response": response["response"] | {"debug": detail}}
        return canonical_bytes(good) + b"\n" + canonical_bytes(row) + b"\n"

    def checksum(stage: str, _raw: bytes) -> Response | None:
        if stage != "file":
            return None
        assert service.raw_result is not None
        return Response(
            200,
            stream=Parts(
                canonical_bytes(
                    {
                        "name": OUTPUT,
                        "source": "GENERATED",
                        "sha256Hash": b64encode(
                            bytes.fromhex(bytes_digest(service.raw_result))
                        ).decode("ascii"),
                    }
                )
            ),
        )

    def interrupted(stage: str, _identity: str) -> None:
        if stage == "after_gemini_batch_eof":
            raise OSError("synthetic interruption before settlement")

    secrets = ("withheld-detail-first", "withheld-detail-second-and-longer")
    transfers = tuple(result(detail) for detail in secrets)
    service.override = checksum
    service.raw_result = transfers[0]
    first = asyncio.run(
        native_batch._control(
            "resume", scope.run_id, store=scope.root, _fault=interrupted
        )
    )
    assert first.outcome == "partial"
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"]["provider_checksum_verified"] is True
    assert not {"local_sha256", "byte_length"} & proof["scan"].keys()
    assert "provider_sha256" not in proof["binding"]
    by_key = {row["key"]: row for row in proof["rows"]}
    assert by_key[good["key"]]["original_sha256"] == bytes_digest(canonical_bytes(good))
    assert by_key[response["key"]]["original_sha256"] is None

    service.raw_result = transfers[1]
    resumed = asyncio.run(invoke_fixture("resume", scope))
    assert resumed.outcome == ("partial" if kind == "provider_error" else "ok")
    assert (
        resumed.collection is not None
        and "file_digest_omitted" not in resumed.collection.codes
    )
    assert facts(scope.root, "gemini-eof:") == [proof]
    assert service.calls().count("media") == 2 and service.calls().count("create") == 1
    with ReadOnlyRepository(scope.root) as repository:
        statuses = [row.status for row in repository.iter_results(scope.run_id)]
    assert (
        sorted(statuses)
        == ["complete"] * 2
        + ["errored" if kind == "provider_error" else "complete"] * 2
    )
    cut = native_batch.export_batch_provenance(scope.run_id, store=scope.root)
    assert (
        native_batch.export_batch_provenance(
            scope.run_id, store=scope.root, bundle_id=cut.manifest.bundle_id
        )
        == cut
    )
    forbidden = {detail.encode() for detail in secrets}
    for transfer in transfers:
        for content in (transfer, transfer.splitlines()[-1]):
            digest = bytes_digest(content)
            forbidden.update((digest.encode(), b64encode(bytes.fromhex(digest))))
    for path in scope.root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert all(
                secret not in content and secret not in path.name.encode()
                for secret in forbidden
            )


@pytest.mark.parametrize("bad_first", [True, False])
@pytest.mark.parametrize("envelope", ["nested", "unfinished", "ambiguous"])
def test_developer_malformed_duplicate_requires_an_unambiguous_top_level_key(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    bad_first: bool,
    envelope: str,
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    service.scenario = "success"
    good, disputed = service.results().splitlines()
    good_key, disputed_key = [json.loads(line)["key"] for line in (good, disputed)]
    ambiguous = envelope == "ambiguous"
    if envelope == "unfinished":
        malformed = f'{{"key":"{disputed_key}","response":{{"broken":'.encode()
    elif ambiguous:
        malformed = f'{{"key":"{disputed_key}","\\u006bey":"{good_key}","response":{{}}}}'.encode()
    else:
        malformed = f'{{"response":{{"broken":,"key":"{good_key}"}},"\\u006bey":"{disputed_key}"}}'.encode()
    copies = (malformed, disputed) if bad_first else (disputed, malformed)
    service.raw_result = b"\n".join((*copies, good)) + b"\n"
    service.override = omit_media_metadata
    assert asyncio.run(invoke_fixture("resume", scope)).outcome == "partial"
    (proof,) = facts(scope.root, "gemini-eof:")
    assert proof["scan"]["malformed_rows"] == 1
    assert proof["scan"]["conflicting_keys"] == ([] if ambiguous else [disputed_key])
    assert {row["key"] for row in proof["rows"]} == (
        {good_key, disputed_key} if ambiguous else {good_key}
    )
    assert "local_sha256" not in proof["scan"]
    with ReadOnlyRepository(scope.root) as repository:
        assert len(list(repository.iter_results(scope.run_id))) == (
            4 if ambiguous else 2
        )


@pytest.mark.parametrize(
    "failure",
    [
        "name",
        "source",
        "size",
        "digest",
        "changed",
        "job",
        "truncated",
        "redirect",
        "unframed",
        "unsafe",
    ],
)
def test_developer_rejects_file_integrity_before_settlement(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    failure: str,
) -> None:
    scope, _, service = developer
    assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
    wrong_digest = bytes_digest(b"synthetic unapproved checksum")

    def evidence(stage: str, raw: bytes) -> Response | None:
        if stage == "job" and failure == "job" and "media" in service.calls():
            job = json.loads(raw)
            job["response"]["responsesFile"] = "files/other"
            job["metadata"]["output"]["responsesFile"] = "files/other"
            return Response(200, stream=Parts(canonical_bytes(job)))
        if stage == "file":
            values = json.loads(raw)
            if failure == "name":
                values["name"] = "files/other"
            elif failure == "source":
                values["source"] = "UPLOADED"
            elif failure == "size":
                values["sizeBytes"] = "1"
            elif failure == "digest":
                values["sha256Hash"] = b64encode(bytes.fromhex(wrong_digest)).decode()
            elif failure == "changed" and service.calls().count("file") == 2:
                del values["sizeBytes"]
            elif failure in {"truncated", "unframed"}:
                del values["sizeBytes"]
            return Response(200, stream=Parts(canonical_bytes(values)))
        if stage == "media" and failure == "truncated":
            return Response(
                200, headers={"Content-Length": str(len(raw))}, stream=Parts(raw[:20])
            )
        if stage == "media" and failure == "redirect":
            return Response(
                302,
                headers={"Location": "https://redirect.invalid/file"},
                stream=Parts(b""),
            )
        if stage == "media" and failure == "unframed":
            return Response(200, headers={"Connection": "close"}, stream=Parts(raw))
        if stage == "media" and failure == "unsafe":
            return Response(200, stream=Parts(raw[: -len(KEY)] + KEY.encode()))
        return None

    service.override = evidence
    result = asyncio.run(invoke_fixture("resume", scope))
    assert result.outcome == "error"
    assert service.calls().count("media") == (0 if failure in {"name", "source"} else 1)
    assert not facts(scope.root, "gemini-eof:")
    if failure == "digest":
        (binding,) = facts(scope.root, "gemini-file:")
        assert "provider_sha256" not in binding
        for path in scope.root.rglob("*"):
            if path.is_file():
                content = path.read_bytes()
                assert wrong_digest.encode() not in content
                assert b64encode(bytes.fromhex(wrong_digest)) not in content
    with ReadOnlyRepository(scope.root) as repository:
        assert list(repository.iter_results(scope.run_id)) == []


def test_developer_resume_projects_create_receipt_after_end_of_stream_timeout(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope, _, service = developer

    async def timed_submit() -> BatchRunStatusV1:
        with batch_clock(monkeypatch) as clock:

            async def expire() -> None:
                clock.advance(scope.options.deadline_seconds)

            def on_create(stage: str, raw: bytes) -> Response | None:
                if stage == "create":
                    return Response(200, stream=Parts(raw, on_close=expire))
                return None

            service.override = on_create
            return await invoke_fixture("submit", scope)

    timed = asyncio.run(timed_submit())
    assert timed.outcome == "partial" and timed.batch.accepted_jobs == 0
    assert timed.batch.unresolved_operations == 1
    service.scenario = "success"

    def with_checksum(stage: str, raw: bytes) -> Response | None:
        if stage != "file":
            return None
        digest = bytes.fromhex(bytes_digest(service.results()))
        fields = json.loads(raw) | {"sha256Hash": b64encode(digest).decode("ascii")}
        return Response(200, stream=Parts(canonical_bytes(fields)))

    service.override = with_checksum
    resumed = asyncio.run(invoke_fixture("resume", scope))
    assert resumed.batch.accepted_jobs == 1
    assert resumed.batch.unresolved_operations == 0
    assert service.calls().count("create") == service.calls().count("finalize") == 1
    (proof,) = facts(scope.root, "gemini-eof:")
    assert "provider_sha256" not in proof["binding"]
    assert proof["scan"]["provider_checksum_verified"] is True
    assert proof["scan"]["local_sha256"] == bytes_digest(service.results())


@pytest.mark.parametrize(
    "cut",
    [
        "session-host",
        "finalize-status",
        "finalize-echo",
        "create-disconnect",
        "create-conflict",
    ],
)
def test_developer_ambiguity_has_one_physical_dispatch_and_never_resends(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    cut: str,
) -> None:
    scope, _, service = developer
    failed_stage = "start" if cut == "session-host" else cut.split("-")[0]

    def adversarial(stage: str, raw: bytes) -> Response | None:
        if stage != failed_stage:
            return None
        if cut == "session-host":
            return Response(
                200,
                headers={"x-goog-upload-url": UPLOAD.replace(HOST, HOST + ".invalid")},
                stream=Parts(raw),
            )
        if cut == "finalize-status":
            return Response(200, stream=Parts(raw))
        if cut == "finalize-echo":
            escaped = r"\u0073" + SESSION_ID[1:]
            echo = raw.replace(b'"file"', f'"extra": "{escaped}", "file"'.encode())
            return Response(
                200, headers={"x-goog-upload-status": "final"}, stream=Parts(echo)
            )
        if cut == "create-disconnect":
            raise ReadError(KEY)
        contrary = json.loads(raw)
        contrary["metadata"]["model"] = "models/wrong"
        return Response(200, stream=Parts(json.dumps(contrary).encode()))

    service.override = adversarial
    if cut in ("session-host", "finalize-echo", "create-conflict"):
        with pytest.raises(LifecycleError) as failure:
            asyncio.run(invoke_fixture("submit", scope))
        assert KEY not in str(failure.value) and SESSION_ID not in str(failure.value)
    else:
        assert asyncio.run(invoke_fixture("submit", scope)).outcome == "partial"
    calls = service.calls()
    assert (
        calls
        == ["start", "finalize", "input", "create"][
            : ["start", "finalize", "input", "create"].index(failed_stage) + 1
        ]
    )
    service.override = None
    for action in ("resume", "submit"):
        status = asyncio.run(invoke_fixture(action, scope))
        assert (
            status.batch.unresolved_operations == 1 and status.batch.accepted_jobs == 0
        )
    assert service.calls() == calls
    for path in scope.root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert all(
                marker.encode() not in data for marker in (KEY, SESSION_ID, UPLOAD)
            )


@pytest.mark.parametrize("stage", ["create", "finalize"])
@pytest.mark.parametrize("cut", ["headers", "receipt"])
def test_developer_diagnostic_failure_preserves_only_durable_acceptance(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    cut: str,
) -> None:
    scope, _, service = developer
    with monkeypatch.context() as fail:
        if cut == "headers":
            original = GeminiBatchSession._diagnostic

            def diagnostics(
                session: GeminiBatchSession, record: GeminiBatchHTTPV1
            ) -> str:
                if (record.stage, record.phase) == (stage, "headers"):
                    path = session.store.reference_path(
                        session.receipt_reference(record.scope_id)
                    )
                    assert path.is_file()
                    raise OSError("synthetic diagnostic storage failure")
                return original(session, record)

            fail.setattr(GeminiBatchSession, "_diagnostic", diagnostics)
            match = "HTTP diagnostic write failed"
        else:
            # Fail at the named reference, where the existing publication path
            # converts storage errors into a fixed persistence diagnostic.
            original_reference = ArtifactStore.publish_reference

            def publish_reference(
                store: ArtifactStore, identity: ArtifactIdentity, relative_path: str
            ) -> Path:
                if relative_path.startswith("batch/operations/") and service.calls()[
                    -1:
                ] == [stage]:
                    raise OSError("synthetic receipt storage failure")
                return original_reference(store, identity, relative_path)

            fail.setattr(ArtifactStore, "publish_reference", publish_reference)
            match = "durable run integrity or storage operation failed"
        with pytest.raises(LifecycleError, match=match):
            asyncio.run(invoke_fixture("submit", scope))

    calls = service.calls()
    assert calls.count(stage) == 1
    resumed = asyncio.run(invoke_fixture("resume", scope))
    assert resumed.batch.unresolved_operations == int(cut == "receipt")
    assert resumed.batch.accepted_jobs == int(cut == "headers" and stage == "create")
    resubmitted = asyncio.run(invoke_fixture("submit", scope))
    assert resubmitted.batch.accepted_jobs == int(cut == "headers")
    assert service.calls().count(stage) == 1


@pytest.mark.parametrize(
    "echo", ["header", "body", "unicode-body", "upload-url", "framing"]
)
def test_developer_strips_cookies_and_screens_echoes_before_evidence(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
    echo: str,
) -> None:
    scope, _, service = developer
    cookie = "req_private_cookie_value" if echo != "upload-url" else SESSION_ID
    if echo == "unicode-body":
        cookie += "%F0%9F%90%B6"
    other = "second_private_cookie_value"
    observed: list[Response] = []
    unscreened: list[bytes] = []

    def override(stage: str, raw: bytes) -> Response | None:
        if stage == "start" and echo in ("body", "unicode-body", "upload-url"):
            response = Response(
                200,
                headers=[
                    ("x-goog-upload-url", UPLOAD),
                    ("set-cookie", f"token={cookie}; Secure"),
                ],
                stream=Parts(raw),
            )
        elif stage == "create" and echo == "header":
            response = Response(
                200,
                headers=[
                    ("set-cookie", f'token="{cookie}"; Secure'),
                    ("set-cookie", f"second={other}; HttpOnly"),
                    ("x-request-id", cookie),
                    ("cookie", f"other={other}"),
                ],
                stream=Parts(raw),
            )
        elif stage == "create" and echo in ("body", "unicode-body"):
            value = json.loads(raw)
            reflected = (
                cookie.removesuffix("%F0%9F%90%B6") + "\U0001f436"
                if echo == "unicode-body"
                else "%72" + cookie[1:]
            )
            value["metadata"]["nested"] = [json.dumps({"echo": reflected})]
            raw = canonical_bytes(value)
            unscreened.append(raw)
            response = Response(200, stream=Parts(raw))
        elif stage == "finalize" and echo == "framing":
            response = Response(
                200,
                headers={
                    "set-cookie": 'token="final"; Secure',
                    "x-goog-upload-status": "final",
                },
                stream=Parts(raw),
            )
        else:
            return None
        observed.append(response)
        return response

    service.override = override
    if echo == "header":
        assert asyncio.run(invoke_fixture("submit", scope)).batch.accepted_jobs == 1
        headers = [
            row for row in facts(scope.root, "gemini-http:") if row["stage"] == "create"
        ]
        assert [row["request_id"] for row in headers] == [None, None]
    else:
        with pytest.raises(LifecycleError):
            asyncio.run(invoke_fixture("submit", scope))
        assert (
            native_batch.get_batch_status(
                scope.run_id, store=scope.root
            ).batch.accepted_jobs
            == 0
        )
        calls = service.calls()
        service.override = None
        assert (
            asyncio.run(invoke_fixture("resume", scope)).batch.unresolved_operations
            == 1
        )
        assert service.calls() == calls
    assert observed
    assert all(
        "set-cookie" not in response.headers and "cookie" not in response.headers
        for response in observed
    )
    markers = (
        cookie.encode(),
        other.encode(),
        bytes_digest(cookie.encode()).encode(),
        *(bytes_digest(raw).encode() for raw in unscreened),
    )
    for path in scope.root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert all(marker not in data for marker in markers)


def test_unowned_legacy_developer_scope_is_rejected_before_audit_or_transport(
    developer: tuple[
        native_batch._GeminiDeveloperBatchScope, CredentialBinding, Service
    ],
) -> None:
    scope, _, service = developer
    early = export_batch_audit(scope.run_id, scope.root)
    with ReadOnlyRepository(scope.root) as repository:
        store = ArtifactStore(repository.run_directory(scope.run_id), create=False)
    old_path = "batch/gemini-developer-scope.json"
    store.publish_reference(
        store.put(b'{"scope_sha256":"legacy"}', "application/json"), old_path
    )
    with pytest.raises(
        IntegrityError,
        match="Legacy Gemini Developer scope lacks owned carrier evidence",
    ):
        export_batch_audit(scope.run_id, scope.root)
    with pytest.raises(IntegrityError, match="lacks owned carrier evidence"):
        export_batch_audit(scope.run_id, scope.root, bundle_id=early.manifest.bundle_id)
    with pytest.raises(LifecycleError):
        asyncio.run(invoke_fixture("submit", scope))
    assert service.calls() == []
