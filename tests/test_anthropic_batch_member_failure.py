"""Offline collector checks for private member failure bindings."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from test_anthropic_batch import (
    _SOURCE_CURSORS,  # pyright: ignore[reportPrivateUsage]
    assert_private,
    child,
    member_receipts,
    ready,
    records,
)
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_ordinary_sonnet_batch import prepare_case
from test_readonly_inspection import snapshot

from judgmentllm import collect_batch, export_batch_provenance, poll_batch, resume_batch
from judgmentllm.anthropic_batch_transport import BATCH_PATH
from judgmentllm.batch_models import (
    AnthropicBatchAdmissionV1,
    AnthropicBatchMemberReceiptV1,
    AnthropicBatchReadyV1,
    BatchControlOptionsV1,
)
from judgmentllm.execution import _anthropic_batch_failure as failure
from judgmentllm.execution import anthropic_batch
from judgmentllm.execution._anthropic_batch_retry_evidence import (
    MemberRetryEvidence,
    inspect_member_retry_evidence,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import canonical_bytes
from judgmentllm.persistence.native_batch import fact, latest
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.results import RubricResult
from scripts.anthropic_batch_fixture import Service, installed, write_case

_RUN = "001"
_PRIVATE_MESSAGE = b"synthetic-private-batch-error"
_PRIVATE_ID = b"req_synthetic_private_member"
_UNKNOWN = "synthetic-uncategorized-type"
_ONE_ROW = BatchControlOptionsV1(max_result_rows=1)
_LINUX_ORDINARY = pytest.mark.skipif(
    sys.platform != "linux",
    reason="Ordinary Anthropic fixture uses a private Linux store",
)


def _wire(service: Service, error_type: str | None) -> bytes:
    member = json.loads(service.body())["requests"][0]["custom_id"]
    error = {"message": _PRIVATE_MESSAGE.decode()}
    if error_type is not None:
        error["type"] = error_type
    return canonical_bytes(
        {
            "custom_id": member,
            "result": {
                "type": "errored",
                "error": {
                    "type": "error",
                    "error": error,
                    "request_id": _PRIVATE_ID.decode(),
                },
            },
        }
    )


def _ready(root: Path, capture: str = "full") -> Service:
    service = ready(root, capture=capture, poll=False)
    service.set("first_result", "errored")
    service.set("swap", True)
    with installed(service):
        assert poll_batch(_RUN, store=root / "store").outcome == "ok"
    return service


def _ordinary_ready(
    root: Path, capture: str = "full"
) -> tuple[Service, tuple[str, ...]]:
    spec = json.loads(write_case(root, capture=capture).read_bytes())
    spec.update(
        model="claude-haiku-5-5",
        generation={"max_output_tokens": 4096},
        prompt={
            "structured_output": "native",
            "native_mechanism": "anthropic.messages.output_config.format",
        },
    )
    service, scope, _ = prepare_case(root, spec)
    ordinary(root, "batch", "submit", *scope)
    service.set("first_result", "errored")
    service.set("swap", True)
    return service, scope


def _failed(repo: Repository) -> AnthropicBatchMemberReceiptV1:
    (receipt,) = [
        row for row in member_receipts(repo) if row.provider_result == "errored"
    ]
    return receipt


def _private_artifacts(repo: Repository) -> set[str]:
    artifacts = [
        identity
        for identity in repo.iter_artifacts(_RUN)
        if identity.media_type
        == "application/vnd.judgmentllm.anthropic-batch-member-failure+json"
    ]
    assert all(identity.relative_path is None for identity in artifacts)
    return {identity.sha256 for identity in artifacts}


def _inspect(
    store: Path, service: Service, attempt_id: str, member_key: str
) -> MemberRetryEvidence:
    before = snapshot(store)
    ledger = service.path.read_bytes()
    events = service.events()
    with (
        installed(service),
        patch.object(
            anthropic_batch,
            "_resolve_credentials",
            side_effect=AssertionError("inspection attempted credential resolution"),
        ),
    ):
        result = inspect_member_retry_evidence(
            store, _RUN, attempt_id=attempt_id, member_key=member_key
        )
    assert service.events() == events
    assert service.path.read_bytes() == ledger
    assert snapshot(store) == before
    assert result.eligible is False
    return result


@_LINUX_ORDINARY
def test_retry_evidence_for_original_pending_success_and_server_failure(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    service, scope = _ordinary_ready(tmp_path, "minimal")
    wire = _wire(service, "api_error")
    service.set("first_wire_row", wire.decode())
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        member = repo.connection.execute(
            "SELECT attempt_id,member_key FROM batch_prepared_members WHERE run_id=? AND member_key=?",
            (_RUN, json.loads(wire)["custom_id"]),
        ).fetchone()
    assert member is not None
    assert _inspect(store, service, *member) == MemberRetryEvidence(
        "unresolved", "no_committed_observation"
    )
    ordinary(tmp_path, "batch", "collect", *scope)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        receipts = {
            receipt.provider_result: receipt for receipt in member_receipts(repo)
        }
        failed = receipts["errored"]
        success = receipts["succeeded"]
        references = repo.run_directory(_RUN) / "batch" / "members"
    assert _inspect(store, service, *member) == MemberRetryEvidence(
        "attributed_failure", "no_verified_unchanged_request_rule", "server_error"
    )
    assert _inspect(
        store, service, success.identity.attempt_id, success.member_key
    ) == MemberRetryEvidence("ineligible", "succeeded")
    assert _inspect(
        store, service, failed.identity.attempt_id, success.member_key
    ) == MemberRetryEvidence("unresolved", "unverified_original")
    _assert_mixed_results(tmp_path, service, wire)

    # Substitute another registered, canonical receipt without editing its object.
    original = references / f"{failed.member_key}.json"
    substitute = tmp_path / "substitute.json"
    substitute.write_bytes((references / f"{success.member_key}.json").read_bytes())
    substitute.replace(original)
    assert _inspect(store, service, *member) == MemberRetryEvidence(
        "unresolved", "unverified_original"
    )
    original.unlink()
    assert _inspect(store, service, *member) == MemberRetryEvidence(
        "unresolved", "unverified_original"
    )


@_LINUX_ORDINARY
def test_retry_evidence_rejects_changed_observation(tmp_path: Path) -> None:
    store = tmp_path / "store"
    service, scope = _ordinary_ready(tmp_path)
    wire = _wire(service, "invalid_request_error")
    service.set("first_wire_row", wire.decode())
    ordinary(tmp_path, "batch", "collect", *scope)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        failed = _failed(repo)
    selector = (failed.identity.attempt_id, failed.member_key)
    assert _inspect(store, service, *selector) == MemberRetryEvidence(
        "ineligible", "invalid_request", "invalid_request"
    )
    # Model corrupted observation data in the synthetic registry. Restore the
    # trigger so the registry schema still verifies and the receipt check is used.
    with Repository(store) as repo, repo.transaction():
        (guard,) = repo.connection.execute(
            "SELECT sql FROM sqlite_schema WHERE name='observations_no_update'"
        ).fetchone()
        repo.connection.execute("DROP TRIGGER observations_no_update")
        repo.connection.execute(
            "UPDATE observations SET raw_sha256=NULL WHERE run_id=? AND observation_id=?",
            (_RUN, failed.identity.observation_id),
        )
        repo.connection.execute(guard)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert _failed(repo) == failed
    assert _inspect(store, service, *selector) == MemberRetryEvidence(
        "unresolved", "unverified_original"
    )


@_LINUX_ORDINARY
def test_retry_evidence_requires_original_create_and_ready_proofs(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    service, scope = _ordinary_ready(tmp_path)
    service.set("first_wire_row", _wire(service, "api_error").decode())
    ordinary(tmp_path, "batch", "collect", *scope)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        member = _failed(repo)
        run = repo.run_directory(_RUN)
    submission = member.identity.submission_id
    selector = (member.identity.attempt_id, member.member_key)
    attributed = MemberRetryEvidence(
        "attributed_failure", "no_verified_unchanged_request_rule", "server_error"
    )
    unresolved = MemberRetryEvidence("unresolved", "unverified_original")
    assert _inspect(store, service, *selector) == attributed
    ready_ref = f"batch/anthropic-terminal/{submission}.json"
    for reference in (f"batch/operations/{submission}.json", ready_ref):
        path = run / reference
        original = path.rename(path.with_suffix(".saved"))
        assert _inspect(store, service, *selector) == unresolved
        path.write_bytes(b"invalid synthetic proof")
        assert _inspect(store, service, *selector) == unresolved
        original.replace(path)
        assert _inspect(store, service, *selector) == attributed

    # Both ready copies can agree while contradicting the original create.
    entity = f"anthropic-ready:{submission}"
    with Repository(store) as repo, ExecutorOwnership(repo, _RUN) as owner:
        assert owner.owner is not None
        ready = latest(repo, _RUN, "cursor", entity, AnthropicBatchReadyV1)
        assert ready is not None
        contradicted = ready.model_copy(update={"receipt_sha256": "0" * 64})
        digest = fact(repo, _RUN, owner.owner.token, "cursor", entity, contradicted)
        (run / ready_ref).unlink()
        ArtifactStore(run, create=False).publish_reference(
            repo.get_artifact(_RUN, digest), ready_ref
        )
    assert _inspect(store, service, *selector) == unresolved


@_LINUX_ORDINARY
@pytest.mark.parametrize("scope_kind", ["member", "source"])
def test_retry_evidence_rejects_nonregular_dispute_fact(
    tmp_path: Path, scope_kind: str
) -> None:
    store = tmp_path / "store"
    service, scope = _ordinary_ready(tmp_path)
    first = _wire(service, "invalid_request_error")
    service.set("first_wire_row", first.decode())
    ordinary(tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", code=3)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        receipt = _failed(repo)
    selector = (receipt.identity.attempt_id, receipt.member_key)
    assert _inspect(store, service, *selector) == MemberRetryEvidence(
        "ineligible", "invalid_request", "invalid_request"
    )
    replay = json.loads(first)
    if scope_kind == "member":
        replay["result"] = {"type": "expired"}
        kind, entity = "conflict", receipt.member_key
        reason = "member_conflict"
    else:
        replay["result"]["debug_detail"] = _PRIVATE_MESSAGE.decode()
        kind, entity = "cursor", f"anthropic-admission:{receipt.source_id}"
        reason = "source_conflict"
    service.set("first_wire_row", canonical_bytes(replay).decode())
    ordinary(tmp_path, "batch", "resume", *scope, code=1)
    assert _inspect(store, service, *selector) == MemberRetryEvidence(
        "disputed", reason
    )

    with ReadOnlyRepository(store, preserve_files=True) as repo:
        (digest,) = repo.connection.execute(
            "SELECT receipt_sha256 FROM batch_facts WHERE run_id=? AND kind=? "
            "AND entity_id=? ORDER BY fact_seq DESC LIMIT 1",
            (_RUN, kind, entity),
        ).fetchone()
        identity = repo.get_registered_artifact(_RUN, digest)
        assert identity.relative_path is not None
        artifact = repo.run_directory(_RUN) / identity.relative_path
    before = snapshot(store)
    ledger = service.path.read_bytes()
    saved = tmp_path / "saved-fact"
    artifact.rename(saved)
    try:
        os.mkfifo(artifact)
        # Only this isolated child inspects the fixture FIFO. A regression in
        # the file guard must time out without leaving the test worker blocked.
        command = """
import sys
from pathlib import Path
source, root, run, attempt, member = sys.argv[1:]
sys.path[:0] = [str(Path(source) / "src"), source]
from judgmentllm.execution._anthropic_batch_retry_evidence import (
    MemberRetryEvidence, inspect_member_retry_evidence,
)
from scripts.anthropic_batch_fixture import Service, installed
with installed(Service(Path(root) / "service.sqlite")):
    result = inspect_member_retry_evidence(
        Path(root) / "store", run, attempt_id=attempt, member_key=member
    )
    assert result == MemberRetryEvidence("unresolved", "unverified_original"), result
"""
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                command,
                str(Path(__file__).resolve().parents[1]),
                str(tmp_path),
                _RUN,
                *selector,
            ],
            env={"HOME": str(tmp_path), "PATH": os.defpath},
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert stat.S_ISFIFO(artifact.lstat().st_mode)
    finally:
        saved.replace(artifact)
    assert snapshot(store) == before
    assert service.path.read_bytes() == ledger
    assert _inspect(store, service, *selector) == MemberRetryEvidence(
        "disputed", reason
    )


def _assert_mixed_results(root: Path, service: Service, *wire: bytes) -> None:
    with ReadOnlyRepository(root / "store", preserve_files=True) as repo:
        rows = [row for row in repo.iter_results(_RUN) if isinstance(row, RubricResult)]
        assert sorted((row.status, row.primary_score) for row in rows) == [
            ("complete", 2),
            ("complete", 2),
            ("errored", None),
            ("errored", None),
        ]
        receipts = {row.provider_result: row for row in member_receipts(repo)}
        assert len(receipts) == 2
        success = receipts["succeeded"].usage
        failed = receipts["errored"].usage
        assert (success.input_tokens, success.output_tokens) == (7, 3)
        assert failed.input_tokens is failed.output_tokens is None
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 2
        )
        assert (
            repo.connection.execute("SELECT count(*) FROM attempts").fetchone()[0] == 2
        )
    assert [path for method, path in service.events() if method == "POST"] == [
        BATCH_PATH
    ]
    assert_private(
        root, extra=(_PRIVATE_MESSAGE, _PRIVATE_ID, _UNKNOWN.encode(), *wire)
    )


@pytest.mark.parametrize(
    ("capture", "fresh_type", "disputed"),
    [
        ("full", "invalid_request_error", False),
        ("full", "api_error", True),
        ("minimal", _UNKNOWN, True),
        ("minimal", None, True),
    ],
    ids=["matches", "changed", "unknown", "absent"],
)
def test_fresh_prefix_compares_failure_without_changing_old_cut(
    tmp_path: Path, capture: str, fresh_type: str | None, disputed: bool
) -> None:
    store = tmp_path / "store"
    service = _ready(tmp_path, capture)
    first = _wire(service, "invalid_request_error")
    service.set("first_wire_row", first.decode())
    with installed(service):
        assert collect_batch(_RUN, store=store, options=_ONE_ROW).outcome == "partial"

    old_cut = export_batch_provenance(_RUN, store=store)
    old_manifest = Path(old_cut.manifest_path).read_bytes()
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        receipt = _failed(repo)
        binding = failure.read_binding(repo, receipt)
        assert binding is not None and binding.category == "invalid_request"
        assert (
            failure.read_binding(
                repo,
                receipt.model_copy(
                    update={"source_position": receipt.source_position + 1}
                ),
            )
            is None
        )
        initial = _private_artifacts(repo)
        assert len(initial) == 1
        artifacts = ArtifactStore(repo.run_directory(_RUN), create=False)
        reference = artifacts.reference_path(f"batch/members/{receipt.member_key}.json")
        immutable_receipt = reference.read_bytes()
        assert immutable_receipt == canonical_bytes(receipt)
        original_response = artifacts.verify(receipt.retained)
        response_bytes = (
            original_response.read_bytes() if original_response is not None else None
        )

    fresh = _wire(service, fresh_type)
    service.set("first_wire_row", fresh.decode())
    with installed(Service(service.path)):
        if disputed:
            # Reopen the stream again after the dispute and present the original
            # category. It must remain withheld even when the later replay matches.
            assert (
                resume_batch(_RUN, store=store, options=_ONE_ROW).outcome == "partial"
            )
            service.set("first_wire_row", first.decode())
        assert resume_batch(_RUN, store=store).outcome == "ok"
    later_cut = export_batch_provenance(_RUN, store=store)
    assert later_cut.manifest.bundle_id != old_cut.manifest.bundle_id
    assert (
        later_cut.manifest.cut.event_high_water_mark
        > old_cut.manifest.cut.event_high_water_mark
    )
    assert (
        export_batch_provenance(
            _RUN, store=store, bundle_id=old_cut.manifest.bundle_id
        ).manifest
        == old_cut.manifest
    )
    assert Path(old_cut.manifest_path).read_bytes() == old_manifest
    assert records(tmp_path, _SOURCE_CURSORS)[0] == cursor
    assert reference.read_bytes() == immutable_receipt
    if original_response is not None:
        assert original_response.read_bytes() == response_bytes
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert _failed(repo) == receipt
        binding = failure.read_binding(repo, receipt)
        assert (binding.category if binding is not None else None) == (
            None if disputed else "invalid_request"
        )
        assert initial <= _private_artifacts(repo)
        assert len(_private_artifacts(repo)) == 1 + disputed
    _assert_mixed_results(tmp_path, service, first, fresh)


@pytest.mark.parametrize("replay", ["missing", "withheld"])
def test_terminal_prefix_conflict_withholds_original_failure(
    tmp_path: Path, replay: str
) -> None:
    store = tmp_path / "store"
    service = _ready(tmp_path)
    first = _wire(service, "invalid_request_error")
    service.set("first_wire_row", first.decode())
    with installed(service):
        paused = collect_batch(_RUN, store=store, options=_ONE_ROW)
    assert paused.outcome == "partial" and paused.batch.missing_members == 1
    (cursor,) = records(tmp_path, _SOURCE_CURSORS)
    assert cursor["position"] == 1
    old_cut = export_batch_provenance(_RUN, store=store)
    old_manifest = Path(old_cut.manifest_path).read_bytes()
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        receipt = _failed(repo)
        binding = failure.read_binding(repo, receipt)
        assert binding is not None and binding.category == "invalid_request"
        initial = _private_artifacts(repo)
        assert len(initial) == 1
        reference = (
            repo.run_directory(_RUN)
            / "batch"
            / "members"
            / f"{receipt.member_key}.json"
        )
        assert reference.read_bytes() == canonical_bytes(receipt)
        assert receipt.usage.input_tokens is receipt.usage.output_tokens is None
        results = list(repo.iter_results(_RUN))
        attempts = list(repo.iter_attempts(_RUN))

    private = (_PRIVATE_MESSAGE, _PRIVATE_ID, first)
    if replay == "missing":
        # Put the errored member at the end and omit it from the replay.
        service.set("swap", False)
        service.set("missing", True)
        service.set("first_wire_row", None)
    else:
        row = json.loads(first)
        row["result"]["debug_detail"] = _PRIVATE_MESSAGE.decode()
        withheld = canonical_bytes(row)
        service.set("first_wire_row", withheld.decode())
        private += (withheld,)
    with installed(Service(service.path)):
        conflict = resume_batch(_RUN, store=store)
    assert conflict.outcome == "error" and conflict.batch.missing_members == 1
    assert conflict.batch.conflicts == 0
    assert conflict.collection is not None and conflict.collection.codes == (
        "source_conflict",
    )
    results_path = f"{BATCH_PATH}/msgbatch_1/results"
    service.set("missing", False)
    service.set("swap", True)
    service.set("first_wire_row", first.decode())
    with installed(Service(service.path)):
        reopened = resume_batch(_RUN, store=store)
    assert reopened.outcome == "error" and reopened.collection == conflict.collection
    events = service.events()
    assert events.count(("GET", results_path)) == 2
    assert [event for event in events if event[0] == "POST"] == [("POST", BATCH_PATH)]

    assert records(tmp_path, _SOURCE_CURSORS) == [cursor]
    assert reference.read_bytes() == canonical_bytes(receipt)
    assert (
        export_batch_provenance(
            _RUN, store=store, bundle_id=old_cut.manifest.bundle_id
        ).manifest
        == old_cut.manifest
    )
    assert Path(old_cut.manifest_path).read_bytes() == old_manifest
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        terminal = latest(
            repo,
            _RUN,
            "cursor",
            f"anthropic-admission:{receipt.source_id}",
            AnthropicBatchAdmissionV1,
            require_retained=True,
        )
        assert terminal is not None and terminal.code == "source_conflict"
        assert terminal.frontier == cursor["position"]
        assert member_receipts(repo) == [receipt]
        assert list(repo.iter_results(_RUN)) == results
        assert list(repo.iter_attempts(_RUN)) == attempts
        assert (
            repo.connection.execute("SELECT count(*) FROM observations").fetchone()[0]
            == 1
        )
        assert _private_artifacts(repo) == initial
        assert failure.read_binding(repo, receipt) is None
    assert_private(tmp_path, extra=private)


def test_failure_binding_is_unaffected_by_other_terminal_facts(tmp_path: Path) -> None:
    store = tmp_path / "store"
    service = _ready(tmp_path)
    service.set("first_wire_row", _wire(service, "api_error").decode())
    with installed(service):
        assert collect_batch(_RUN, store=store, options=_ONE_ROW).outcome == "partial"
    with Repository(store) as repo, ExecutorOwnership(repo, _RUN) as owner:
        assert owner.owner is not None
        receipt = _failed(repo)
        binding = failure.read_binding(repo, receipt)
        assert binding is not None and binding.category == "server_error"
        other_source = "0" * 64
        assert other_source != receipt.source_id
        fact(
            repo,
            _RUN,
            owner.owner.token,
            "cursor",
            f"anthropic-admission:{other_source}",
            AnthropicBatchAdmissionV1(
                sequence=1, frontier=1, stalls=0, code="source_conflict"
            ),
        )
        assert failure.read_binding(repo, receipt) == binding
        fact(
            repo,
            _RUN,
            owner.owner.token,
            "cursor",
            f"anthropic-admission:{receipt.source_id}",
            AnthropicBatchAdmissionV1(
                sequence=2, frontier=1, stalls=0, code="source_unavailable"
            ),
        )
        assert failure.read_binding(repo, receipt) == binding


@pytest.mark.parametrize("fresh_type", ["api_error", "invalid_request_error"])
def test_failed_duplicate_compares_category_in_same_stream(
    tmp_path: Path, fresh_type: str
) -> None:
    store = tmp_path / "store"
    service = _ready(tmp_path)
    first = _wire(service, "api_error")
    duplicate = _wire(service, fresh_type)
    service.set("duplicate", True)
    service.set("wire_overrides", {"0": first.decode(), "2": duplicate.decode()})
    with installed(service):
        assert collect_batch(_RUN, store=store).outcome == "ok"
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        receipt = _failed(repo)
        matched = fresh_type == "api_error"
        binding = failure.read_binding(repo, receipt)
        assert (binding.category if binding is not None else None) == (
            "server_error" if matched else None
        )
        assert len(_private_artifacts(repo)) == (1 if matched else 2)
    _assert_mixed_results(tmp_path, service, first, duplicate)


@pytest.mark.parametrize(
    "error_type",
    [None, _UNKNOWN, "invalid_request_error"],
    ids=["absent", "unknown", "historical"],
)
def test_uncategorized_prefix_is_never_backfilled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: str | None
) -> None:
    store = tmp_path / "store"
    service = _ready(tmp_path)
    first = _wire(service, error_type)
    service.set("first_wire_row", first.decode())
    with installed(service), monkeypatch.context() as historical:
        if error_type == "invalid_request_error":
            # The #229 writer commits the same receipt without a category artifact.
            def generic(*_: object) -> None:
                pass

            historical.setattr(failure, "bind_initial", generic)
        assert collect_batch(_RUN, store=store, options=_ONE_ROW).outcome == "partial"
    fresh = _wire(service, "api_error")
    service.set("first_wire_row", fresh.decode())
    with installed(Service(service.path)):
        assert resume_batch(_RUN, store=store).outcome == "ok"
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        receipt = _failed(repo)
        assert failure.read_binding(repo, receipt) is None
        assert not _private_artifacts(repo)
    assert _inspect(
        store, service, receipt.identity.attempt_id, receipt.member_key
    ) == MemberRetryEvidence("unresolved", "unverified_original")
    if error_type == "invalid_request_error":
        # Even a correctly formed artifact registered under a later owner is
        # outside the original observation's event window.
        with Repository(store) as repo, ExecutorOwnership(repo, _RUN) as owner:
            assert owner.owner is not None
            with repo.execution_transaction(_RUN, owner.owner.token):
                failure.bind_initial(repo, receipt, "invalid_request")
            assert len(_private_artifacts(repo)) == 1
            assert failure.read_binding(repo, receipt) is None
    _assert_mixed_results(tmp_path, service, first, fresh)


@pytest.mark.parametrize("committed", [False, True], ids=["rollback", "receipt-ahead"])
def test_failure_binding_interruption_before_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    store = tmp_path / "store"
    service = _ready(tmp_path)
    raw = _wire(service, "invalid_request_error")
    service.set("first_wire_row", raw.decode())
    transition = Repository.transition

    def interrupt_transaction(repo: Repository, *args: Any, **kwargs: Any) -> None:
        if args[0] == "attempt" and args[3] == "response_saved":
            assert len(_private_artifacts(repo)) == 1
            assert len(member_receipts(repo)) == 1
            with ReadOnlyRepository(store) as reader:
                assert not _private_artifacts(reader)
                assert not member_receipts(reader)
                assert (
                    reader.connection.execute(
                        "SELECT count(*) FROM observations"
                    ).fetchone()[0]
                    == 0
                )
            raise RuntimeError("synthetic interruption in observation transaction")
        transition(repo, *args, **kwargs)

    if committed:
        stopped = child(tmp_path, "collect", "after_batch_member_observation")
        assert stopped.returncode == 77, stopped.stderr
    else:
        with installed(service), monkeypatch.context() as fault:
            fault.setattr(Repository, "transition", interrupt_transaction)
            with pytest.raises(
                LifecycleError, match="lifecycle operation could not be completed"
            ):
                collect_batch(_RUN, store=store)
    assert not records(tmp_path, _SOURCE_CURSORS)
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert (
            len(member_receipts(repo))
            == len(_private_artifacts(repo))
            == int(committed)
        )
        assert (
            len(list((repo.run_directory(_RUN) / "batch" / "members").glob("*.json")))
            == 1
        )

    changed = _wire(service, "api_error")
    service.set("first_wire_row", changed.decode())
    with installed(Service(service.path)):
        assert resume_batch(_RUN, store=store).outcome == "ok"
    with ReadOnlyRepository(store, preserve_files=True) as repo:
        assert failure.read_binding(repo, _failed(repo)) is None
        assert len(_private_artifacts(repo)) == (2 if committed else 0)
    _assert_mixed_results(tmp_path, service, raw, changed)
