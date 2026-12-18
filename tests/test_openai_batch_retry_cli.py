"""The installed ordinary Responses Batch retry path against a durable service."""

import asyncio
import json
import shutil
import subprocess
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
from batch_clock import batch_clock
from openai_batch_fixture import Service, install
from test_openai_batch_retry_selection import error_row
from test_openai_comparative_batch_cli import MODELS, prepare_comparative
from test_openai_direct_batch_cli import (
    POSTS,
    prepare,
    read_direct_create_proof,
)
from test_openai_responses_batch_study import cli, companion, records

from judgmentllm import native_batch
from judgmentllm.batch_models import BatchControlOptionsV1, BatchStopV1
from judgmentllm.execution import (
    _openai_batch_retry_dispatch,
    _openai_original_waves,
)
from judgmentllm.execution.openai_batch import OpenAIBatchSession
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import bytes_digest, semantic_digest
from judgmentllm.persistence.native_batch import put
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import (
    ReadOnlyRepository,
    Repository,
    run_directory_path,
)
from judgmentllm.planning import stable_id


def expire_original(root: Path, *, mixed: bool = False):
    store, service, prepared = prepare(root, grouped=mixed, items=3 if mixed else 1)
    saved = ("--run", "001", "--store", str(store))
    invoke = partial(cli, root, "batch", study=True)
    service.set("initial_status", "expired")
    invoke("submit", *saved)
    originals = records(companion(prepared, "members.jsonl"))
    expired = originals[1:] if mixed else originals
    failed_keys = {row["preparation"]["member_key"] for row in expired}
    output = b"".join(
        line
        for line in service.file("file-output_1")[0].splitlines(keepends=True)
        if json.loads(line)["custom_id"] not in failed_keys
    )
    errors = b"".join(error_row(key, "batch_expired") for key in sorted(failed_keys))
    service.file("file-output_1", body=output, declared=len(output))
    service.file("file-error_1", body=errors, declared=len(errors))
    invoke("resume", *saved, exit_code=3, error_category="partial_completion")
    invoke("resume", *saved)
    assert not invoke("status", *saved, key="")["batch"]["recovery_required"]
    audit = cli(root, "results", "provenance", *saved)
    service.set("initial_status", "completed")
    # The independent service must recognize exactly the new physical keys.
    with service.connect() as db:
        for row in expired:
            member = row["preparation"]
            request = member["request_uid"]
            key = semantic_digest(
                "batch-member-key-v1",
                [
                    "001",
                    request,
                    stable_id("attempt", "001", request, 2),
                ],
            )
            db.execute(
                "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                (key, member["member_key"]),
            )
    return store, service, saved, invoke, audit, expired


def assert_followup_upload(service: Service, parents: list[dict[str, Any]]) -> None:
    original = {
        row["custom_id"]: row
        for row in map(json.loads, service.file("file-input_1")[0].splitlines())
    }
    child = list(map(json.loads, service.file("file-input_2")[0].splitlines()))
    assert len(child) == len(parents)
    for sent, parent in zip(child, parents, strict=True):
        source = original[parent["preparation"]["member_key"]]
        assert sent["custom_id"] != source["custom_id"]
        assert sent == {**source, "custom_id": sent["custom_id"]}


def settled_study_retry_source(
    root: Path, *, max_requests: int = 1
) -> tuple[Service, dict[str, Any], dict[str, Any]]:
    from test_openai_original_waves_cli import expire_wave
    from test_openai_original_waves_cli import prepare as prepare_waves

    jobs = 2 if max_requests == 1 else 1
    saved, service, _ = prepare_waves(
        root,
        requests=2,
        reduced_jobs=False,
        legacy_envelope=False,
        expected_jobs=jobs,
        job_options=(
            "--max-job-requests",
            str(max_requests),
            "--max-job-input-bytes",
            str(128 * 1024**2),
        ),
    )
    invoke = partial(cli, root, "batch", study=True)
    service.set("initial_status", "expired")
    invoke("submit", *saved, exit_code=3 if jobs == 2 else 0)
    (failed,) = expire_wave(service, 1, count=1)
    invoke("collect", *saved, "--wait", exit_code=3)
    invoke("collect", *saved, "--wait", exit_code=3 if jobs == 2 else 0)
    service.set("initial_status", "completed")
    if jobs == 2:
        invoke("resume", *saved, exit_code=3)
        invoke("collect", *saved, "--wait", exit_code=3)
        invoke("collect", *saved, "--wait")
    audit = cli(root, "results", "provenance", *saved)
    (parent,) = (
        row
        for row in records(companion(audit, "members.jsonl"))
        if row["preparation"]["member_key"] == failed
    )
    uid = parent["preparation"]["request_uid"]
    child_key = semantic_digest(
        "batch-member-key-v1", ["001", uid, stable_id("attempt", "001", uid, 2)]
    )
    with service.connect() as db:
        db.execute(
            "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
            (child_key, failed),
        )
    return service, audit, parent


def install_study_retry(monkeypatch: pytest.MonkeyPatch, service: Service) -> None:
    install(monkeypatch, service)

    def credentials(_provider: str) -> SimpleNamespace:
        return SimpleNamespace(
            status="configured", _api_key=lambda: "synthetic-batch-key"
        )

    monkeypatch.setattr(_openai_original_waves, "_resolve_credentials", credentials)


@pytest.mark.parametrize(
    ("kind", "target", "retry_posts"),
    [("upload", "reference", 0), ("upload", "receipt", 0), ("create", "failure", 1)],
)
def test_study_retry_checks_earlier_expiration_at_each_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    target: str,
    retry_posts: int,
) -> None:
    service, audit, parent = settled_study_retry_source(tmp_path)
    store = tmp_path / "store"
    run = run_directory_path(store, "001")
    member_key = parent["preparation"]["member_key"]
    path = run / f"batch/members/{member_key}.json"
    if target == "failure":
        path = run / parent["evidence"]["retained"]["relative_path"]
    elif target == "receipt":
        digest = bytes_digest(path.read_bytes())
        path = run / f"objects/{digest[:2]}/{digest}"
    install_study_retry(monkeypatch, service)
    checkpoint = OpenAIBatchSession.checkpoint

    def remove_evidence(session: OpenAIBatchSession, stage: str, identity: str) -> None:
        if (
            stage == "before_batch_forward"
            and session.repository.connection.execute(
                "SELECT 1 FROM batch_operations WHERE run_id=? AND instance_id=? AND kind=?",
                ("001", identity, kind),
            ).fetchone()
        ):
            path.unlink()
        checkpoint(session, stage, identity)

    monkeypatch.setattr(OpenAIBatchSession, "checkpoint", remove_evidence)
    result = native_batch.retry_openai_batch(
        "001",
        store=store,
        bundle_id=audit["manifest"]["bundle_id"],
        retry_id="guarded-retry",
    )
    assert not path.exists()
    assert result.outcome == "partial"
    assert result.batch.unresolved_operations == 1
    assert result.retried_requests == 0
    assert [event for event in service.events() if event[0] == "POST"] == (
        POSTS * 2 + POSTS[:retry_posts]
    )


@pytest.mark.parametrize("limit", ["automatic", "pass", "overall"])
def test_study_retry_wait_sizes_proof_pass_and_keeps_caller_deadlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    service, audit, _ = settled_study_retry_source(tmp_path)
    install_study_retry(monkeypatch, service)
    verify = _openai_batch_retry_dispatch.verify_registered_expirations
    checkpoint = OpenAIBatchSession.checkpoint
    proof_calls = eof_calls = 0

    async def run():
        with batch_clock(monkeypatch) as clock:

            def slow_proof(*args: Any, **kwargs: Any) -> tuple[str, ...]:
                nonlocal proof_calls
                proof_calls += 1
                clock.advance(30.125)
                return verify(*args, **kwargs)

            def slow_final_eof(
                session: OpenAIBatchSession, stage: str, identity: str
            ) -> None:
                nonlocal eof_calls
                if stage == "after_openai_batch_eof":
                    eof_calls += 1
                    if eof_calls == 2:
                        clock.advance(30.125)
                checkpoint(session, stage, identity)

            monkeypatch.setattr(
                _openai_batch_retry_dispatch,
                "verify_registered_expirations",
                slow_proof,
            )
            monkeypatch.setattr(OpenAIBatchSession, "checkpoint", slow_final_eof)
            return await native_batch.aretry_openai_batch(
                "001",
                store=tmp_path / "store",
                bundle_id=audit["manifest"]["bundle_id"],
                retry_id="slow-proof",
                options=BatchControlOptionsV1(deadline_seconds=30)
                if limit == "pass"
                else None,
                wait_seconds=30 if limit == "overall" else 120,
            )

    result = asyncio.run(run())
    assert proof_calls == 1
    posts = [event for event in service.events() if event[0] == "POST"]
    if limit == "automatic":
        assert eof_calls == 2
        assert result.outcome == "ok"
        assert result.successful_requests == 1
        assert posts == POSTS * 3
        for role in ("output", "error"):
            assert (
                service.events().count(("GET", f"/v1/files/file-{role}_3/content")) == 1
            )
    else:
        assert eof_calls == 0
        assert result.outcome == "partial"
        assert result.retried_requests == 0
        assert posts == POSTS * 2


@pytest.mark.parametrize("limit", ["automatic", "pass", "overall"])
def test_study_retry_wait_sizes_saved_recovery_before_the_regular_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    service, audit, _ = settled_study_retry_source(tmp_path)
    bundle = audit["manifest"]["bundle_id"]
    store = tmp_path / "store"
    cli(
        tmp_path,
        "batch",
        "retry",
        "--run",
        "001",
        "--store",
        str(store),
        "--bundle-id",
        bundle,
        "--retry-id",
        "slow-recovery",
        "--wait-seconds",
        "30",
        study=True,
        cut="after_openai_retry_attempts",
        exit_code=77,
    )
    assert [event for event in service.events() if event[0] == "POST"] == POSTS * 2
    install_study_retry(monkeypatch, service)
    verify = _openai_batch_retry_dispatch.verify_retry_members
    delayed = False

    async def run():
        with batch_clock(monkeypatch) as clock:

            def slow_recovery(
                *args: Any, **kwargs: Any
            ) -> _openai_batch_retry_dispatch.RetryPlan:
                nonlocal delayed
                plan = verify(*args, **kwargs)
                if not delayed:
                    delayed = True
                    # Spend more than the regular 30 seconds inside saved
                    # recovery, before collection or dispatch starts.
                    clock.advance(30 + 1 / 64)
                return plan

            monkeypatch.setattr(
                _openai_batch_retry_dispatch, "verify_retry_members", slow_recovery
            )
            return await native_batch.aretry_openai_batch(
                "001",
                store=store,
                bundle_id=bundle,
                retry_id="slow-recovery",
                options=BatchControlOptionsV1(deadline_seconds=30)
                if limit == "pass"
                else None,
                wait_seconds=30 if limit == "overall" else 120,
            )

    result = asyncio.run(run())
    assert delayed
    posts = [event for event in service.events() if event[0] == "POST"]
    if limit == "automatic":
        assert result.outcome == "ok"
        assert result.retried_requests == result.successful_requests == 1
        assert posts == POSTS * 3
    else:
        assert result.outcome == "partial"
        assert result.retried_requests == 0
        assert result.batch.unresolved_operations == 0
        assert posts == POSTS * 2


@pytest.mark.parametrize("max_requests", [1, 256], ids=["upload-bound", "row-bound"])
def test_study_retry_accepts_explicit_controls_within_saved_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_requests: int
) -> None:
    service, audit, _ = settled_study_retry_source(tmp_path, max_requests=max_requests)
    install_study_retry(monkeypatch, service)
    retry = partial(
        native_batch.retry_openai_batch,
        "001",
        store=tmp_path / "store",
        bundle_id=audit["manifest"]["bundle_id"],
        retry_id="explicit-controls",
        wait_seconds=30,
    )
    with pytest.raises(LifecycleError, match="control exceeds its bounds"):
        retry(options=BatchControlOptionsV1(max_result_rows=max_requests + 128))
    result = retry(
        options=BatchControlOptionsV1(max_io_steps=5_000, max_result_rows=max_requests)
    )
    assert result.outcome == "ok"
    assert result.retried_requests == result.successful_requests == 1
    assert [event for event in service.events() if event[0] == "POST"] == (
        POSTS * (3 if max_requests == 1 else 2)
    )


def test_study_retry_resumes_staged_selection_and_advances_partitioned_jobs(
    tmp_path: Path,
) -> None:
    from test_openai_original_waves_cli import expire_wave, named_audit
    from test_openai_original_waves_cli import prepare as prepare_waves

    saved, service, _ = prepare_waves(
        tmp_path,
        requests=4,
        reduced_jobs=False,
        legacy_envelope=False,
        stream_uploads=True,
        job_options=("--max-job-requests", "2"),
    )
    invoke = partial(cli, tmp_path, "batch", study=True)
    service.set("initial_status", "expired")
    invoke("submit", *saved, exit_code=3)
    failed = expire_wave(service, 1, count=2)
    invoke("collect", *saved, "--wait", exit_code=3)
    invoke("collect", *saved, "--wait", exit_code=3)
    invoke("resume", *saved, exit_code=3)
    failed += expire_wave(service, 2, count=2)
    invoke("collect", *saved, "--wait", exit_code=3)
    invoke("collect", *saved, "--wait")
    original = named_audit(tmp_path, saved)
    bundle = original["manifest"]["bundle_id"]
    parents = [
        row["preparation"] for row in records(companion(original, "members.jsonl"))
    ]
    assert {member["member_key"] for member in parents} == set(failed)
    with service.connect() as db:
        for parent in parents:
            uid = parent["request_uid"]
            child = semantic_digest(
                "batch-member-key-v1", ["001", uid, stable_id("attempt", "001", uid, 2)]
            )
            db.execute(
                "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                (child, parent["member_key"]),
            )
    service.set("initial_status", "completed")
    selector = tmp_path / "selected.txt"
    selector.write_text("".join(member["request_uid"] + "\n" for member in parents[:3]))
    command = ("retry", *saved, "--bundle-id", bundle, "--retry-id", "study-retry")
    selected = (*command, "--request-uid-file", str(selector))
    wait = ("--wait-seconds", "20")
    invoke(*selected, *wait, cut="after_openai_retry_prepared_page", exit_code=77)
    assert [event for event in service.events() if event[0] == "POST"] == POSTS * 2
    with ReadOnlyRepository(Path(saved[-1])) as repository:
        assert repository.summary("001").attempts == 6
    traffic = service.events()
    assert (
        cli(tmp_path, "results", "provenance", *saved, "--bundle-id", bundle)
        == original
    )
    assert service.events() == traffic
    invoke(*command, *wait, exit_code=2, error_category="validation")
    result = invoke(*selected, *wait)
    assert result["selected_requests"] == result["retried_requests"] == 3
    assert result["successful_requests"] == 3
    assert len(result["retry_shard_ids"]) == 2
    assert [event for event in service.events() if event[0] == "POST"] == POSTS * 4
    combined = named_audit(tmp_path, saved)
    jobs = records(companion(combined, "jobs.jsonl"))
    assert [job["preparation"]["member_count"] for job in jobs] == [2, 2, 2, 1]
    assert len(records(companion(combined, "members.jsonl"))) == 7
    traffic = service.events()
    assert (
        cli(tmp_path, "results", "provenance", *saved, "--bundle-id", bundle)
        == original
    )
    assert service.events() == traffic

    service.set("disputed_original_member", parents[-1]["member_key"])
    blocked = invoke(
        "retry",
        *saved,
        "--bundle-id",
        bundle,
        "--retry-id",
        "disputed-retry",
        "--request-uid",
        parents[-1]["request_uid"],
        *wait,
        cut="dispute_at_retry_forward",
        exit_code=1,
        error_category="execution",
    )
    assert blocked["batch"]["conflicts"] == 1
    assert blocked["retried_requests"] == 0
    assert [event for event in service.events() if event[0] == "POST"] == POSTS * 4


def test_study_retry_registers_25001_selected_uids_in_bounded_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_openai_original_waves_cli import prepare as prepare_waves

    from judgmentllm.execution import _openai_batch_retry_dispatch as retry
    from judgmentllm.execution.openai_batch_retry import (
        OpenAIBatchRetryRequest,
        OpenAIBatchRetrySelection,
    )
    from judgmentllm.persistence.native_batch import BATCH_METADATA_MAX_BYTES

    saved, service, prepared = prepare_waves(
        tmp_path,
        requests=1,
        reduced_jobs=False,
        legacy_envelope=False,
        job_options=("--max-job-requests", "25000"),
    )
    root = Path(saved[-1])
    seal = prepared["source_manifest_sha256"]
    candidates = tuple(
        OpenAIBatchRetryRequest(
            request_uid=f"request-{index:064x}",
            task_ids=(f"task-{index}",),
            original_attempt_id=f"attempt-{index}",
            member_key=f"{index:064x}",
            shard_id="synthetic-original",
            submission_id="synthetic-submission",
            reason="verified_expiration",
            failure_category="batch_expired",
        )
        for index in range(25_001)
    )
    selection = OpenAIBatchRetrySelection(
        run_id="001",
        bundle_id="b" * 64,
        audit_manifest_sha256="a" * 64,
        source_manifest_sha256=seal,
        requests=candidates,
    )
    command = retry.retry_command(
        "study-retry",
        selection.bundle_id,
        [candidate.request_uid for candidate in candidates],
    )

    # This test isolates durable selection from the separate installed wire
    # tests. Supply already verified candidates and their logical partition.
    def verified_partitions(
        *_: object,
    ) -> Iterator[list[tuple[OpenAIBatchRetryRequest, None]]]:
        yield [(candidate, None) for candidate in candidates[:25_000]]
        yield [(candidates[-1], None)]

    monkeypatch.setattr(retry, "_partition_retry_inputs", verified_partitions)

    def interrupt(stage: str, _identity: str) -> None:
        assert stage == "after_openai_retry_registration"
        raise InterruptedError

    with Repository(root) as repository, ExecutorOwnership(repository, "001") as owner:
        assert owner.owner is not None
        session = cast(
            OpenAIBatchSession,
            SimpleNamespace(
                repository=repository,
                run_id="001",
                token=owner.owner.token,
                budget=SimpleNamespace(remaining=lambda: None, scheduled=None),
                checkpoint=interrupt,
            ),
        )
        with pytest.raises(InterruptedError):
            retry._begin_registration(  # pyright: ignore[reportPrivateUsage]
                session, command, selection, candidates
            )

    with ReadOnlyRepository(root) as repository:
        reopened = retry.read_plan(repository, "001", command.retry_id)
        assert isinstance(reopened, retry.RegisteredRetryPreparation)
        assert retry.matches_retry_command(reopened, command)
        assert not reopened.complete and not retry.retry_jobs(reopened)
        assert tuple(job.count for job in reopened.preparation.selections) == (
            25_000,
            1,
        )
        offset = 0
        for job_index, job in enumerate(reopened.preparation.selections):
            for page_index, reference in enumerate(job.pages):
                page = retry._read_selection_page(  # pyright: ignore[reportPrivateUsage]
                    repository, reopened.preparation, job_index, page_index
                )
                assert len(page.candidates) <= 256
                assert page.candidates == candidates[offset : offset + reference.count]
                assert (
                    repository.get_registered_artifact(
                        "001", reference.sha256
                    ).byte_length
                    < BATCH_METADATA_MAX_BYTES
                )
                offset += reference.count
        assert offset == len(candidates)
        assert repository.summary("001").retry_operations == 1
        assert repository.summary("001").attempts == 1
    assert service.events() == []


def test_study_retry_uploads_an_individual_input_over_two_mib(tmp_path: Path) -> None:
    from test_openai_original_waves_cli import expire_wave, named_audit
    from test_openai_original_waves_cli import prepare as prepare_waves

    saved, service, _ = prepare_waves(
        tmp_path,
        requests=1,
        input_padding=1_048_576,
        reduced_jobs=False,
        legacy_envelope=False,
        stream_uploads=True,
        job_options=("--max-job-requests", "1"),
        timeout_seconds=90,
    )
    invoke = partial(cli, tmp_path, "batch", study=True, timeout_seconds=90)
    service.set("initial_status", "expired")
    invoke("submit", *saved)
    (old_key,) = expire_wave(service, 1, count=1)
    invoke("collect", *saved, "--wait", exit_code=3)
    invoke("collect", *saved, "--wait")
    original = named_audit(tmp_path, saved)
    (row,) = records(companion(original, "members.jsonl"))
    parent = row["preparation"]
    uid = parent["request_uid"]
    child_key = semantic_digest(
        "batch-member-key-v1", ["001", uid, stable_id("attempt", "001", uid, 2)]
    )
    with service.connect() as db:
        db.execute(
            "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
            (child_key, old_key),
        )
    service.set("initial_status", "completed")
    result = invoke(
        "retry",
        *saved,
        "--bundle-id",
        original["manifest"]["bundle_id"],
        "--retry-id",
        "study-retry",
        "--wait-seconds",
        "60",
    )
    assert result["retried_requests"] == result["successful_requests"] == 1
    assert len(service.file("file-input_2")[0]) > 2 * 1024**2
    assert_followup_upload(service, [row])
    assert [event for event in service.events() if event[0] == "POST"] == POSTS * 2


@pytest.mark.parametrize(
    "contents, extra, message",
    [
        pytest.param(None, (), "requires a readable regular file", id="missing"),
        pytest.param(
            "directory", (), "requires a readable regular file", id="directory"
        ),
        pytest.param(b"", (), "requires one original request UID per line", id="empty"),
        pytest.param(
            b"\xef\xbb\xbfrequest-" + b"0" * 64,
            (),
            "requires one original request UID per line",
            id="bom",
        ),
        pytest.param(
            b"request-" + b"a" * 64 + b"\n\n",
            (),
            "requires one original request UID per line",
            id="blank-line",
        ),
        pytest.param(
            b"request-" + b"a" * 64 + b"\r",
            (),
            "requires one original request UID per line",
            id="bare-cr",
        ),
        pytest.param(
            b"synthetic-malformed-record\x00\xff",
            (),
            "requires one original request UID per line",
            id="malformed",
        ),
        pytest.param(
            (b"request-" + b"b" * 64 + b"\n") * 2,
            (),
            "contains duplicate request UIDs",
            id="duplicate-uid",
        ),
        pytest.param(
            None, ("--request-uid", "request-" + "b" * 64), "mixed", id="mixed-options"
        ),
        pytest.param(
            None, ("--request-uid-file", "other.txt"), "mixed", id="repeated-file"
        ),
        pytest.param("oversize", (), "exceeds 1212416 bytes", id="byte-limit"),
        pytest.param(
            "too-many", (), "accepts at most 16384 request UIDs", id="count-limit"
        ),
    ],
)
def test_installed_retry_rejects_invalid_selector_file(
    tmp_path: Path,
    contents: bytes | str | None,
    extra: tuple[str, ...],
    message: str,
) -> None:
    selector = tmp_path / "private selection.txt"
    store = tmp_path / "absent-store"
    if isinstance(contents, bytes):
        selector.write_bytes(contents)
    elif contents == "directory":
        selector.mkdir()
    elif contents == "oversize":
        with selector.open("wb") as stream:
            stream.truncate(1_212_417)
    elif contents == "too-many":
        selector.write_bytes(
            b"".join(f"request-{i:064x}\n".encode() for i in range(16_385))
        )
    cli(
        tmp_path,
        "batch",
        "retry",
        "--run",
        "001",
        "--store",
        str(store),
        "--bundle-id",
        "0" * 64,
        "--retry-id",
        "retry-001",
        "--request-uid-file",
        str(selector),
        *extra,
        exit_code=2,
        error_category="validation",
        error_message=(
            "Provide --request-uid-file once and without --request-uid"
            if message == "mixed"
            else f"--request-uid-file {message}"
        ),
    )
    assert not store.exists()


@pytest.mark.parametrize("selected", [False, True], ids=["all", "selected"])
def test_installed_retry_exact_members_usage_and_named_audits(
    tmp_path: Path, selected: bool
):
    store, service, saved, invoke, audit, expired = expire_original(
        tmp_path, mixed=True
    )
    bundle = audit["manifest"]["bundle_id"]
    seal = audit["manifest"]["cut"]["source_manifest_sha256"]
    proof = read_direct_create_proof(tmp_path, store, service, seal)
    selection = expired[:1] if selected else expired
    retry_args = ("retry", *saved, "--bundle-id", bundle, "--retry-id", "retry-001")
    success, *_ = records(companion(audit, "members.jsonl"))
    baseline = service.events()
    inspected = invoke("retry", *saved, "--bundle-id", bundle, "--inspect", key="")
    assert [row["reason"] for row in inspected["requests"]] == [
        "successful",
        "verified_expiration",
        "verified_expiration",
    ]
    assert service.events() == baseline
    invoke(
        *retry_args,
        "--request-uid",
        success["preparation"]["request_uid"],
        "--request-uid",
        expired[0]["preparation"]["request_uid"],
        exit_code=2,
        error_category="validation",
    )
    assert [
        event for event in service.events()[len(baseline) :] if event[0] == "POST"
    ] == []
    selector = tmp_path / "réessai selection.txt"
    file_args = ("--request-uid-file", str(selector))
    if selected:
        selected_uid = selection[0]["preparation"]["request_uid"]
        selector.write_bytes(
            b"".join(f"request-{index:064x}\r\n".encode() for index in range(16_384))
        )
        # The full sealed ceiling crosses the installed launcher with short argv.
        # Its synthetic UIDs reach the existing dispatch eligibility check.
        invoke(
            *retry_args,
            *file_args,
            exit_code=2,
            error_category="validation",
            error_message="OpenAI Batch retry requires verified expiration for every selected request",
        )
        assert [event for event in service.events() if event[0] == "POST"] == POSTS
        selector.write_bytes(selected_uid.encode("ascii"))
        inspected = invoke(
            "retry", *saved, "--bundle-id", bundle, "--inspect", *file_args, key=""
        )
        assert [row["request_uid"] for row in inspected["requests"]] == [selected_uid]
        retry_args += ("--request-uid", selected_uid)
        submission = (*retry_args[:-2], *file_args)
    else:
        submission = retry_args
    submitted = invoke(*submission, "--progress-jsonl", cut="rotate_retry_credential")
    assert submitted["eligible_requests"] == 2
    assert submitted["retry_id"] == "retry-001"
    assert (
        submitted["selected_requests"]
        == submitted["retried_requests"]
        == len(selection)
    )
    assert submitted["successful_requests"] == 0
    assert submitted["remaining_failed_requests"] == len(selection)
    assert submitted["source_manifest_sha256"] == seal
    assert submitted["create_receipt"]["remote_id"] == "batch_2"
    assert_followup_upload(service, selection)
    if selected:
        selector.write_bytes(expired[1]["preparation"]["request_uid"].encode("ascii"))
        invoke(
            *submission,
            exit_code=2,
            error_category="validation",
            error_message="OpenAI Batch retry ID is bound to a different selection",
        )
        selector.unlink()

    invoke("resume", *saved, exit_code=3, error_category="partial_completion")
    invoke("resume", *saved)
    repeated = invoke(*retry_args)
    assert repeated["retry_shard_id"] == submitted["retry_shard_id"]
    assert repeated["create_receipt"] == submitted["create_receipt"]
    assert repeated["successful_requests"] == len(selection)
    assert repeated["remaining_failed_requests"] == 0
    assert read_direct_create_proof(tmp_path, store, service, seal) == proof
    assert [event for event in service.events() if event[0] == "POST"] == POSTS * 2
    with ReadOnlyRepository(store) as repository:
        summary = repository.summary("001")
        assert summary.logical_completed_tasks == (1 + len(selection)) * 12
        assert summary.attempts == 3 + len(selection)

    after = cli(tmp_path, "results", "provenance", *saved)
    same = cli(tmp_path, "results", "provenance", *saved, "--bundle-id", bundle)
    assert same["manifest"] == audit["manifest"]
    reopened = cli(
        tmp_path,
        "results",
        "provenance",
        *saved,
        "--bundle-id",
        after["manifest"]["bundle_id"],
    )
    assert reopened["manifest"] == after["manifest"]
    members = records(companion(after, "members.jsonl"))
    assert len(members) == 3 + len(selection)
    for child, parent in zip(members[3:], selection, strict=True):
        assert (
            child["preparation"]["request_uid"] == parent["preparation"]["request_uid"]
        )
        assert child["preparation"]["parent_receipt_sha256"]
        assert child["preparation"]["payload"] == parent["preparation"]["payload"]
    observations = [row["evidence"] for row in members]
    assert len(
        {evidence["identity"]["observation_id"] for evidence in observations}
    ) == len(members)
    assert sum(
        evidence["usage"]["input_tokens"] is not None for evidence in observations
    ) == 1 + len(selection)


@pytest.mark.parametrize(
    "boundary",
    [
        "after_openai_retry_attempts",
        "upload-receipt",
        "create-receipt",
        "lost-upload",
        "lost-create",
    ],
)
def test_installed_retry_recovery_and_original_account(tmp_path: Path, boundary: str):
    store, service, saved, invoke, audit, expired = expire_original(tmp_path)
    args = (
        "retry",
        *saved,
        "--bundle-id",
        audit["manifest"]["bundle_id"],
        "--retry-id",
        "retry-001",
    )
    interrupted = None
    if boundary.startswith("lost-"):
        loss = "lose_" + boundary.removeprefix("lost-") + "_ack"
        service.set(loss, True)
        interrupted = invoke(*args, exit_code=3, error_category="partial_completion")
        assert (
            interrupted["retried_requests"] == 0 and "create_receipt" not in interrupted
        )
        service.set(loss, False)
    else:
        invoke(*args, cut=boundary, exit_code=77)
    before = service.events()
    rejected = invoke(
        *args,
        key="synthetic-replacement-key",
        exit_code=2,
        error_category="retry_account_unverified",
        full_envelope=True,
    )
    assert rejected["error"]["retryable"] is False
    assert service.events()[len(before) :] == [("LOOKUP", "openai")]
    with ReadOnlyRepository(store) as repository:
        assert repository.summary("001").attempts == 2
    if boundary == "lost-create":
        assert interrupted is not None
        invoke(
            *args[:-1], "different-retry-id", exit_code=2, error_category="validation"
        )
        service.set("incomplete_batch_listing", True)
        unresolved = invoke(*args, exit_code=3, error_category="partial_completion")
        assert unresolved["retry_shard_id"] == interrupted["retry_shard_id"]
        assert "create_receipt" not in unresolved
        assert [event for event in service.events() if event[0] == "POST"] == POSTS * 2
        service.set("incomplete_batch_listing", False)

    result = invoke(*args)
    assert result["create_receipt"]["remote_id"] == "batch_2"
    assert_followup_upload(service, expired)
    assert [event for event in service.events() if event[0] == "POST"] == POSTS * 2
    invoke("resume", *saved, exit_code=3, error_category="partial_completion")
    invoke("resume", *saved)
    assert invoke(*args)["successful_requests"] == 1


@pytest.mark.parametrize("kind", ["stop", "cancel_all"])
def test_installed_retry_honors_durable_stop_after_attempt_registration(
    tmp_path: Path, kind: Literal["stop", "cancel_all"]
):
    store, service, saved, invoke, audit, _ = expire_original(tmp_path)
    args = (
        "retry",
        *saved,
        "--bundle-id",
        audit["manifest"]["bundle_id"],
        "--retry-id",
        "retry-001",
    )
    invoke(*args, cut="after_openai_retry_attempts", exit_code=77)
    with Repository(store) as repository, ExecutorOwnership(repository, "001"):
        traffic = service.events()
        invoke(
            *args,
            exit_code=1,
            error_category="execution",
            error_message="run executor ownership is unavailable",
        )
        assert service.events() == traffic
        put(
            repository,
            "001",
            BatchStopV1(run_id="001", kind=kind),
            reference=f"batch/{kind}.json",
        )
    invoke(*args, exit_code=2, error_category="validation")
    assert [event for event in service.events() if event[0] == "POST"] == POSTS


def test_installed_retry_revalidates_current_dispute_at_forward(tmp_path: Path) -> None:
    store, service, saved, invoke, audit, expired = expire_original(tmp_path)
    args = (
        "retry",
        *saved,
        "--bundle-id",
        audit["manifest"]["bundle_id"],
        "--retry-id",
        "retry-001",
    )
    service.set("disputed_original_member", expired[0]["preparation"]["member_key"])
    blocked = invoke(
        *args,
        cut="dispute_at_retry_forward",
        exit_code=3,
        error_category="partial_completion",
    )
    assert blocked["batch"]["unresolved_operations"] == 1
    assert [event for event in service.events() if event[0] == "POST"] == POSTS
    with ReadOnlyRepository(store) as repository:
        assert repository.summary("001").attempts == 2
        assert (
            repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE kind='conflict' AND entity_id=?",
                (expired[0]["preparation"]["member_key"],),
            ).fetchone()
            is not None
        )
    inspected = invoke(
        "retry",
        *saved,
        "--bundle-id",
        audit["manifest"]["bundle_id"],
        "--inspect",
        key="",
    )
    assert inspected["requests"][0]["reason"] == "superseded"


@pytest.mark.r_interop
def test_r_reads_retry_attempts_and_usage_from_comparative_batch(
    tmp_path: Path,
) -> None:
    store, _, service = prepare_comparative(tmp_path, MODELS[0], capture="minimal")
    saved = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    service.set("initial_status", "expired")
    invoke("submit", *saved)
    original = cli(tmp_path, "results", "provenance", *saved)
    members = records(companion(original, "members.jsonl"))
    expired = members[:2]
    keys = [r["preparation"]["member_key"] for r in expired]
    output = b"".join(
        line
        for line in service.file("file-output_1")[0].splitlines(keepends=True)
        if json.loads(line)["custom_id"] not in keys
    )
    errors = b"".join(error_row(key, "batch_expired") for key in keys)
    service.file("file-output_1", body=output, declared=len(output))
    service.file("file-error_1", body=errors, declared=len(errors))
    invoke("resume", *saved, exit_code=3, error_category="partial_completion")
    invoke("resume", *saved)
    cut = cli(tmp_path, "results", "provenance", *saved)
    with service.connect() as db:
        for parent in expired:
            member = parent["preparation"]
            request = member["request_uid"]
            child = semantic_digest(
                "batch-member-key-v1",
                [
                    "001",
                    request,
                    stable_id("attempt", "001", request, 2),
                ],
            )
            db.execute(
                "INSERT INTO outputs SELECT ?,text FROM outputs WHERE member=?",
                (child, member["member_key"]),
            )
    service.set("initial_status", "completed")
    invoke(
        "retry",
        *saved,
        "--bundle-id",
        cut["manifest"]["bundle_id"],
        "--retry-id",
        "r-retry",
    )
    invoke("resume", *saved, exit_code=3, error_category="partial_completion")
    invoke("resume", *saved)
    final = cli(tmp_path, "results", "provenance", *saved)
    crosswalk = invoke(
        "crosswalk",
        *saved,
        "--file",
        "--bundle-id",
        final["manifest"]["bundle_id"],
        full_envelope=True,
    )
    path = crosswalk["artifacts"]["crosswalk"]
    rscript = shutil.which("Rscript")
    assert rscript is not None
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            args <- commandArgs(trailingOnly = TRUE)
            read_rows <- function(path) lapply(readLines(path), jsonlite::fromJSON)
            crosswalk <- read_rows(args[[1]])
            members <- read_rows(args[[2]])
            results <- read_rows(args[[3]])
            attempts <- vapply(crosswalk, function(x) x$attempt_id, "")
            stopifnot(length(attempts) == length(unique(attempts)))
            stopifnot(length(attempts) == as.integer(args[[4]]) + 2L)
            stopifnot(setequal(attempts, vapply(results, function(x) x$attempt_id, "")))
            for (child in Filter(function(x) x$attempt_number == 2L, crosswalk)) {
                parent <- Filter(function(x) x$request_uid == child$request_uid &&
                    x$attempt_number == 1L, crosswalk)[[1]]
                stopifnot(identical(parent$original_order, child$original_order))
                stopifnot(identical(parent$presented_order, child$presented_order))
                p <- Filter(function(x) x$attempt_id == parent$attempt_id, results)[[1]]
                c <- Filter(function(x) x$attempt_id == child$attempt_id, results)[[1]]
                stopifnot(p$status == "errored", c$status == "complete")
            }
            physical <- lapply(members, function(x) x$evidence)
            ids <- vapply(physical, function(x) x$identity$observation_id, "")
            stopifnot(length(ids) == length(unique(ids)))
            reported <- Filter(function(x) !is.null(x$usage$input_tokens), physical)
            stopifnot(length(reported) == as.integer(args[[4]]))
            stopifnot(sum(vapply(reported, function(x) x$usage$input_tokens, 0L)) ==
                20L * as.integer(args[[4]]))
        """,
            path,
            str(companion(final, "members.jsonl")),
            str(companion(final, "results.jsonl")),
            str(len(members)),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert [event for event in service.events() if event[0] == "POST"] == POSTS * 2
