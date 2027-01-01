"""Installed native ordinary Responses with synthetic SDK transport."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, tzinfo
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from openai_batch_fixture import Service, install, specification
from test_managed_decisions_cut import private_directory as private_directory
from test_openai_batch_retry_selection import error_row
from test_openai_comparative_batch_cli import study_config
from test_openai_original_waves_cli import POSTS, posts, prepare
from test_openai_responses_batch_study import cli

from judgmentllm import native_batch
from judgmentllm.batch_cli import _batch_status_summary  # pyright: ignore[reportPrivateUsage]
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchMemberReceiptV1,
    BatchMockOptions,
    OpenAIJobOptionsV1,
    OpenAIOrdinaryPartitionV1,
)
from judgmentllm.execution import _batch_processing
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    collect_batch,
    export_batch_crosswalk,
    export_batch_provenance,
    export_batch_rubric_schedule,
    export_batch_terminal_outcomes,
    get_batch_crosswalk,
    inspect_openai_batch_retry,
    managed_batch_retry,
    prepare_batch,
    resume_batch,
    retry_openai_batch,
    submit_batch,
)
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.planning import stable_id
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter


def test_managed_original_only_wait_keeps_existing_identity(
    private_directory: Path,
) -> None:
    selection, service, _ = prepare(
        private_directory,
        requests=2,
        expected_jobs=1,
        reduced_jobs=False,
        legacy_envelope=False,
        managed_catalog=True,
        job_options=("--max-job-requests", "2"),
    )
    invoke = partial(cli, private_directory, "batch", study=True)
    submitted = invoke("submit", *selection)
    original_job = submitted["original_jobs"][0]["acceptance"]
    rejected = invoke(
        "collect",
        *selection,
        "--wait",
        "--original-only",
        "--advance-waves",
        full_envelope=True,
        exit_code=2,
    )
    assert rejected["status"] == "error" and posts(service) == POSTS
    result = invoke("collect", *selection, "--wait", "--original-only")
    assert result["original_jobs"][0]["acceptance"] == original_job
    assert result["batch"]["missing_members"] == 0
    assert posts(service) == POSTS


@pytest.mark.parametrize("grouped", [False, True], ids=["independent", "grouped"])
def test_managed_responses_resumes_at_request_id_with_9_nibble(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, grouped: bool
) -> None:
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    trait_count = 2 if grouped else 1
    config = specification(
        private_directory, responses=3, traits=trait_count, explanations=grouped
    ).model_dump(mode="json")
    if grouped:
        config["model"] = "gpt-6.1-terra"
        config["prompt"]["output_order"] = "scores_first"
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["generation"] = {"max_output_tokens": 1024}
    traits = config["rubric"]["traits"]
    answer = {
        "scores": [
            {
                "trait_id": trait["trait_id"],
                "category_label": trait["levels"][0]["label"],
            }
            for trait in traits
        ]
    }
    if grouped:
        answer["explanations"] = [
            {"trait_id": trait["trait_id"], "text": "Synthetic rationale."}
            for trait in traits
        ]
    spec = private_directory / "spec.json"
    spec.write_text(json.dumps(config), encoding="utf-8")
    service = Service(private_directory / "synthetic.sqlite")
    service.set("stream_uploads", True)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    prepare_batch(
        spec,
        store=catalog.root,
        run_id="responses",
        openai_job_options=OpenAIJobOptionsV1(max_requests=3),
    )
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        members = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members"
        )
        ledger.executemany(
            "INSERT INTO outputs VALUES (?,?)",
            [(row[0], json.dumps(answer)) for row in members],
        )
    submitted = submit_batch("responses", store=catalog.root)
    assert submitted.batch.accepted_jobs == 1
    output_id = "file-output_1"
    first, second, third = service.file(output_id)[0].splitlines(keepends=True)
    row = json.loads(second)
    row["response"]["request_id"] = "01234567-89ab-9cde-8fab-0123456789ab"
    row["response"]["body"]["output"].insert(
        0, {"id": "rs_synthetic", "type": "reasoning", "summary": []}
    )
    source = first + canonical_bytes(row) + b"\n" + third
    service.file(output_id, body=source, declared=len(source))

    def receipts() -> tuple[BatchMemberReceiptV1, ...]:
        with authority_repository(catalog, read_only=True) as repository:
            return tuple(
                BatchMemberReceiptV1.model_validate_json(raw)
                for (raw,) in repository.connection.execute(
                    "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
                )
            )

    partial = collect_batch(
        "responses",
        store=catalog.root,
        original_only=True,
        options=BatchControlOptionsV1(max_result_rows=1),
    )
    assert partial.batch.missing_members == 2
    (first_receipt,) = receipts()
    finished = resume_batch("responses", store=catalog.root, original_only=True)
    assert finished.batch.accepted_jobs == 1
    assert finished.batch.missing_members == finished.batch.unresolved_operations == 0
    assert finished.run_status == "completed"
    assert submitted.original_jobs and finished.original_jobs
    accepted = submitted.original_jobs[0].acceptance
    assert accepted is not None and finished.original_jobs[0].acceptance == accepted
    admitted = receipts()
    assert len(admitted) == 3 and admitted[0] == first_receipt
    assert {
        (item.usage.input_tokens, item.usage.output_tokens) for item in admitted
    } == {(20, 10)}
    assert len({item.usage.attempt_id for item in admitted}) == 3
    assert {item.identity.submission_id for item in admitted} == {
        accepted.submission_id
    }
    with authority_repository(catalog, read_only=True) as repository:
        results = tuple(repository.iter_results("responses"))
    assert len(results) == 3 * trait_count
    assert all(result.status == "complete" for result in results)
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ]


@pytest.mark.parametrize(
    "comparative,capture,lose_create,expire,provider_capacity",
    [
        (False, "minimal", False, 0, False),
        (True, "minimal", False, 0, False),
        (False, "full", False, 0, False),
        (True, "full", False, 0, False),
        pytest.param(False, "minimal", True, 0, False, id="unknown-create"),
        pytest.param(True, "minimal", False, 1, False, id="comparative-expired-retry"),
        pytest.param(False, "full", False, 1, False, id="wave-expired-retry"),
        pytest.param(False, "full", False, 3, False, id="two-expired-retry-waves"),
        pytest.param(False, "full", False, 0, "all", id="provider-capacity-rubric"),
        pytest.param(True, "full", False, 0, "all", id="provider-capacity-comparative"),
        pytest.param(False, "full", False, 0, "cache-on", id="cache-on-rubric"),
        pytest.param(False, "full", False, 0, "two", id="queue-allowance-rubric"),
        pytest.param(True, "full", False, 0, "two", id="queue-allowance-comparative"),
        pytest.param(False, "full", False, 0, "rate", id="job-creation-rate"),
        pytest.param(False, "full", False, 0, "queue-limit", id="legacy-queue-limit"),
        pytest.param(
            False, "full", False, 0, "pressure", id="provider-create-pressure"
        ),
        pytest.param(
            False, "full", False, 0, "later-pressure", id="pressure-after-acceptance"
        ),
    ],
)
def test_managed_ordinary_openai_collects_and_advances_only_explicitly(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
    capture: str,
    lose_create: bool,
    expire: int,
    provider_capacity: bool | str,
) -> None:
    root = private_directory
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    if comparative:
        config = study_config("gpt-6-luna")
        items = root / "items.jsonl"
        items.write_text(
            '{"item_id":"001","text":"First synthetic essay."}\n'
            '{"item_id":"002","text":"Second synthetic essay."}\n',
            encoding="utf-8",
        )
        pairs = root / "pairs.jsonl"
        pairs.write_text(
            "".join(
                json.dumps(
                    {
                        "pair_id": "01",
                        "pair_uid": f"{index:03d}",
                        "trait_id": "01",
                        "left_item_id": "001",
                        "right_item_id": "002",
                        "presented_order": ["002", "001"]
                        if index % 2
                        else ["001", "002"],
                    }
                )
                + "\n"
                for index in (1, 2, 3)
            ),
            encoding="utf-8",
        )
        config["input"] = {"path": str(items), "format": "jsonl"}
        config["pairs"] = {"path": str(pairs), "format": "jsonl"}
        config["criteria"] = [
            {"trait_id": "01", "name": "Quality", "description": "Compare"}
        ]
        answer = {"winner_id": "essay_01"}
        config["capture"] = capture
    else:
        config = specification(root, capture=capture, responses=3).model_dump(
            mode="json"
        )
        config["prompt"].update(
            structured_output="native", native_mechanism="openai.responses.text.format"
        )
        config["generation"] = {"max_output_tokens": 1024}
        trait = config["rubric"]["traits"][0]
        answer = {
            "scores": [
                {
                    "trait_id": trait["trait_id"],
                    "category_label": trait["levels"][0]["label"],
                }
            ]
        }
    spec = root / "spec.json"
    if provider_capacity == "cache-on":
        config["execution"]["cache_policy"] = "explicit"
        config["prompt"]["cache_breakpoints"] = [{"after": "assessment"}]
    if provider_capacity in ("two", "later-pressure"):
        config["execution"]["batch_capacity"] = {"basis": "available", "amount": 16_384}
    spec.write_text(json.dumps(config), encoding="utf-8")
    service = Service(root / "synthetic.sqlite")
    service.set("stream_uploads", True)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    if provider_capacity == "rate":
        monkeypatch.setattr(_batch_processing, "OPENAI_CREATES_PER_HOUR", 2)
    jobs = 3 if provider_capacity else 2 if capture == "full" else 1
    if not provider_capacity:

        def preserve_legacy_admission(
            partition: OpenAIOrdinaryPartitionV1,
        ) -> OpenAIOrdinaryPartitionV1:
            return partition

        monkeypatch.setattr(
            OpenAIOrdinaryPartitionV1,
            "with_provider_capacity",
            preserve_legacy_admission,
        )
    assert (
        prepare_batch(
            spec,
            store=catalog.root,
            run_id="ordinary",
            openai_job_options=OpenAIJobOptionsV1(
                max_requests=1 if provider_capacity else 2,
                queue_input_tokens=32_768
                if provider_capacity == "queue-limit"
                else None,
            )
            if jobs > 1
            else None,
        ).batch.jobs
        == jobs
    )
    if comparative:
        inline = get_batch_crosswalk("ordinary", store=catalog.root)
        streamed = export_batch_crosswalk("ordinary", store=catalog.root)
        assert streamed.source_manifest_sha256 == inline.source_manifest_sha256
        assert streamed.row_count == len(inline.rows) == 3
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        rows = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members"
        )
        ledger.executemany(
            "INSERT INTO outputs VALUES (?,?)",
            [(row[0], json.dumps(answer)) for row in rows],
        )

    assert collect_batch("ordinary", store=catalog.root).batch.accepted_jobs == 0
    with pytest.raises(LifecycleError, match="qualified provider controller"):
        submit_batch("ordinary", store=catalog.root, use_frozen_snapshot=True)
    with pytest.raises(LifecycleError, match="qualified provider controller"):
        submit_batch("ordinary", store=catalog.root, mock=BatchMockOptions())
    assert service.events() == []
    if provider_capacity == "two":
        prepare_batch(
            spec,
            store=catalog.root,
            run_id="available-peer",
            openai_job_options=OpenAIJobOptionsV1(max_requests=1),
        )
    if lose_create:
        service.set("lose_create_ack", True)
        first = submit_batch("ordinary", store=catalog.root)
        assert first.batch.accepted_jobs == 0 and first.batch.unresolved_operations == 1
        activity = service.events()
        assert activity == [("POST", "/v1/files"), ("POST", "/v1/batches")]
        monkeypatch.delenv("OPENAI_API_KEY")
        assert submit_batch("ordinary", store=catalog.root) == first
        assert (
            resume_batch("ordinary", store=catalog.root).batch.unresolved_operations
            == 1
        )
        assert service.events() == activity
        return
    if expire:
        service.set("initial_status", "expired")
    elif provider_capacity:
        service.set("initial_status", "in_progress")
    if provider_capacity == "pressure":
        service.set("reject_create_for_capacity", True)
        partial = submit_batch("ordinary", store=catalog.root)
        assert partial.outcome == "partial"
        assert partial.batch.accepted_jobs == 0
        assert partial.batch.unresolved_operations == 1
        (pressure,) = partial.provider_pressure
        assert pressure.http_status == 429 and pressure.operation == "create"
        message = "\n".join(_batch_status_summary(partial))
        assert (
            "rate-limit response" in message
            and "Acceptance remains uncertain" in message
        )
        service.set("reject_create_for_capacity", False)
        assert submit_batch("ordinary", store=catalog.root).batch.accepted_jobs == 0
        assert service.events() == [("POST", "/v1/files"), ("POST", "/v1/batches")]
        return
    accepted = submit_batch("ordinary", store=catalog.root)
    if provider_capacity:
        admitted = 3 if provider_capacity in ("all", "queue-limit", "cache-on") else 2
        assert accepted.batch.accepted_jobs == admitted
        assert (
            service.events()
            == [("POST", "/v1/files"), ("POST", "/v1/batches")] * admitted
        )
        if provider_capacity == "queue-limit":
            capacity = accepted.processing_capacity
            assert capacity is not None and capacity.basis == "total"
            assert capacity.amount == 26_214 and capacity.known_reserved == 24_576
            assert accepted.original_progress is not None
            assert not accepted.original_progress.previously_capacity_deferred
            message = "\n".join(_batch_status_summary(accepted))
            assert (
                "Known local reservations: 24576. Known local remaining: 1638."
                in message
            )
        if provider_capacity in ("two", "later-pressure"):
            if provider_capacity == "two":
                before = service.events()
                for peer in ("available-peer", "total-peer"):
                    if peer == "total-peer":
                        config["execution"]["batch_capacity"]["basis"] = "total"
                        peer_config = root / "peer.json"
                        peer_config.write_text(json.dumps(config), encoding="utf-8")
                        prepare_batch(
                            peer_config,
                            store=catalog.root,
                            run_id=peer,
                            openai_job_options=OpenAIJobOptionsV1(max_requests=1),
                        )
                    deferred = submit_batch(peer, store=catalog.root)
                    assert (
                        deferred.batch.accepted_jobs
                        == deferred.batch.unresolved_operations
                        == 0
                    )
                    assert deferred.original_progress is not None
                    assert deferred.original_progress.previously_capacity_deferred == 1
                    assert deferred.processing_capacity is not None
                    assert deferred.processing_capacity.known_remaining is None
                assert service.events() == before
                waits = 0

                async def settle_accepted(_seconds: float) -> None:
                    nonlocal waits
                    waits += 1
                    assert waits == 1, (
                        "collect-only wait continued after both accepted jobs settled"
                    )
                    with service.connect() as ledger:
                        ledger.execute(
                            "UPDATE jobs SET body=json_set(body,'$.status','completed')"
                        )

                with monkeypatch.context() as patch:
                    patch.setattr(native_batch, "sleep", settle_accepted)
                    partial = collect_batch(
                        "ordinary", store=catalog.root, wait=True, wait_seconds=60
                    )
                assert waits == 1
                assert partial.outcome == "partial"
                assert partial.batch.accepted_jobs == 2
                assert partial.batch.missing_members == 1
                assert partial.batch.unresolved_operations == 0
                assert partial.batch.accepted_collection_pending is False
                assert partial.original_progress is not None
                assert partial.original_progress.unsubmitted == 1
                assert (
                    partial.original_jobs is not None
                    and accepted.original_jobs is not None
                )
                assert [job.acceptance for job in partial.original_jobs] == [
                    job.acceptance for job in accepted.original_jobs
                ]
                assert posts(service) == POSTS * 2
                activity = service.events()
                cut = export_batch_provenance("ordinary", store=catalog.root)
                assert cut.manifest.cut.member_receipt_count == 2
                assert cut.manifest.cut.result_high_water_mark == 2
                assert (
                    export_batch_provenance(
                        "ordinary", store=catalog.root, bundle_id=cut.manifest.bundle_id
                    ).manifest
                    == cut.manifest
                )
                assert service.events() == activity
            release_start = len(service.events())
            with service.connect() as ledger:
                job = json.loads(
                    ledger.execute(
                        "SELECT body FROM jobs WHERE id='batch_2'"
                    ).fetchone()[0]
                )
                job["status"] = "completed"
                ledger.execute(
                    "UPDATE jobs SET body=? WHERE id='batch_2'", (json.dumps(job),)
                )
            if provider_capacity == "later-pressure":
                service.set("reject_create_for_capacity", True)
            # Releasing a processing allowance requires a terminal provider
            # status. Scientific result collection can happen later.
            advanced = collect_batch(
                "ordinary",
                store=catalog.root,
                wait=True,
                wait_seconds=4,
                advance_waves=True,
            )
            if provider_capacity == "later-pressure":
                assert advanced.batch.accepted_jobs == 2
                assert advanced.batch.unresolved_operations == 1
                assert advanced.provider_pressure[0].operation == "create"
                assert advanced.original_progress is not None
                assert advanced.original_progress.observed_terminal == 1
                with service.connect() as ledger:
                    job = json.loads(
                        ledger.execute(
                            "SELECT body FROM jobs WHERE id='batch_1'"
                        ).fetchone()[0]
                    )
                    job["status"] = "completed"
                    ledger.execute(
                        "UPDATE jobs SET body=? WHERE id='batch_1'", (json.dumps(job),)
                    )
                settled = collect_batch(
                    "ordinary", store=catalog.root, wait=True, wait_seconds=4
                )
                assert settled.batch.accepted_jobs == 2
                assert not settled.batch.accepted_collection_pending
                assert settled.batch.missing_members == 1
                assert settled.batch.unresolved_operations == 1
                assert service.events().count(("POST", "/v1/batches")) == 3
                return
            assert advanced.batch.accepted_jobs == 3
            events = service.events()
            third_create = [
                i for i, event in enumerate(events) if event == ("POST", "/v1/batches")
            ][2]
            assert not any(
                path.endswith("/content")
                for _, path in events[release_start:third_create]
            )
        if provider_capacity == "rate":
            assert accepted.processing_capacity is None
            assert "recorded local capacity deferral: 1" in "\n".join(
                _batch_status_summary(accepted)
            )
            assert (
                submit_batch("ordinary", store=catalog.root).batch.accepted_jobs
                == admitted
            )
            assert service.events().count(("POST", "/v1/files")) == admitted

            class NextHour(datetime):
                @classmethod
                def now(cls, tz: tzinfo | None = UTC) -> datetime:
                    return datetime.now(tz) + timedelta(hours=1, seconds=1)

            monkeypatch.setattr(_batch_processing, "datetime", NextHour)
            assert submit_batch("ordinary", store=catalog.root).batch.accepted_jobs == 3
            assert service.events().count(("POST", "/v1/batches")) == 3
        return
    assert accepted.batch.accepted_jobs == 1 and accepted.create_receipt is not None

    def expire_members(ordinal: int, all_members: bool) -> None:
        original = service.file(f"file-output_{ordinal}")[0].splitlines(keepends=True)
        failed = original if all_members else original[-1:]
        output = b"" if all_members else b"".join(original[:-1])
        errors = b"".join(
            error_row(json.loads(line)["custom_id"], "batch_expired") for line in failed
        )
        service.file(f"file-output_{ordinal}", body=output, declared=len(output))
        service.file(f"file-error_{ordinal}", body=errors, declared=len(errors))

    if expire:
        expire_members(1, expire == 3)
        if expire == 1:
            service.set("initial_status", "completed")
    first = collect_batch(
        "ordinary", store=catalog.root, options=BatchControlOptionsV1(max_result_rows=1)
    )
    assert first.batch.missing_members == 2
    with monkeypatch.context() as changed:
        changed.setenv("OPENAI_API_KEY", "another-synthetic-key")
        before = service.events()
        with pytest.raises(LifecycleError, match="original credential"):
            collect_batch("ordinary", store=catalog.root)
        assert service.events() == before
    second = resume_batch("ordinary", store=catalog.root)
    assert second.batch.accepted_jobs == 1
    if jobs == 2:
        assert second.batch.missing_members == 1
        if expire == 3:
            advanced = submit_batch("ordinary", store=catalog.root)
            expire_members(2, True)
            service.set("initial_status", "completed")
        else:
            advanced = collect_batch(
                "ordinary",
                store=catalog.root,
                wait=True,
                wait_seconds=5,
                advance_waves=True,
            )
        assert advanced.batch.accepted_jobs == 2
    finished = collect_batch("ordinary", store=catalog.root)
    assert finished.run_status == ("partial" if expire else "completed")
    assert finished.batch.missing_members == 0
    if comparative:
        audit = export_batch_provenance("ordinary", store=catalog.root)
        named = export_batch_crosswalk(
            "ordinary", store=catalog.root, bundle_id=audit.manifest.bundle_id
        )
        assert named.audit is not None and named.audit.cut == audit.manifest.cut
        assert named.row_count == 3
    if not comparative:
        audit = export_batch_provenance("ordinary", store=catalog.root)
        audit_sha256 = bytes_digest(canonical_bytes(audit.manifest))
        output = root / "verified-schedule"
        output.mkdir()
        projected = export_batch_rubric_schedule(
            "ordinary",
            store=catalog.root,
            destination=output,
            bundle_id=audit.manifest.bundle_id,
            source_manifest_sha256=audit.manifest.cut.source_manifest_sha256,
            audit_manifest_sha256=audit_sha256,
        )
        assert projected.row_count == 3
        outcomes = export_batch_terminal_outcomes(
            "ordinary",
            store=catalog.root,
            destination=output,
            bundle_id=audit.manifest.bundle_id,
            source_manifest_sha256=audit.manifest.cut.source_manifest_sha256,
            audit_manifest_sha256=audit_sha256,
        )
        assert outcomes.row_count == expire
    if expire:
        report = export_batch_provenance("ordinary", store=catalog.root)
        inspected = inspect_openai_batch_retry(
            "ordinary", store=catalog.root, bundle_id=report.manifest.bundle_id
        )
        assert len(inspected.candidates) == expire, [
            (x.reason, x.failure_category) for x in inspected.requests
        ]
        assert all(
            candidate.failure_category == "batch_expired"
            for candidate in inspected.candidates
        )
        with service.connect() as ledger:
            for candidate in inspected.candidates:
                retry_attempt = stable_id(
                    "attempt", "ordinary", candidate.request_uid, 2
                )
                retry_key = semantic_digest(
                    "batch-member-key-v1",
                    ["ordinary", candidate.request_uid, retry_attempt],
                )
                ledger.execute(
                    "INSERT INTO outputs VALUES (?,?)", (retry_key, json.dumps(answer))
                )
        selected = tuple(candidate.request_uid for candidate in inspected.candidates)
        for _ in range(2):
            retried = retry_openai_batch(
                "ordinary",
                store=catalog.root,
                bundle_id=inspected.bundle_id,
                retry_id="expired-only",
                request_uids=selected,
            )
            assert retried.retried_requests == min(expire, 2)
        if expire == 3:
            resume_batch("ordinary", store=catalog.root)
            assert service.events().count(("POST", "/v1/batches")) == jobs + 1
            advanced_retry = retry_openai_batch(
                "ordinary",
                store=catalog.root,
                bundle_id=inspected.bundle_id,
                retry_id="expired-only",
                request_uids=selected,
                wait_seconds=5,
            )
            assert advanced_retry.retried_requests == 3
        assert resume_batch("ordinary", store=catalog.root).run_status == "completed"

    collect_batch("ordinary", store=catalog.root)
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ] * (jobs + (2 if expire == 3 else expire))
    with authority_repository(catalog, read_only=True) as repository:
        results = list(repository.iter_results("ordinary"))
        assert len(results) == 3 + expire
        assert sum(result.status == "errored" for result in results) == expire
        assert (
            repository.connection.execute(
                "SELECT COUNT(*) FROM batch_member_receipts"
            ).fetchone()[0]
            == 3 + expire
        )
        assert (
            repository.connection.execute(
                "SELECT COALESCE(SUM(remaining),0) FROM authority_reservations"
            ).fetchone()[0]
            == 0
        )


@pytest.mark.parametrize("enable", [False, True])
def test_managed_openai_automatic_expiry_uses_saved_policy(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, enable: bool
) -> None:
    root = private_directory
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    config = specification(root, capture="full", responses=2).model_dump(mode="json")
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["generation"] = {"max_output_tokens": 1024}
    config["execution"]["cache_policy"] = "explicit"
    config["prompt"]["cache_breakpoints"] = [{"after": "assessment"}]
    path = root / "spec.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(root / "synthetic.sqlite")
    service.set("stream_uploads", True)
    service.set("initial_status", "expired")
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    run = "automatic"
    prepare_batch(
        path,
        store=catalog.root,
        run_id=run,
        automatic_retry=enable,
        openai_job_options=OpenAIJobOptionsV1(max_requests=2),
    )
    trait = config["rubric"]["traits"][0]
    answer = {
        "scores": [
            {
                "trait_id": trait["trait_id"],
                "category_label": trait["levels"][0]["label"],
            }
        ]
    }
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        rows = repository.connection.execute(
            "SELECT member_key,json_extract(record_json, '$.request_uid') FROM batch_prepared_members ORDER BY position"
        ).fetchall()
        for member_key, request_uid in rows:
            ledger.execute(
                "INSERT INTO outputs VALUES (?,?)", (member_key, json.dumps(answer))
            )
            attempt_id = stable_id("attempt", run, request_uid, 2)
            retry_key = semantic_digest(
                "batch-member-key-v1", [run, request_uid, attempt_id]
            )
            ledger.execute(
                "INSERT INTO outputs VALUES (?,?)", (retry_key, json.dumps(answer))
            )
    submitted = submit_batch(run, store=catalog.root)
    assert submitted.batch.accepted_jobs == 1
    original = service.file("file-output_1")[0].splitlines(keepends=True)
    success, failed = original
    errors = error_row(json.loads(failed)["custom_id"], "batch_expired")
    service.file("file-output_1", body=success, declared=len(success))
    service.file("file-error_1", body=errors, declared=len(errors))
    service.set("initial_status", "completed")
    collect_batch(run, store=catalog.root)
    assert service.events().count(("POST", "/v1/batches")) == 1
    from judgmentllm.execution.openai_batch_retry import OpenAIBatchRetrySelection

    inspection = managed_batch_retry(run, store=catalog.root, inspect=True)
    assert isinstance(inspection, OpenAIBatchRetrySelection)
    assert len(inspection.candidates) == 1
    from judgmentllm.execution.native_retry_inspection import inspect_managed_retry_page

    page = inspect_managed_retry_page(run, catalog.root, page_size=1, cursor=None)
    assert (
        page.eligible_explicit.physical_requests
        == page.eligible_automatic.physical_requests
        == 1
    )
    assert len(page.requests) == 1 and page.next_cursor is not None
    from judgmentllm.execution import native_retry_inspection

    def forbid_rescan(*args: object) -> None:
        del args
        raise AssertionError("Continuation scanned the original audit again.")

    with monkeypatch.context() as continuation:
        continuation.setattr(
            native_retry_inspection, "_build_page_index", forbid_rescan
        )
        second_page = inspect_managed_retry_page(
            run, catalog.root, page_size=1, cursor=page.next_cursor
        )
        assert second_page.reasons == page.reasons and second_page.next_cursor is None
        assert {row.request_uid for row in page.requests}.isdisjoint(
            row.request_uid for row in second_page.requests
        )

    resume_batch(run, store=catalog.root)
    assert service.events().count(("POST", "/v1/batches")) == 1 + enable
    resume_batch(run, store=catalog.root)
    assert service.events().count(("POST", "/v1/batches")) == 1 + enable
    with authority_repository(catalog, read_only=True) as repository:
        results = tuple(repository.iter_results(run))
        assert len(results) == 2 + enable
        assert sum(row.status == "errored" for row in results) == 1
    if enable:
        from judgmentllm.batch_models import BatchRunStatusV1

        with monkeypatch.context() as offline:
            offline.delenv("OPENAI_API_KEY", raising=False)
            first = managed_batch_retry(run, store=catalog.root)
            second = managed_batch_retry(run, store=catalog.root, action="outcome")
            assert isinstance(first, BatchRunStatusV1)
            assert isinstance(second, BatchRunStatusV1)
            assert first.retry_operation is not None
            assert first.retry_operation.disposition == "no_eligible_members"
            assert second.retry_operation == first.retry_operation
        assert service.events().count(("POST", "/v1/batches")) == 2


def test_openai_saved_retry_partitions_share_one_active_operation(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.batch_models import BatchRunStatusV1

    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = specification(private_directory, capture="full", responses=2).model_dump(
        mode="json"
    )
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["generation"] = {"max_output_tokens": 1024}
    path = private_directory / "spec.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(private_directory / "synthetic.sqlite")
    service.set("stream_uploads", True)
    service.set("initial_status", "expired")
    service.set("all_members_expire", True)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    run, root = "concurrent-retry", catalog.root
    prepare_batch(
        path,
        store=root,
        run_id=run,
        openai_job_options=OpenAIJobOptionsV1(max_requests=1),
    )
    trait = config["rubric"]["traits"][0]
    answer = json.dumps(
        {
            "scores": [
                {
                    "trait_id": trait["trait_id"],
                    "category_label": trait["levels"][0]["label"],
                }
            ]
        }
    )
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        rows = repository.connection.execute(
            "SELECT json_extract(record_json,'$.request_uid') FROM batch_prepared_members WHERE run_id=?",
            (run,),
        )
        for (request_uid,) in rows:
            attempt_id = stable_id("attempt", run, request_uid, 2)
            key = semantic_digest("batch-member-key-v1", [run, request_uid, attempt_id])
            ledger.execute("INSERT INTO outputs VALUES (?,?)", (key, answer))
    assert submit_batch(run, store=root).batch.accepted_jobs == 2
    collect_batch(run, store=root)
    service.set("initial_status", "in_progress")
    service.set("all_members_expire", False)
    first = managed_batch_retry(run, store=root)
    second = resume_batch(run, store=root)
    assert isinstance(first, BatchRunStatusV1)
    assert isinstance(second, BatchRunStatusV1)
    assert first.batch.accepted_jobs == 3
    assert second.batch.accepted_jobs == 4 and second.batch.recovery_required
    assert service.events().count(("POST", "/v1/batches")) == 4
    with service.connect() as ledger:
        ledger.execute(
            "UPDATE jobs SET body=json_set(body,'$.status','completed') WHERE id IN ('batch_3','batch_4')"
        )
    resumed = managed_batch_retry(run, store=root, action="resume")
    assert isinstance(resumed, BatchRunStatusV1) and resumed.retry_operation is not None
    assert resumed.retry_operation.disposition == "settled"
    assert service.events().count(("POST", "/v1/batches")) == 4
    monkeypatch.delenv("OPENAI_API_KEY")
    completed = managed_batch_retry(run, store=root)
    assert isinstance(completed, BatchRunStatusV1)
    assert completed.retry_operation is not None
    assert completed.retry_operation.settled_requests == 2


def test_openai_essay_retry_resolves_verified_members(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.batch_models import BatchRunStatusV1

    root = private_directory
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    config = specification(root, capture="full", responses=1, traits=3).model_dump(
        mode="json"
    )
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["execution"].update(grouping="independent", explanations=False)
    config["generation"] = {"max_output_tokens": 1024}
    path = root / "spec.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(root / "synthetic.sqlite")
    service.set("stream_uploads", True)
    service.set("initial_status", "expired")
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    run = "essay-selection"
    prepare_batch(
        path,
        store=catalog.root,
        run_id=run,
        openai_job_options=OpenAIJobOptionsV1(max_requests=3),
    )
    labels = {
        t["trait_id"]: t["levels"][0]["label"] for t in config["rubric"]["traits"]
    }
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        for member_key, uid, trait in repository.connection.execute(
            "SELECT m.member_key,a.request_uid,t.trait_id FROM batch_prepared_members m "
            "JOIN attempts a ON a.run_id=m.run_id AND a.attempt_id=m.attempt_id "
            "JOIN attempt_tasks at ON at.run_id=a.run_id AND at.attempt_id=a.attempt_id "
            "JOIN tasks t ON t.run_id=at.run_id AND t.task_id=at.task_id "
            "ORDER BY m.position"
        ):
            answer = {"scores": [{"trait_id": trait, "category_label": labels[trait]}]}
            retry_key = semantic_digest(
                "batch-member-key-v1", [run, uid, stable_id("attempt", run, uid, 2)]
            )
            ledger.executemany(
                "INSERT INTO outputs VALUES (?,?)",
                [(key, json.dumps(answer)) for key in (member_key, retry_key)],
            )
    submit_batch(run, store=catalog.root)
    success, expired, invalid = service.file("file-output_1")[0].splitlines(
        keepends=True
    )
    errors = error_row(json.loads(expired)["custom_id"], "batch_expired") + error_row(
        json.loads(invalid)["custom_id"], "invalid_json_line"
    )
    service.file("file-output_1", body=success, declared=len(success))
    service.file("file-error_1", body=errors, declared=len(errors))
    service.set("initial_status", "completed")
    collect_batch(run, store=catalog.root)
    with authority_repository(catalog, read_only=True) as repository:
        before = tuple(repository.iter_results(run))
        ((essay_id,),) = repository.connection.execute(
            "SELECT DISTINCT item_id FROM tasks WHERE run_id=?", (run,)
        ).fetchall()
    selected = managed_batch_retry(run, store=catalog.root, item_ids=(essay_id,))
    assert (
        isinstance(selected, BatchRunStatusV1) and selected.retry_operation is not None
    )
    assert selected.retry_operation.authorized_requests == 1
    collect_batch(run, store=catalog.root)
    calls = service.events()
    assert calls.count(("POST", "/v1/batches")) == 2
    monkeypatch.delenv("OPENAI_API_KEY")
    repeat = managed_batch_retry(run, store=catalog.root, item_ids=(essay_id,))
    assert isinstance(repeat, BatchRunStatusV1) and repeat.retry_operation is not None
    assert repeat.retry_operation.operation_id == selected.retry_operation.operation_id
    assert repeat.retry_operation.disposition == "settled"
    assert service.events() == calls
    with authority_repository(catalog, read_only=True) as repository:
        after = tuple(repository.iter_results(run))
    assert len(before) == 3 and len(after) == 4 and all(row in after for row in before)


def test_openai_essay_retry_waits_for_named_source_eof(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.batch_models import BatchRunStatusV1
    from judgmentllm.execution.managed_batch_exports import (
        read_scoped_managed_batch_audit,
    )

    root = private_directory
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    config = specification(root, capture="full", responses=1).model_dump(mode="json")
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["generation"] = {"max_output_tokens": 1024}
    path = root / "spec.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(root / "synthetic.sqlite")
    service.set("stream_uploads", True)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    run = "essay-eof"
    prepare_batch(
        path,
        store=catalog.root,
        run_id=run,
        openai_job_options=OpenAIJobOptionsV1(max_requests=1),
    )
    trait = config["rubric"]["traits"][0]
    answer = {
        "scores": [
            {
                "trait_id": trait["trait_id"],
                "category_label": trait["levels"][0]["label"],
            }
        ]
    }
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        ((essay_id,),) = repository.connection.execute(
            "SELECT DISTINCT item_id FROM tasks WHERE run_id=?", (run,)
        ).fetchall()
        ((member,),) = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members WHERE run_id=?", (run,)
        ).fetchall()
        ledger.execute("INSERT INTO outputs VALUES (?,?)", (member, json.dumps(answer)))
    submit_batch(run, store=catalog.root)
    pending = collect_batch(
        run, store=catalog.root, options=BatchControlOptionsV1(max_io_steps=11)
    )
    assert pending.batch.recovery_required
    assert pending.batch.missing_members == 0
    partial = export_batch_provenance(run, store=catalog.root).manifest
    assert partial.cut.member_receipt_count == 1
    calls = service.events()
    assert calls.count(("GET", "/v1/files/file-output_1")) == 1

    assert isinstance(essay_id, str)
    for item_ids in ((essay_id,), None):
        with pytest.raises(
            LifecycleError, match="Collect and verify the original OpenAI Batch sources"
        ):
            managed_batch_retry(run, store=catalog.root, item_ids=item_ids)
    assert service.events() == calls
    with authority_repository(catalog, read_only=True) as repository:
        assert not repository.connection.execute(
            "SELECT 1 FROM retry_operations WHERE run_id=?", (run,)
        ).fetchone()
        assert not repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND entity_id LIKE 'native-batch-retry-empty:%'",
            (run,),
        ).fetchone()

    settled = collect_batch(run, store=catalog.root)
    assert not settled.batch.recovery_required
    assert (
        read_scoped_managed_batch_audit(
            run, catalog.root, original=True
        ).manifest.bundle_id
        == partial.bundle_id
    )
    calls = service.events()
    assert calls.count(("POST", "/v1/batches")) == 1
    assert calls.count(("GET", "/v1/files/file-output_1")) >= 2
    monkeypatch.delenv("OPENAI_API_KEY")
    first = managed_batch_retry(run, store=catalog.root, item_ids=(essay_id,))
    repeat = managed_batch_retry(run, store=catalog.root, item_ids=(essay_id,))
    assert isinstance(first, BatchRunStatusV1) and first.retry_operation is not None
    assert (
        isinstance(repeat, BatchRunStatusV1)
        and repeat.retry_operation == first.retry_operation
    )
    assert first.retry_operation.disposition == "no_eligible_members"
    assert first.retry_operation.original_bundle_id != partial.bundle_id
    assert service.events() == calls
    with authority_repository(catalog, read_only=True) as repository:
        (empty_operations,) = repository.connection.execute(
            "SELECT count(*) FROM batch_facts WHERE run_id=? AND entity_id LIKE 'native-batch-retry-empty:%'",
            (run,),
        ).fetchone()
        assert empty_operations == 1


@pytest.mark.parametrize("lost_ack", [False, True])
def test_managed_responses_cancel_exact_original_and_hold_lost_ack(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, lost_ack: bool
) -> None:
    from judgmentllm.native_batch import cancel_batch, get_batch_status

    root = private_directory
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    config = specification(root, responses=1).model_dump(mode="json")
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["generation"] = {"max_output_tokens": 1024}
    path = root / "spec.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(root / "synthetic.sqlite")
    service.set("initial_status", "validating")
    service.set("stream_uploads", True)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    prepared = prepare_batch(path, store=catalog.root, run_id="control")
    seal = prepared.source_manifest_sha256
    assert seal is not None
    trait = config["rubric"]["traits"][0]
    answer = {
        "scores": [
            {
                "trait_id": trait["trait_id"],
                "category_label": trait["levels"][0]["label"],
            }
        ]
    }
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        rows = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members"
        )
        ledger.executemany(
            "INSERT INTO outputs VALUES (?,?)",
            [(row[0], json.dumps(answer)) for row in rows],
        )
    original = submit_batch("control", store=catalog.root)
    assert original.batch.accepted_jobs == 1, service.events()
    prior = service.events()
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-replacement")
    with pytest.raises(LifecycleError, match="original OpenAI credential"):
        cancel_batch("control", store=catalog.root, expected_cancel_seal=seal)
    assert not get_batch_status("control", store=catalog.root).batch.local_stop
    assert service.events() == prior
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    if not lost_ack:
        from judgmentllm.execution import managed_batch_cancel

        snapshot = managed_batch_cancel._snapshot  # pyright: ignore[reportPrivateUsage]
        record_stop = managed_batch_cancel.record_stop

        def expire_before_commit(
            owner: Any, adapter: Any, approval: Any, budget: Any
        ) -> Any:
            def stop(*args: Any, **kwargs: Any) -> None:
                record_stop(*args, **kwargs)
                budget.deadline = 0

            with monkeypatch.context() as deadline:
                deadline.setattr(managed_batch_cancel, "record_stop", stop)
                return snapshot(owner, adapter, approval, budget)

        with monkeypatch.context() as deadline:
            deadline.setattr(managed_batch_cancel, "_snapshot", expire_before_commit)
            with pytest.raises(LifecycleError, match="deadline ended"):
                cancel_batch("control", store=catalog.root, expected_cancel_seal=seal)
        assert not get_batch_status("control", store=catalog.root).batch.local_stop
        assert service.events() == prior

        preflight = OpenAIBatchAdapter.status

        async def finish_at_deadline(
            self: OpenAIBatchAdapter, *args: Any, **kwargs: Any
        ) -> Any:
            status = await preflight(self, *args, **kwargs)
            self.budget.deadline = 0
            return status

        with monkeypatch.context() as deadline:
            deadline.setattr(OpenAIBatchAdapter, "status", finish_at_deadline)
            partial = cancel_batch(
                "control", store=catalog.root, expected_cancel_seal=seal
            )
        limited = partial.cancel_pass
        assert partial.outcome == "partial" and partial.batch.local_stop
        assert limited is not None and limited.budget_exhausted
        assert (
            limited.selected,
            limited.unattempted,
            limited.acknowledged,
            limited.unknown,
        ) == (1, 1, 0, 0)
        assert not any(
            method == "POST" and path.endswith("/cancel")
            for method, path in service.events()
        )

    service.set("lose_cancel_ack", lost_ack)
    stopped = cancel_batch("control", store=catalog.root, expected_cancel_seal=seal)
    assert stopped.batch.local_stop and stopped.batch.accepted_jobs == 1
    cancel = stopped.batch.managed_cancellation
    report = stopped.cancel_pass
    assert report is not None
    assert report.selected == 1 and not report.additional_eligible
    assert (report.acknowledged, report.unknown) == (int(not lost_ack), int(lost_ack))
    assert stopped.outcome == ("partial" if lost_ack else "ok")
    assert cancel is not None
    assert (cancel.requested, cancel.acknowledged, cancel.unresolved) == (
        1,
        int(not lost_ack),
        int(lost_ack),
    )
    cancel_batch("control", store=catalog.root, expected_cancel_seal=seal)
    collect_batch("control", store=catalog.root)
    cut = export_batch_provenance("control", store=catalog.root)
    reopened = export_batch_provenance(
        "control", store=catalog.root, bundle_id=cut.manifest.bundle_id
    )
    assert reopened.manifest == cut.manifest
    posts = [path for method, path in service.events() if method == "POST"]
    assert posts[-1].endswith("/cancel")
    assert len([path for path in posts if path.endswith("/cancel")]) == 1
    assert posts.count("/v1/batches") == 1


@pytest.mark.parametrize("ordering", ["before", "after"])
def test_stop_orders_batch_create_and_cancellation_refuses_busy(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, ordering: str
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from judgmentllm.native_batch import cancel_batch, get_batch_status, stop_batch

    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = specification(private_directory, responses=1).model_dump(mode="json")
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["generation"] = {"max_output_tokens": 1024}
    path = private_directory / "spec.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(private_directory / "synthetic.sqlite")
    service.set("initial_status", "validating")
    service.set("stream_uploads", True)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    run = "ordered-batch-stop"
    store = catalog.root
    prepared = prepare_batch(path, store=store, run_id=run)
    seal = prepared.source_manifest_sha256
    assert seal is not None
    trait = config["rubric"]["traits"][0]
    answer = {
        "scores": [
            {
                "trait_id": trait["trait_id"],
                "category_label": trait["levels"][0]["label"],
            }
        ]
    }
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        keys = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members"
        )
        ledger.executemany(
            "INSERT INTO outputs VALUES (?,?)",
            [(row[0], json.dumps(answer)) for row in keys],
        )
    blocked = Event()
    released = Event()
    invoke = OpenAIBatchAdapter._invoke  # pyright: ignore[reportPrivateUsage]

    def hold() -> None:
        blocked.set()
        assert released.wait(40)

    async def boundary(
        self: OpenAIBatchAdapter, intent: Any, payload: Any, guard: Any
    ) -> Any:
        if intent.kind != "create":
            return await invoke(self, intent, payload, guard)

        def controlled() -> None:
            if ordering == "before":
                hold()
            guard()
            if ordering == "after":
                hold()

        return await invoke(self, intent, payload, controlled)

    monkeypatch.setattr(OpenAIBatchAdapter, "_invoke", boundary)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(submit_batch, run, store=store)
        try:
            assert blocked.wait(30)
            prior = service.events()
            with pytest.raises(LifecycleError, match="run is active"):
                cancel_batch(run, store=store, expected_cancel_seal=seal)
            assert not get_batch_status(run, store=store).batch.local_stop
            with pytest.raises(LifecycleError, match="saved run seal"):
                stop_batch(run, store=store, expected_seal="0" * 64)
            assert service.events() == prior
            status = stop_batch(run, store=store, expected_seal=seal)
            assert status.executor_active and status.batch.local_stop
        finally:
            released.set()
        result.result(timeout=35)
    after = get_batch_status(run, store=store)
    assert after.batch.accepted_jobs == int(ordering == "after")
    assert after.batch.stopped_before_forward == int(ordering == "before")
    assert after.batch.unresolved_operations == 0
    collect_batch(run, store=store)
    events = service.events()
    assert events.count(("POST", "/v1/batches")) == int(ordering == "after")
    assert (
        sum(method == "POST" and url.endswith("/cancel") for method, url in events) == 0
    )


@pytest.mark.parametrize("jobs", [128, 129])
def test_cancel_target_cap_is_exact_and_failed_read_yields_to_overflow(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, jobs: int
) -> None:
    from judgmentllm.native_batch import cancel_batch

    root = private_directory
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    config = specification(root, responses=jobs).model_dump(mode="json")
    config["prompt"].update(
        structured_output="native", native_mechanism="openai.responses.text.format"
    )
    config["generation"] = {"max_output_tokens": 1024}
    path = root / "spec.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    service = Service(root / "synthetic.sqlite")
    service.set("initial_status", "validating")
    service.set("stream_uploads", True)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    prepared = prepare_batch(
        path,
        store=catalog.root,
        run_id="cap",
        openai_job_options=OpenAIJobOptionsV1(
            max_requests=1, max_input_bytes=128 * 1024**2
        ),
    )
    trait = config["rubric"]["traits"][0]
    answer = json.dumps(
        {
            "scores": [
                {
                    "trait_id": trait["trait_id"],
                    "category_label": trait["levels"][0]["label"],
                }
            ]
        }
    )
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        keys = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members"
        )
        ledger.executemany(
            "INSERT INTO outputs VALUES (?,?)", ((row[0], answer) for row in keys)
        )
    options = BatchControlOptionsV1(deadline_seconds=180, max_io_steps=8192)
    assert (
        submit_batch("cap", store=catalog.root, options=options).batch.accepted_jobs
        == jobs
    )
    status = OpenAIBatchAdapter.status
    reads: list[str] = []
    repeat = False

    async def read(
        self: OpenAIBatchAdapter, submission_id: str, remote_id: str, **kwargs: Any
    ) -> Any:
        reads.append(remote_id)
        if jobs == 129 and remote_id == "batch_1":
            if repeat:
                self.budget.deadline = 0
                self.budget.read_ready()
            raise OSError("synthetic status read unavailable")
        return await status(self, submission_id, remote_id, **kwargs)

    monkeypatch.setattr(OpenAIBatchAdapter, "status", read)
    result = cancel_batch(
        "cap",
        store=catalog.root,
        expected_cancel_seal=prepared.source_manifest_sha256,
        options=options,
    )
    report = result.cancel_pass
    assert report is not None and report.selected == 128
    assert report.additional_eligible == (jobs == 129)
    assert report.read_failed == int(jobs == 129)
    assert report.acknowledged == 128 - int(jobs == 129)
    assert result.outcome == ("ok" if jobs == 128 else "partial")
    reads.clear()
    repeat = True
    result = cancel_batch(
        "cap",
        store=catalog.root,
        expected_cancel_seal=prepared.source_manifest_sha256,
        options=options,
    )
    if jobs == 129:
        report = result.cancel_pass
        assert report is not None
        assert (report.selected, report.read_failed, report.acknowledged) == (2, 1, 1)
        assert reads == ["batch_129", "batch_1"]
        assert report.budget_exhausted
    else:
        assert not reads
    posts = [
        path
        for method, path in service.events()
        if method == "POST" and path.endswith("/cancel")
    ]
    assert len(posts) == len(set(posts)) == 128
