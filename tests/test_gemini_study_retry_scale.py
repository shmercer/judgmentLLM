"""A candidate fixture selected across two retry jobs for each Gemini backend."""

import json
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import pytest
from test_gemini_configured_collection_capacity import _row  # pyright: ignore[reportPrivateUsage]
from test_vertex_batch_study import VertexService, install_vertex_fixture

from judgmentllm.batch_job_plan import BatchJobSizeV1
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchRunStatusV1,
    GeminiStudyOriginalJobV1,
)
from judgmentllm.execution import _gemini_batch_retry_evidence
from judgmentllm.native_batch import (
    export_batch_provenance,
    get_batch_status,
    inspect_gemini_batch_retry,
    prepare_batch,
    resume_batch,
    retry_gemini_batch,
    submit_batch,
)
from judgmentllm.persistence.repository import ReadOnlyRepository
from scripts.gemini_batch_fixture import CONFIGURED_KEY, Service, installed, write_case


def _configuration(
    directory: Path, backend: Literal["developer", "vertex"], count: int
) -> Path:
    config = write_case(directory, count=count)
    data = json.loads(config.read_bytes())
    developer = backend == "developer"
    data.update(
        provider="gemini" if developer else "vertex",
        model="gemini-3.5-flash-lite" if developer else "gemini-3.1-flash-lite",
    )
    data["prompt"].update(
        structured_output="native",
        native_mechanism=f"{data['provider']}.generate_content.response_json_schema",
    )
    config.write_text(json.dumps(data), encoding="utf-8")
    return config


@pytest.mark.parametrize("backend", ["developer", "vertex"])
def test_study_directory_paginates_257_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: Literal["developer", "vertex"],
) -> None:
    config = _configuration(tmp_path, backend, 257)
    if backend == "vertex":
        install_vertex_fixture(monkeypatch, VertexService(comparative=False))
    root = tmp_path / "store"
    status = prepare_batch(
        config,
        store=root,
        run_id="study",
        job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=32 * 1024**2),
    )
    assert status.gemini_capacity is not None
    assert status.gemini_capacity.backend == backend
    assert status.gemini_capacity.original_job_count == 257
    received: list[int] = []
    while True:
        assert status.original_jobs is not None and status.gemini_capacity is not None
        received.extend(job.ordinal for job in status.original_jobs)
        offset = status.gemini_capacity.next_job_ordinal
        if offset is None:
            break
        status = get_batch_status("study", store=root, original_job_offset=offset)
    assert received == list(range(257))
    default = prepare_batch(config, store=root, run_id="default")
    assert default.gemini_capacity is not None
    assert default.gemini_capacity.max_requests == 5_000
    assert default.gemini_capacity.max_input_bytes == 32 * 1024**2


@pytest.mark.resource
@pytest.mark.parametrize("backend", ["developer", "vertex"])
@pytest.mark.parametrize("limit_mib", [32, 128])
def test_study_prepares_encoded_input_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: Literal["developer", "vertex"],
    limit_mib: int,
) -> None:
    rows = 76 if limit_mib == 32 else 288
    config = _configuration(tmp_path, backend, rows)
    if backend == "vertex":
        install_vertex_fixture(monkeypatch, VertexService(comparative=False))
    text = "Delimited source material. " * 18_000
    with (tmp_path / "responses.jsonl").open("w", encoding="utf-8") as source:
        for index in range(rows):
            source.write(json.dumps({"item_id": f"{index:04}", "text": text}) + "\n")
    limit = limit_mib * 1024**2
    prepared = prepare_batch(
        config,
        store=tmp_path / "store",
        run_id="byte-boundary",
        job_size=(
            BatchJobSizeV1(max_requests=5_000, max_input_bytes=limit)
            if limit_mib == 128
            else None
        ),
    )
    assert prepared.original_jobs is not None
    first, second = prepared.original_jobs
    assert isinstance(first, GeminiStudyOriginalJobV1)
    assert isinstance(second, GeminiStudyOriginalJobV1)
    assert limit - 1024**2 < first.input_bytes <= limit
    assert first.input_bytes + second.input_bytes > limit
    assert first.member_count + second.member_count == rows


@pytest.mark.resource
@pytest.mark.parametrize("backend", ["developer", "vertex"])
def test_5001_plus_512_results_continue_and_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: Literal["developer", "vertex"],
) -> None:
    _exercise_result_scale(
        tmp_path, monkeypatch, backend=backend, count=5_001, retry_count=512
    )


def _exercise_result_scale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    backend: Literal["developer", "vertex"],
    count: int,
    retry_count: int,
) -> None:
    config = _configuration(tmp_path, backend, count)
    settings = json.loads(config.read_bytes())
    settings["execution"]["explanations"] = True
    config.write_text(json.dumps(settings), encoding="utf-8")
    root = tmp_path / "store"
    developer = backend == "developer"
    service = Service(tmp_path) if developer else None
    vertex = VertexService(comparative=False) if not developer else None
    with ExitStack() as offline:
        if service is not None:
            service.set("study_prepare", True)
            service.set("shards", 3)
            service.set("model", "models/gemini-3.5-flash-lite")
            service.set("configured_media_chunks", True)
            monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
            monkeypatch.setenv("GEMINI_API_KEY", CONFIGURED_KEY)
            offline.enter_context(installed(service, configured=True))
        else:
            assert vertex is not None
            vertex.hold_after_first = False
            vertex.result_page_limit = 16
            vertex.failure_jobs = frozenset(("1",))
            vertex.failure_limit = retry_count
            vertex.explanation_size = 128
            install_vertex_fixture(monkeypatch, vertex)

        prepared = prepare_batch(
            config,
            store=root,
            run_id="large",
            job_size=(
                None
                if count == 5_001
                else BatchJobSizeV1(
                    max_requests=count - 1, max_input_bytes=32 * 1024**2
                )
            ),
        )
        assert prepared.original_jobs is not None
        first_job, last_job = prepared.original_jobs
        assert isinstance(first_job, GeminiStudyOriginalJobV1)
        assert isinstance(last_job, GeminiStudyOriginalJobV1)
        assert (first_job.member_count, last_job.member_count) == (count - 1, 1)
        assert prepared.source_manifest_sha256 is not None
        seal = prepared.source_manifest_sha256
        bounds = BatchControlOptionsV1(deadline_seconds=1200, max_result_rows=count)

        def original_job(
            collect: bool, controls: BatchControlOptionsV1 = bounds
        ) -> BatchRunStatusV1:
            command = resume_batch if collect else submit_batch
            return command(
                "large",
                store=root,
                options=controls,
                gemini_developer_seal=seal if developer else None,
                gemini_vertex_seal=seal if not developer else None,
            )

        original_job(False)
        if service is not None:
            service.shard_results[0] = b"\n".join(
                (
                    json.dumps({"key": key, "status": {"code": 13}}).encode()
                    if index < retry_count
                    else _row(key, index, comparative=False)
                )
                for index, key in enumerate(reversed(service.get("keys", 0)))
            )
            assert len(service.shard_results[0]) > (count - retry_count - 1) * 4_000
        first = original_job(
            True,
            BatchControlOptionsV1(deadline_seconds=1200, max_result_rows=retry_count),
        )
        assert first.batch.missing_members == count - retry_count
        pages_in_first_job = (count - 1 + 15) // 16
        if service is not None:
            assert service.calls(0).count("media") == 1
        else:
            assert vertex is not None
            assert vertex.downloads == pages_in_first_job
        remainder = original_job(True)
        assert remainder.batch.missing_members == 1
        original_job(False)
        if service is not None:
            service.shard_results[1] = _row(
                service.get("keys", 1)[0], count - 1, comparative=False
            )
        settled = original_job(True)
        assert settled.batch.missing_members == 0
        if service is not None:
            assert service.calls(0).count("media") == 1
            assert service.calls(1).count("media") == 1
        else:
            assert vertex is not None
            assert vertex.downloads == pages_in_first_job + 1
            assert vertex.creates == 2
        original = export_batch_provenance("large", store=root)
        assert original.manifest.cut.member_receipt_count == count
        eligibility = inspect_gemini_batch_retry(
            "large", store=root, bundle_id=original.manifest.bundle_id
        )
        assert len(eligibility.candidates) == retry_count

        def qualify(configured: str) -> None:
            assert configured == backend

        with monkeypatch.context() as qualification:
            qualification.setattr(
                _gemini_batch_retry_evidence,
                "require_gemini_retry_qualification",
                qualify,
            )
            sent = retry_gemini_batch(
                "large",
                store=root,
                bundle_id=original.manifest.bundle_id,
                retry_id="fragmented-retry",
                options=bounds,
            )
        assert sent.batch.accepted_jobs == 3
        if service is not None:
            service.shard_results[2] = b"\n".join(
                _row(key, index, comparative=False)
                for index, key in enumerate(reversed(service.get("keys", 2)))
            )
        settled = original_job(True)
        assert settled.run_status == "completed"
        assert settled.batch.missing_members == 0
        audit = export_batch_provenance("large", store=root)
        assert audit.manifest.cut.member_receipt_count == count + retry_count
        reverified = export_batch_provenance(
            "large", store=root, bundle_id=audit.manifest.bundle_id
        )
        assert reverified.manifest == audit.manifest
        with ReadOnlyRepository(root) as repository:
            counts = repository.connection.execute(
                "SELECT count(DISTINCT attempt_id), "
                "count(DISTINCT json_extract(record_json,'$.usage.observation_id')), "
                "sum(json_extract(record_json,'$.usage.input_tokens')) "
                "FROM batch_member_receipts WHERE run_id='large'"
            ).fetchone()
        assert tuple(counts) == (
            count + retry_count,
            count + retry_count,
            count * (160 if developer else 4),
        )


@pytest.mark.resource
@pytest.mark.parametrize("backend", ["developer", "vertex"])
def test_25001_member_gemini_retry_completes_two_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: Literal["developer", "vertex"],
) -> None:
    exercise_retry(tmp_path, monkeypatch, backend=backend, limit=25_000)


def exercise_retry(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    backend: Literal["developer", "vertex"],
    limit: int,
) -> None:
    count = limit + 1
    config = _configuration(directory, backend, count)
    developer = backend == "developer"
    root = directory / "store"
    with ExitStack() as offline:
        if developer:
            service = Service(directory)
            service.set("study_prepare", True)
            service.set("study_retry_qualification", True)
            service.set("shards", 4)
            service.set("model", "models/gemini-3.5-flash-lite")
            service.set("configured_media_chunks", True)
            service.set("study_pure_success", True)
            for slot in (0, 1):
                service.set("all_terminal_failures", True, slot)
            monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
            monkeypatch.setenv("GEMINI_API_KEY", CONFIGURED_KEY)
            offline.enter_context(installed(service, configured=True))
        else:
            vertex = VertexService(comparative=False)
            vertex.hold_after_first = False
            vertex.result_page_limit = 16
            install_vertex_fixture(monkeypatch, vertex)

            def qualify(configured: str) -> None:
                assert configured == "vertex"

            monkeypatch.setattr(
                _gemini_batch_retry_evidence,
                "require_gemini_retry_qualification",
                qualify,
            )
        options = BatchControlOptionsV1(
            deadline_seconds=1800, max_result_rows=limit, poll_interval_seconds=0.01
        )
        prepared = prepare_batch(
            config,
            store=root,
            run_id="scale",
            job_size=BatchJobSizeV1(max_requests=limit, max_input_bytes=128 * 1024**2),
        )
        assert prepared.batch.jobs == 2
        seal = prepared.source_manifest_sha256
        assert seal is not None

        def original_job(collect: bool):
            control = resume_batch if collect else submit_batch
            if developer:
                return control(
                    "scale", store=root, options=options, gemini_developer_seal=seal
                )
            return control(
                "scale", store=root, options=options, gemini_vertex_seal=seal
            )

        collected = prepared
        for _ in range(2):
            original_job(False)
            collected = original_job(True)
        assert collected.batch.missing_members == 0
        original = export_batch_provenance("scale", store=root)
        bundle = original.manifest.bundle_id
        assert original.manifest.cut.member_receipt_count == count
        candidates = inspect_gemini_batch_retry("scale", store=root, bundle_id=bundle)
        assert len(candidates.candidates) == count
        selection = tuple(candidate.request_uid for candidate in candidates.candidates)
        settled = collected
        for attempt in range(2):
            sent = retry_gemini_batch(
                "scale",
                store=root,
                bundle_id=bundle,
                retry_id="synthetic-large-retry",
                request_uids=selection,
                options=options,
            )
            assert sent.batch.accepted_jobs == 3 + attempt
            settled = original_job(True)
        assert settled.run_status == "completed"
        assert settled.batch.jobs == settled.batch.accepted_jobs == 4
        assert settled.batch.missing_members == settled.batch.unresolved_operations == 0
        cumulative = export_batch_provenance("scale", store=root)
        assert cumulative.manifest.cut.member_receipt_count == 2 * count
        reopened = export_batch_provenance(
            "scale", store=root, bundle_id=cumulative.manifest.bundle_id
        )
        assert cumulative.manifest == reopened.manifest
        with ReadOnlyRepository(root) as repository:
            authoritative = repository.connection.execute(
                "SELECT a.attempt_number, count(*), "
                "coalesce(sum(json_extract(r.record_json,'$.usage.input_tokens')),0) "
                "FROM batch_member_receipts r JOIN attempts a USING(run_id,attempt_id) "
                "WHERE r.run_id='scale' GROUP BY a.attempt_number ORDER BY a.attempt_number"
            ).fetchall()
            assert [tuple(row) for row in authoritative] == [
                (1, count, 0),
                (2, count, (7 if developer else 4) * count),
            ]
