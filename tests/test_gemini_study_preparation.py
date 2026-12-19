"""Offline sealing of expanded Gemini Developer job plans."""

from pathlib import Path

import pytest
from fixture_artifacts import snapshot
from gemini_study_r_gate import check_gemini_study_schedule, check_r_study_audit
from test_gemini_batch_study import MODELS
from test_gemini_comparative_batch_cli import CJ, study_spec
from test_gemini_configured_collection_capacity import (
    _configured_case,  # pyright: ignore[reportPrivateUsage]
    _row,  # pyright: ignore[reportPrivateUsage]
)

from judgmentllm.batch_job_plan import BatchJobSizeV1, plan_batch_jobs
from judgmentllm.config import RunSpecV3
from judgmentllm.execution.batch_exports import BatchAuditReportV5
from judgmentllm.gemini_batch_capacity import GeminiBatchStudyCapacityV1
from judgmentllm.native_batch import export_batch_provenance, prepare_batch
from judgmentllm.preparation import open_prepared_run, prepare_run
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
)
from judgmentllm.vertex_prompts import RenderedVertexPromptV1


def test_gemini_study_seals_and_reopens_deterministic_partitions(
    tmp_path: Path,
) -> None:
    data = study_spec(MODELS[0])
    data["capture"] = "full"
    data["pairs"]["path"] = str(CJ / "pairs_demo.jsonl")
    spec = RunSpecV3.model_validate(data)
    capacity = GeminiBatchStudyCapacityV1(backend="developer", max_requests=3)
    root = tmp_path / "store"
    with prepare_run(
        spec,
        store=root,
        run_id="study",
        _gemini_execution=True,
        _gemini_study_capacity=capacity,
        exhaustive_rendering=True,
    ) as prepared:
        manifest = prepared.manifest
        assert isinstance(manifest, ExecutableRunManifestV20)
        assert manifest.batch_context.study_capacity == capacity
        assert manifest.batch_shard_count > 1
    with open_prepared_run("study", store=root, spec=spec) as reopened:
        assert reopened.manifest == manifest
    plan = plan_batch_jobs("study", store=root)
    assert len(plan.jobs) == manifest.batch_shard_count
    assert all(0 < len(job.members) <= 3 for job in plan.jobs)
    assert sum(len(job.members) for job in plan.jobs) == manifest.batch_member_count


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_vertex_study_seals_independent_bigquery_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, comparative: bool
) -> None:
    import json

    from scripts.gemini_batch_fixture import write_case

    config = write_case(tmp_path, count=3, pairwise=comparative, capture="full")
    data = json.loads(config.read_bytes())
    data["provider"] = "vertex"
    data["model"] = "gemini-3.1-flash-lite"
    data["prompt"].update(
        structured_output="native",
        native_mechanism="vertex.generate_content.response_json_schema",
    )
    config.write_text(json.dumps(data))
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "synthetic-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("JUDGMENTLLM_VERTEX_AUTH_MODE", "adc")
    monkeypatch.setenv("JUDGMENTLLM_VERTEX_BATCH_PROJECT_NUMBER", "123456789012")
    monkeypatch.setenv("JUDGMENTLLM_VERTEX_BATCH_DATASET", "synthetic_batch")

    root = tmp_path / "store"
    status = prepare_batch(
        config,
        store=root,
        run_id="study",
        job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=128 * 1024**2),
    )
    assert status.gemini_capacity is not None
    assert status.gemini_capacity.max_input_bytes == 128 * 1024**2
    assert status.gemini_capacity.original_job_count > 1
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT")
    with open_prepared_run("study", store=root) as prepared:
        manifest = prepared.manifest
        assert isinstance(manifest, ExecutableRunManifestV21)
        assert manifest.batch_context.project == "synthetic-project"
        assert manifest.batch_context.dataset == "synthetic_batch"
        dependency = next(prepared.iter_request_dependencies())
        rendered = prepared.render(dependency)
        assert isinstance(rendered, RenderedVertexPromptV1)
        assert rendered.output_commitment.projection is not None
    plan = plan_batch_jobs("study", store=root)
    assert len(plan.jobs) == manifest.batch_shard_count
    assert all(len(job.members) == 1 for job in plan.jobs)


@pytest.mark.serial
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_developer_study_collect_only_and_explicit_wave_advance(
    tmp_path: Path, comparative: bool
) -> None:
    exercise_developer(tmp_path, comparative=comparative)


def exercise_developer(tmp_path: Path, *, comparative: bool) -> str:
    import json

    service, config, cli = _configured_case(tmp_path, count=3, comparative=comparative)
    service.set("study_prepare", True)
    service.set("shards", 3)
    service.set("hold_job", True, 1)
    prepared = cli(
        "batch",
        "prepare",
        "--config",
        str(config),
        "--max-job-requests",
        "2",
        key=None,
    )
    assert prepared["data"]["gemini_capacity"]["original_job_count"] == 2
    seal = prepared["data"]["source_manifest_sha256"]
    remote = ("--gemini-developer-seal", seal)
    cli("batch", "submit", *remote, expected=3)
    assert service.calls(0).count("create") == 1
    assert service.calls(1) == []
    keys: list[str] = service.get("keys", 0)
    first = [
        _row(key, i, comparative=comparative)
        for i, key in reversed(list(enumerate(keys)))
    ]
    first[-1] = json.dumps({"key": keys[0], "status": {"code": 13}}).encode()
    service.set(
        "result",
        b"\n".join(first).decode(),
        0,
    )
    service.set("configured_cut", "study_media")
    cli("batch", "resume", *remote, expected=73)
    service.set("configured_cut", None)
    cli("batch", "collect", *remote, "--wait", "--wait-seconds", "2", expected=3)
    assert service.calls(1) == []
    cli(
        "batch",
        "collect",
        *remote,
        "--wait",
        "--wait-seconds",
        "2",
        "--advance-waves",
        expected=3,
    )
    assert service.calls(1).count("create") == 1
    service.set(
        "result",
        _row(service.get("keys", 1)[0], 2, comparative=comparative).decode(),
        1,
    )
    service.set("hold_job", False, 1)
    completed = cli("batch", "resume", *remote, expected=3)
    assert completed["data"]["batch"]["accepted_jobs"] == 2
    assert [job["state"] for job in completed["data"]["original_jobs"]] == [
        "completed",
        "completed",
    ]
    assert service.calls(0).count("media") == (2 if comparative else 1)
    assert service.calls(1).count("media") == 1
    audit = cli("results", "provenance", key=None)["data"]
    loaded = cli(
        "results", "provenance", "--bundle-id", audit["manifest"]["bundle_id"], key=None
    )["data"]
    assert audit["manifest"] == loaded["manifest"]
    bundle = audit["manifest"]["bundle_id"]
    before_inspection = snapshot(tmp_path / "store")
    retry = cli("batch", "retry", "--inspect", "--bundle-id", bundle, key=None)["data"]
    assert snapshot(tmp_path / "store") == before_inspection
    assert retry["backend"] == "developer"
    assert retry["dispatch_qualified"] is False
    assert [candidate["code"] for candidate in retry["candidates"]] == [13]
    denied = cli(
        "batch",
        "retry",
        "--retry-id",
        "same-command",
        "--bundle-id",
        bundle,
        expected=2,
        key=None,
    )
    assert "Gemini Developer" in denied["error"]["message"]
    service.set("study_retry_qualification", True)
    selection = tmp_path / "selected-requests.txt"
    selection.write_text(retry["candidates"][0]["request_uid"] + "\n", encoding="utf-8")
    retry_args = (
        "--retry-id",
        "same-command",
        "--bundle-id",
        bundle,
        "--request-uid-file",
        str(selection),
    )
    service.set("configured_cut", "retry_shard")
    cli("batch", "retry", *retry_args, expected=73)
    assert service.calls(2) == []
    service.set("configured_cut", None)
    cli("batch", "collect", *remote, expected=3)
    assert service.calls(2) == []
    cli("batch", "retry", *retry_args)
    assert service.calls(2).count("create") == 1
    service.set(
        "result",
        _row(service.get("keys", 2)[0], 0, comparative=comparative).decode(),
        2,
    )
    retried = cli("batch", "resume", *remote)
    assert retried["run_status"] == "completed"
    assert retried["data"]["gemini_capacity"]["accepted_original_jobs"] == 2
    cumulative = cli("results", "provenance", key=None)["data"]["manifest"]
    assert cumulative["cut"]["member_receipt_count"] == 4
    cli("batch", "retry", *retry_args)
    assert service.calls(2).count("create") == 1
    return cumulative["bundle_id"]


@pytest.mark.r_interop
@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_r_reads_developer_study_audit(tmp_path: Path, comparative: bool) -> None:
    bundle = exercise_developer(tmp_path, comparative=comparative)
    audit = export_batch_provenance("001", store=tmp_path / "store", bundle_id=bundle)
    assert isinstance(audit, BatchAuditReportV5)
    check_r_study_audit(audit)
    if not comparative:
        check_gemini_study_schedule(audit, tmp_path / "rubric-schedule")


@pytest.mark.serial
def test_developer_advance_wait_collects_the_last_accepted_job(tmp_path: Path) -> None:
    import json

    service, config, cli = _configured_case(tmp_path, count=2)
    service.set("study_prepare", True)
    service.set("study_pure_success", True)
    service.set("shards", 2)
    settings = json.loads(config.read_bytes())
    settings["execution"]["explanations"] = False
    config.write_text(json.dumps(settings), encoding="utf-8")
    prepared = cli(
        "batch", "prepare", "--config", str(config), "--max-job-requests", "1", key=None
    )
    seal = prepared["data"]["source_manifest_sha256"]
    completed = cli(
        "batch",
        "collect",
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "10",
        "--gemini-developer-seal",
        seal,
    )
    assert completed["run_status"] == "completed"
    for slot in (0, 1):
        assert service.calls(slot).count("create") == 1
        assert service.calls(slot).count("media") == 1


@pytest.mark.serial
@pytest.mark.parametrize(
    "case", ["settled", "missing", "disputed", "failed", "cancelled"]
)
def test_developer_advances_only_after_verified_release(
    tmp_path: Path, case: str
) -> None:
    import json

    service, config, cli = _configured_case(tmp_path, count=3)
    service.set("study_prepare", True)
    service.set("study_pure_success", True)
    service.set("shards", 2)
    settings = json.loads(config.read_bytes())
    settings["execution"]["explanations"] = False
    config.write_text(json.dumps(settings), encoding="utf-8")
    prepared = cli(
        "batch", "prepare", "--config", str(config), "--max-job-requests", "2", key=None
    )
    remote = ("--gemini-developer-seal", prepared["data"]["source_manifest_sha256"])
    cli("batch", "submit", *remote, expected=3)
    if case in ("failed", "cancelled"):
        service.set("study_terminal_state", f"BATCH_STATE_{case.upper()}")
    elif case in ("missing", "disputed"):
        first, *rest = service.results().decode().splitlines()
        if case == "disputed":
            conflicting = json.loads(first)
            conflicting["response"]["usageMetadata"]["promptTokenCount"] += 1
            first = "\n".join([first, json.dumps(conflicting), *rest])
        service.set("result", first + "\n")
    cli("batch", "status", "--refresh", *remote)
    cli("batch", "submit", *remote, expected=3)
    assert service.calls(1) == []
    if case == "settled":
        partial = cli("batch", "collect", *remote, "--max-result-rows", "1", expected=3)
        assert partial["data"]["batch"]["missing_members"] == 2
        cli("batch", "submit", *remote, expected=3)
        assert service.calls(1) == []
    collected = cli("batch", "resume", *remote, expected=3)
    assert service.calls(1) == []
    if case == "settled":
        assert collected["data"]["original_jobs"][0]["state"] == "completed"
        cli("batch", "submit", *remote)
        assert service.calls(1).count("create") == 1
    else:
        assert collected["data"]["original_jobs"][0]["state"] == (
            case if case in ("failed", "cancelled") else "withheld"
        )
        cli("batch", "submit", *remote, expected=3)
        assert service.calls(1) == []
    assert service.calls(0).count("create") == 1
