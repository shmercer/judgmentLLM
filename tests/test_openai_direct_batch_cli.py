"""Installed synthetic ordinary OpenAI Responses rubric Batch and R gate."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from fixture_artifacts import snapshot
from openai_batch_fixture import Service, specification
from test_openai_responses_batch_study import (
    MECHANISM,
    PACKAGE,
    cli,
    companion,
    records,
)

from judgmentllm import BatchJobSizeV1, native_batch, plan_batch_jobs, preparation
from judgmentllm._batch_wave_reservation import (
    read_initial_wave_reservation,
    reserve_initial_wave,
)
from judgmentllm.batch_models import BatchMemberV1, BatchShardV1
from judgmentllm.config import load_run_spec
from judgmentllm.execution import _openai_batch_admission
from judgmentllm.execution.batch_exports import (
    BatchAuditReportV2,
    audit_lines,
    export_batch_audit,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import ArtifactIntegrityError
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import stable_id
from judgmentllm.preparation import PreparedRun, _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import ExecutableRunManifestV13
from judgmentllm.providers import openai_batch

POSTS = [("POST", "/v1/files"), ("POST", "/v1/batches")]
EXPLANATION = "Synthetic café"


def run_directory(store: Path) -> Path:
    with ReadOnlyRepository(store) as repository:
        return repository.run_directory("001")


def read_direct_create_proof(
    root: Path, store: Path, service: Service, seal: str, *extra: str
) -> dict[str, Any]:
    before, traffic = snapshot(store), service.events()
    proof = cli(
        root,
        "batch",
        "create-proof",
        "--run",
        "001",
        "--store",
        str(store),
        "--manifest-sha256",
        seal,
        *extra,
        study=True,
        key="",
        full_envelope=True,
    )
    assert proof["status"] == "ok" and proof["run_id"] == "001"
    assert snapshot(store) == before
    assert service.events() == traffic
    return proof["data"]


def prepare(
    root: Path, *, grouped: bool, items: int = 1
) -> tuple[Path, Service, dict[str, Any]]:
    sources = PACKAGE / "sources/rubric"
    rubric = yaml.safe_load((sources / "rubric_12_traits.yaml").read_text())
    if not grouped:
        rubric["traits"] = rubric["traits"][:1]
    traits = [trait["trait_id"] for trait in rubric["traits"]]
    responses = root / "responses.csv"
    responses.write_text(
        "item_id,text\n"
        + "".join(
            f"{item:04d},A synthetic argument.\n" for item in range(1, items + 1)
        ),
        encoding="utf-8",
    )
    source = (
        "all_12_score_explanation.txt" if grouped else "one_trait_score_explanation.txt"
    )
    prompt = root / "prompt.txt"
    prompt.write_text(
        (sources / "prompts" / source)
        .read_text(encoding="utf-8")
        .replace("{{ rubric }}", "{{ rubric }}\n\n{{ exemplars }}", 1),
        encoding="utf-8",
    )
    model = "gpt-6-luna" if grouped else "gpt-6.1-terra"
    order = "explanations_first" if grouped else "scores_first"
    reasoning = {"effort": "medium"} if grouped else {"effort": "high", "mode": "pro"}
    exemplars = [
        dict(
            schema_version=1,
            exemplar_id=exemplar_id,
            text=f"Synthetic reference {exemplar_id}.",
            scores=dict.fromkeys(traits, score),
        )
        for exemplar_id, score in (("001", "1"), ("002", "2"))
    ]
    config = root / "scoring.json"
    config.write_text(
        json.dumps(
            dict(
                schema_version=3,
                task_kind="rubric",
                provider="openai",
                endpoint="responses",
                model=model,
                input=str(responses),
                rubric=rubric,
                exemplars=exemplars,
                execution=dict(
                    mode="batch_native",
                    grouping="grouped" if grouped else "independent",
                    explanations=True,
                    cache_policy="off",
                ),
                prompt=dict(
                    file=str(prompt),
                    structured_output="native",
                    native_mechanism=MECHANISM,
                    output_order=order,
                ),
                generation=dict(max_output_tokens=8192, reasoning=reasoning),
                capture="full",
                strict_capabilities=False,
            )
        ),
        encoding="utf-8",
    )
    store = root / "store"
    store.mkdir(mode=0o700)
    selection = ("--run", "001", "--store", str(store))
    service = Service(root / "service.sqlite")
    cli(
        root,
        "batch",
        "prepare",
        *selection,
        "--config",
        str(config),
        study=True,
        key="",
    )
    prepared = cli(root, "results", "provenance", *selection)
    (job,) = records(companion(prepared, "jobs.jsonl"))
    members = records(companion(prepared, "members.jsonl"))
    assert len(members) == items
    member = members[0]
    assert job["remote_id"] is None and member["evidence"] is None
    output = {
        "scores": [{"trait_id": trait, "category_label": "0"} for trait in traits],
        "explanations": [{"trait_id": trait, "text": EXPLANATION} for trait in traits],
    }
    keys = ("explanations", "scores") if grouped else ("scores", "explanations")
    assert prepared["manifest"]["schema_version"] == 2
    run = run_directory(store)
    wire = (run / job["preparation"]["input"]["relative_path"]).read_bytes()
    first_line = wire.splitlines(keepends=True)[0]
    row = json.loads(first_line)
    body = row["body"]
    native = body["text"]["format"]
    assert (
        row["url"] == "/v1/responses"
        and row["custom_id"] == member["preparation"]["member_key"]
    )
    assert bytes_digest(first_line) == member["preparation"]["row_sha256"]
    assert (body["model"], body["reasoning"], body["max_output_tokens"]) == (
        model,
        reasoning,
        8192,
    )
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    assert body["store"] is False and not {"temperature", "top_p"} & body.keys()
    assert native["strict"] is True and tuple(native["schema"]["properties"]) == keys
    rendered = (run / member["preparation"]["prompt"]["relative_path"]).read_text(
        encoding="utf-8"
    )
    assert rendered.index("Exemplar 001") < rendered.index("Exemplar 002")
    for score in ("1", "2"):
        assert f'": "{score}"' in rendered
    with service.connect() as db:
        db.executemany(
            "INSERT INTO outputs VALUES (?,?)",
            [
                (
                    known["preparation"]["member_key"],
                    json.dumps({key: output[key] for key in keys}, ensure_ascii=False),
                )
                for known in members
            ],
        )
    assert service.events() == []
    return store, service, prepared


def _staged_config(root: Path, *, native: bool = True) -> tuple[Path, dict[str, Any]]:
    spec = specification(root, responses=3, traits=2).model_dump(mode="json")
    spec.pop("account_scope")
    spec["prompt"].update(
        structured_output="native" if native else "text",
        native_mechanism=MECHANISM if native else None,
    )
    spec["generation"] = {"max_output_tokens": 256}
    config = root / "direct.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    return config, spec


@pytest.fixture
def forbidden_batch_contacts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def denied(operation: str, *_args: Any, **_kwargs: Any) -> None:
        calls.append(operation)
        raise AssertionError(f"unexpected {operation}")

    for owner in (openai_batch, _openai_batch_admission):
        monkeypatch.setattr(
            owner, "_resolve_credentials", partial(denied, "credential lookup")
        )
    monkeypatch.setattr(
        openai_batch.OpenAIBatchAdapter, "client", partial(denied, "client")
    )
    monkeypatch.setattr(socket.socket, "connect", partial(denied, "socket"))
    monkeypatch.setattr(socket, "getaddrinfo", partial(denied, "DNS"))
    return calls


def _sealed_openai_jobs(
    store: Path,
) -> tuple[
    ExecutableRunManifestV13, tuple[tuple[BatchShardV1, tuple[BatchMemberV1, ...]], ...]
]:
    with ReadOnlyRepository(store) as repository:
        manifest = _load_manifest(repository, "001", unsealed=False)
        assert isinstance(manifest, ExecutableRunManifestV13)
        jobs = tuple(iter_verified_batch_shards(repository, manifest))
    return manifest, jobs


def test_staged_direct_partition_preserves_exact_encoded_rows(
    tmp_path: Path, forbidden_batch_contacts: list[str]
) -> None:
    config, _ = _staged_config(tmp_path)
    control = tmp_path / "control"
    native_batch.prepare_batch(config, store=control, run_id="001")
    control_manifest, ((original, original_members),) = _sealed_openai_jobs(control)
    assert not control_manifest.staged_partition
    control_wire = ArtifactStore(
        run_directory(control), create=False, bounded_reads=True
    ).read(original.input)
    encoded = control_wire.splitlines(keepends=True)
    assert len(encoded) == 3
    first_bytes = len(encoded[0]) + len(encoded[1])
    assert len(encoded[2]) <= first_bytes < len(control_wire)

    targets = BatchJobSizeV1(max_requests=5_000, max_input_bytes=first_bytes)
    store = tmp_path / "store"
    prepared = native_batch._prepare_batch(  # pyright: ignore[reportPrivateUsage]
        config, store=store, run_id="001", job_targets=targets
    )
    manifest, jobs = _sealed_openai_jobs(store)
    assert manifest.staged_partition
    assert manifest.batch_context == control_manifest.batch_context
    assert [shard.member_count for shard, _ in jobs] == [2, 1]
    artifact_store = ArtifactStore(
        run_directory(store), create=False, bounded_reads=True
    )
    for (shard, _), expected in zip(
        jobs, (b"".join(encoded[:2]), encoded[2]), strict=True
    ):
        assert artifact_store.read(shard.input) == expected

    retained = tuple(member for _, members in jobs for member in members)
    assert [
        (m.request_uid, m.attempt_id, m.member_key, m.position, m.row_sha256)
        for m in retained
    ] == [
        (m.request_uid, m.attempt_id, m.member_key, m.position, m.row_sha256)
        for m in original_members
    ]
    plan = plan_batch_jobs("001", store=store, targets=targets, schema_version=2)
    assert plan.source_manifest_sha256 == prepared.source_manifest_sha256
    assert plan.queue is not None and plan.queue.available is None
    assert [job.input_bytes for job in plan.jobs] == [first_bytes, len(encoded[2])]
    assert [tuple(m.source_shard_id for m in job.members) for job in plan.jobs] == [
        (shard.shard_id,) * shard.member_count for shard, _ in jobs
    ]
    with Repository(store) as repository, ExecutorOwnership(repository, "001") as owner:
        claim = reserve_initial_wave(owner, plan)
        assert claim is not None and claim.job == plan.jobs[0]
    with ReadOnlyRepository(store) as repository:
        assert read_initial_wave_reservation(repository, "001") == claim
    assert forbidden_batch_contacts == []


def test_staged_direct_rechecks_config_before_reserving_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forbidden_batch_contacts: list[str]
) -> None:
    config, spec = _staged_config(tmp_path)
    store = tmp_path / "store"
    original_prepare = native_batch.prepare_run
    swaps: list[Path] = []

    def replace_before_freezing(path: Path, **kwargs: Any) -> PreparedRun:
        assert path == config
        spec["prompt"].update(structured_output="text", native_mechanism=None)
        config.write_text(json.dumps(spec), encoding="utf-8")
        swaps.append(path)
        return original_prepare(path, **kwargs)

    monkeypatch.setattr(native_batch, "prepare_run", replace_before_freezing)
    with pytest.raises(LifecycleError) as error:
        native_batch._prepare_batch(  # pyright: ignore[reportPrivateUsage]
            config,
            store=store,
            run_id="001",
            job_targets=BatchJobSizeV1(max_requests=2, max_input_bytes=32768),
        )
    assert error.value.category == "execution"
    assert swaps == [config]
    assert not store.exists()
    assert forbidden_batch_contacts == []


@pytest.mark.parametrize("native", [True, False], ids=["native", "legacy-text"])
def test_staged_openai_seal_blocks_all_public_remote_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forbidden_batch_contacts: list[str],
    native: bool,
) -> None:
    config, _ = _staged_config(tmp_path, native=native)
    store = tmp_path / "store"
    if not native:
        # Exercise the independent remote gate even if scope validation failed
        # to reject a legacy-text fixture before sealing.
        def accept_fixture_scope(_spec: object) -> None:
            pass

        monkeypatch.setattr(
            preparation, "_require_staged_batch_scope", accept_fixture_scope
        )
    status = native_batch._prepare_batch(  # pyright: ignore[reportPrivateUsage]
        config,
        store=store,
        run_id="001",
        job_targets=BatchJobSizeV1(max_requests=2, max_input_bytes=32768),
    )
    manifest, jobs = _sealed_openai_jobs(store)
    assert manifest.staged_partition and len(jobs) == 2

    def reject_route_selection(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("staged run reached ordinary/legacy route selection")

    monkeypatch.setattr(
        _openai_batch_admission, "ordinary_direct_scope", reject_route_selection
    )
    for action in (
        native_batch.submit_batch,
        native_batch.poll_batch,
        native_batch.collect_batch,
        native_batch.resume_batch,
        native_batch.cancel_batch,
    ):
        with pytest.raises(
            LifecycleError,
            match="Staged OpenAI Batch preparation has no remote controls",
        ) as error:
            action("001", store=store)
        assert error.value.category == "unsupported_capability"
    with pytest.raises(
        LifecycleError, match="Staged OpenAI Batch preparation has no remote controls"
    ):
        native_batch.collect_batch("001", store=store, wait=True, wait_seconds=1)
    assert status.source_manifest_sha256 is not None
    with pytest.raises(
        LifecycleError,
        match="Create proof requires ordinary OpenAI direct rubric Batch",
    ):
        native_batch.get_batch_create_proof(
            "001", store=store, manifest_sha256=status.source_manifest_sha256
        )
    with ReadOnlyRepository(store) as repository:
        assert not repository.connection.execute(
            "SELECT 1 FROM batch_operations"
        ).fetchone()
        assert read_initial_wave_reservation(repository, "001") is None
    assert forbidden_batch_contacts == []


@pytest.mark.parametrize("lost_ack", [False, True], ids=["mixed", "uncertain"])
def test_bounded_named_direct_audit_records_outcome_and_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost_ack: bool
) -> None:
    store, service, prepared = prepare(tmp_path, grouped=True)
    selection = ("--run", "001", "--store", str(store))
    scratch = tmp_path / "audit-scratch"
    scratch.mkdir()
    directory = run_directory(store)
    with service.connect() as db:
        (text,) = db.execute("SELECT text FROM outputs").fetchone()
        output = json.loads(text)
        output["scores"].pop()
        db.execute("UPDATE outputs SET text=?", (json.dumps(output),))
    service.set("lose_create_ack", lost_ack)
    submitted = cli(
        tmp_path,
        "batch",
        "submit",
        *selection,
        study=True,
        exit_code=3 if lost_ack else 0,
    )
    if not lost_ack:
        cli(tmp_path, "batch", "status", *selection, "--refresh", study=True)
        cli(tmp_path, "batch", "collect", *selection, study=True, exit_code=3)
    published = cli(tmp_path, "results", "provenance", *selection)

    def reopen(report: dict[str, Any]) -> BatchAuditReportV2:
        audit = export_batch_audit(
            "001",
            store,
            bundle_id=report["manifest"]["bundle_id"],
            scratch_directory=scratch,
        )
        assert isinstance(audit, BatchAuditReportV2)
        assert audit.manifest.model_dump(mode="json") == report["manifest"]
        return audit

    def rows(audit: BatchAuditReportV2, name: str) -> list[dict[str, Any]]:
        file = next(file for file in audit.manifest.files if file.name == name)
        relative = file.artifact.relative_path
        assert relative is not None
        return [json.loads(line) for line in audit_lines(directory / relative, file)]

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail(
            "named audit accessed credentials, transport, or a writable registry"
        )

    path_open = Path.open

    def guarded_path_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert not path.is_relative_to(store), (
            "unguarded Path.open in the original store"
        )
        return cast(Any, path_open(path, *args, **kwargs))

    before, traffic = snapshot(store), service.events()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", guarded_path_open)
        patch.setattr(Repository, "__init__", forbidden)
        patch.setattr(socket, "getaddrinfo", forbidden)
        patch.setattr(socket, "create_connection", forbidden)
        patch.setattr(_openai_batch_admission, "_resolve_credentials", forbidden)
        patch.setattr(openai_batch, "_resolve_credentials", forbidden)
        patch.setattr(openai_batch.OpenAIBatchAdapter, "client", forbidden)
        patch.setattr(openai_batch.OpenAIBatchAdapter, "invoke", forbidden)

        initial = reopen(prepared)
        (pending,) = rows(initial, "members.jsonl")
        assert pending["evidence"] is None and pending["result_ids"] == []
        assert rows(initial, "results.jsonl") == rows(initial, "operations.jsonl") == []

        audit = reopen(published)
        assert reopen(published) == audit
        assert (
            audit.manifest.cut.source_manifest_sha256
            == initial.manifest.cut.source_manifest_sha256
        )
        (member,) = rows(audit, "members.jsonl")
        (job,) = rows(audit, "jobs.jsonl")
        create = next(
            row
            for row in rows(audit, "operations.jsonl")
            if row["intent"]["kind"] == "create"
        )
        assert member["preparation"] == pending["preparation"]
        recorded = rows(audit, "results.jsonl")
        if lost_ack:
            assert "create_receipt" not in submitted
            assert create["receipt"] is job["remote_id"] is member["evidence"] is None
            assert recorded == member["result_ids"] == []
        else:
            assert create["receipt"] == submitted["create_receipt"]
            assert create["receipt"]["remote_id"] == job["remote_id"]
            evidence = member["evidence"]
            identity = evidence["identity"]
            assert evidence["kind"] == "response"
            assert identity["submission_id"] == create["receipt"]["instance_id"]
            assert len(recorded) == len(member["result_ids"]) == 12
            assert {row["status"] for row in recorded} == {"complete", "invalid"}
            assert all(
                (row["run_id"], row["request_uid"], row["attempt_id"])
                == (identity["run_id"], identity["request_uid"], identity["attempt_id"])
                for row in recorded
            )

            # Replace a sealed member artifact only in the synthetic fixture.
            with ReadOnlyRepository(store, preserve_files=True) as repository:
                (digest,) = repository.connection.execute(
                    "SELECT receipt_sha256 FROM batch_prepared_members WHERE run_id='001'"
                ).fetchone()
                relative = repository.get_registered_artifact(
                    "001", digest
                ).relative_path
            assert relative is not None
            artifact = directory / relative
            saved = scratch / "member.json"
            artifact.rename(saved)
            try:
                if hasattr(os, "mkfifo"):
                    os.mkfifo(artifact)
                else:
                    artifact.mkdir()
                try:
                    with pytest.raises(ArtifactIntegrityError, match="regular file"):
                        reopen(published)
                finally:
                    if artifact.is_dir():
                        artifact.rmdir()
                    else:
                        artifact.unlink()
            finally:
                saved.rename(artifact)
            assert reopen(published) == audit
    assert snapshot(store) == before and service.events() == traffic
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize(
    ("capture", "explanations"), [("full", True), ("minimal", False)]
)
def test_installed_rubric_schedule_reopens_exact_original_tasks(
    tmp_path: Path, capture: str, explanations: bool
) -> None:
    source = specification(
        tmp_path, responses=2, traits=2, capture=capture, explanations=explanations
    )
    data = source.model_dump(mode="json")
    data.pop("account_scope")
    trait_order = ("001", "000")
    data["execution"]["groups"] = [trait_order]
    data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    data["generation"] = {"max_output_tokens": 256}
    config = tmp_path / "scoring.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = tmp_path / "store"
    # This fixture deliberately edits legacy task rows near the end of the test.
    # Provision that format explicitly while keeping preparation in the CLI.
    with Repository(store):
        pass
    destination = tmp_path / "schedule"
    destination.mkdir()
    denied = tmp_path / "denied"
    denied.mkdir()
    service = Service(tmp_path / "service.sqlite")
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    publish = partial(cli, tmp_path, "results", "provenance", *selection)
    invoke("prepare", *selection, "--config", str(config), key="")
    prepared = publish()
    seal = prepared["manifest"]["cut"]["source_manifest_sha256"]
    service.configure(store, load_run_spec(config))
    invocation = (
        "rubric-schedule",
        *selection,
        "--source-manifest-sha256",
        seal,
    )

    def schedule(
        audit: dict[str, Any],
        *options: str,
        output: Path = destination,
        **kwargs: Any,
    ) -> dict[str, Any]:
        before_store, before_service = snapshot(store), service.events()
        envelope = invoke(
            *invocation,
            "--bundle-id",
            audit["manifest"]["bundle_id"],
            "--audit-manifest-sha256",
            bytes_digest(Path(audit["manifest_path"]).read_bytes()),
            "--destination",
            str(output),
            *options,
            key="",
            full_envelope=True,
            **kwargs,
        )
        assert envelope["command"] == "batch rubric-schedule"
        assert (snapshot(store), service.events()) == (before_store, before_service)
        return envelope

    submitted = invoke("submit", *selection)
    proof = read_direct_create_proof(tmp_path, store, service, seal)
    zero = publish()
    schedule(prepared, output=denied, exit_code=1, error_category="execution")
    invoke("status", *selection, "--refresh")
    invoke("collect", *selection, "--max-result-rows", "1", exit_code=3)
    partial_cut = publish()
    assert [r["item_id"] for r in records(companion(partial_cut, "results.jsonl"))] == [
        "001",
        "001",
    ]
    original_members = records(companion(zero, "members.jsonl"))
    assert [link["result_ids"] for link in original_members] == [[], []]
    assert [
        len(link["result_ids"])
        for link in records(companion(partial_cut, "members.jsonl"))
    ] == [0, 2]
    # The collector visits the separate empty error source before returning to output.
    invoke("collect", *selection, exit_code=3)
    collected = invoke(
        "collect",
        *selection,
        "--wait",
        "--publish-settled-cut",
        "--expected-create-proof-sha256",
        proof["create_proof_sha256"],
    )
    settled = collected["settled_cut"]
    final = publish(
        "--bundle-id",
        settled["bundle_id"],
        "--settled-audit-sha256",
        settled["audit_manifest_sha256"],
    )
    assert len(records(companion(final, "results.jsonl"))) == 4
    source.input.path.unlink()
    config.unlink()
    schedules = [
        schedule(zero),
        schedule(partial_cut),
        schedule(final, "--require-settled"),
    ]
    for audit, result in zip((zero, partial_cut, final), schedules, strict=True):
        descriptor = result["data"]
        assert result["run_id"] == "001" and result["run_status"] is None
        assert descriptor["rubric_schedule_version"] == 1
        assert descriptor["row_schema"] == "batch-rubric-task-v1"
        assert descriptor["row_count"] == 4
        assert descriptor["requested_model"] == "gpt-6-luna"
        assert descriptor["audit"] == {
            "schema_version": 1,
            "bundle_id": audit["manifest"]["bundle_id"],
            "manifest_sha256": bytes_digest(Path(audit["manifest_path"]).read_bytes()),
            "cut": audit["manifest"]["cut"],
        }
        path = Path(result["artifacts"]["rubric_schedule"])
        assert path.is_relative_to(destination)
        raw = path.read_bytes()
        assert descriptor["file"]["sha256"] == bytes_digest(raw)
        assert descriptor["file"]["byte_length"] == len(raw)
        assert records(path) == [
            {
                "task_id": stable_id("task", "rubric", item_id, trait_id),
                "item_id": item_id,
                "trait_id": trait_id,
                "request_uid": link["preparation"]["request_uid"],
                "member_key": link["preparation"]["member_key"],
                "shard_id": link["preparation"]["shard_id"],
                "score_requested": True,
                "explanation_requested": explanations,
            }
            for item_id, link in zip(("000", "001"), original_members, strict=True)
            for trait_id in trait_order
        ]
    assert len({result["data"]["file"]["sha256"] for result in schedules}) == 1
    if capture == "full":
        for option, value in (
            ("--source-manifest-sha256", "0" * 64),
            ("--audit-manifest-sha256", settled["audit_manifest_sha256"]),
            ("--bundle-id", "0" * 64),
        ):
            schedule(
                partial_cut,
                option,
                value,
                output=denied,
                exit_code=1,
                error_category="execution",
            )
        schedule(
            partial_cut,
            "--require-settled",
            output=denied,
            exit_code=1,
            error_category="execution",
        )
        schedule(partial_cut, output=store, exit_code=2, error_category="validation")
        with Repository(store) as repository:
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='tasks_identity'"
            ).fetchone()

            def edit_synthetic_identity(trait_id: str) -> None:
                with repository.transaction():
                    repository.connection.execute("DROP TRIGGER tasks_identity")
                    repository.connection.execute(
                        "UPDATE tasks SET trait_id=? WHERE run_id='001' AND scheduling_ordinal=0",
                        (trait_id,),
                    )
                    repository.connection.execute(trigger)

            edit_synthetic_identity("000")
            try:
                schedule(
                    partial_cut, output=denied, exit_code=1, error_category="execution"
                )
            finally:
                edit_synthetic_identity("001")
            assert (store / "registry.sqlite3-wal").stat().st_size > 0
            assert (store / "registry.sqlite3-shm").is_file()
            assert schedule(partial_cut) == schedules[1]
        receipt = submitted["create_receipt"]["instance_id"]
        original = run_directory(store) / "batch" / "operations" / f"{receipt}.json"
        retained = original.read_bytes()
        original.write_bytes(b"{}")
        try:
            schedule(
                partial_cut, output=denied, exit_code=1, error_category="execution"
            )
        finally:
            original.write_bytes(retained)
    assert list(denied.iterdir()) == []


def test_installed_rubric_schedule_rejects_aliased_source_before_scratch(
    tmp_path: Path,
) -> None:
    store, service, _ = prepare(tmp_path, grouped=True)
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    output = tmp_path / "output"
    output.mkdir()

    with Repository(store) as repository:
        invoke("submit", *selection)
        audit = cli(tmp_path, "results", "provenance", *selection)
        cut = audit["manifest"]
        digest = bytes_digest(Path(audit["manifest_path"]).read_bytes())
        run = repository.run_directory("001")
        assert (store / "registry.sqlite3-wal").stat().st_size > 0
        assert (store / "registry.sqlite3-shm").is_file()

        def rejects(destination: Path, *, category: str = "execution") -> None:
            result = invoke(
                "rubric-schedule",
                *selection,
                "--source-manifest-sha256",
                cut["cut"]["source_manifest_sha256"],
                "--bundle-id",
                cut["bundle_id"],
                "--audit-manifest-sha256",
                digest,
                "--destination",
                str(destination),
                cut="reject_filesystem_writes",
                key="",
                exit_code=2 if category == "validation" else 1,
                error_category=category,
                error_message=(
                    "rubric schedule requires an existing directory separate from the store"
                    if category == "validation"
                    else "rubric Batch run directory must be canonical and inside its store"
                ),
                full_envelope=True,
            )
            assert result["artifacts"] == {}

        original, traffic = snapshot(store), service.events()
        for source, moved in (
            (run, tmp_path / "outside-run"),
            (run.parent, store / "inside-runs"),
        ):
            source.rename(moved)
            try:
                try:
                    source.symlink_to(moved, target_is_directory=True)
                except OSError as error:
                    if os.name == "nt" and getattr(error, "winerror", None) == 1314:
                        pytest.skip(
                            "creating directory symlinks requires Windows privilege"
                        )
                    raise
                before, relocated = snapshot(store), snapshot(moved)
                rejects(output)
                if source == run:
                    # The lexical store check accepted the physical source as an output.
                    rejects(moved)
                assert snapshot(store) == before and snapshot(moved) == relocated
                assert list(output.iterdir()) == [] and source.resolve() == moved
            finally:
                source.unlink(missing_ok=True)
                moved.rename(source)
        alias = tmp_path / "destination-alias"
        alias.symlink_to(run, target_is_directory=True)
        rejects(alias, category="validation")
        assert snapshot(store) == original and service.events() == traffic


@pytest.mark.parametrize("grouped", [True, False], ids=["luna", "terra"])
@pytest.mark.r_interop
def test_installed_r_ordinary_direct_batch(tmp_path: Path, grouped: bool) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    store, service, prepared = prepare(tmp_path, grouped=grouped)
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    seal = prepared["manifest"]["cut"]["source_manifest_sha256"]
    for limit in ("--max-input-bytes", "--max-output-tokens"):
        invoke(
            "submit", *selection, limit, "1", exit_code=2, error_category="validation"
        )
    assert service.events() == []
    preprojection = None
    if grouped:
        invoke("submit", *selection, cut="create_receipt", exit_code=77)
        assert invoke("status", *selection, key="")["batch"]["accepted_jobs"] == 0
        preprojection = read_direct_create_proof(tmp_path, store, service, seal)
        assert preprojection["state"] == "accepted"
        assert invoke("status", *selection, key="")["batch"]["accepted_jobs"] == 0
        with ReadOnlyRepository(store) as repository:
            (upload,), (create,) = repository.connection.execute(
                "SELECT instance_id FROM batch_operations ORDER BY rowid"
            ).fetchall()
        directory = run_directory(store) / "batch" / "operations"
        path = directory / f"{create}.json"
        raw = path.read_bytes()
        try:
            path.write_bytes((directory / f"{upload}.json").read_bytes())
            invoke(
                "collect", *selection, key="", exit_code=1, error_category="execution"
            )
        finally:
            path.write_bytes(raw)
        assert service.events() == [("LOOKUP", "openai"), *POSTS]
        submitted = invoke("submit", *selection, key="", full_envelope=True)
    else:
        submitted = invoke(
            "submit", *selection, "--max-members", "1", full_envelope=True
        )
    data = submitted["data"]
    receipt = data["create_receipt"]
    assert receipt["remote_id"] == "batch_1" and data["source_manifest_sha256"] == seal
    assert invoke("submit", *selection, key="")["create_receipt"] == receipt
    proof = read_direct_create_proof(tmp_path, store, service, seal)
    assert proof["state"] == "accepted"
    if preprojection is not None:
        assert proof == preprojection
    commitment = proof["create_proof_sha256"]
    proof_options = ("--expected-create-proof-sha256", commitment)
    assert (
        read_direct_create_proof(tmp_path, store, service, seal, *proof_options)
        == proof
    )
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
        ((wire,),) = db.execute(
            "SELECT body FROM files WHERE purpose='batch'"
        ).fetchall()
    (job,) = records(companion(prepared, "jobs.jsonl"))
    assert bytes_digest(wire) == job["preparation"]["input"]["sha256"]
    service.set(
        "comparative_read_only", True
    )  # Trap the generic mutation/reconciliation path.
    before = service.events()
    wrong = ("--expected-create-proof-sha256", "0" * 64)
    mismatch = read_direct_create_proof(tmp_path, store, service, seal, *wrong)
    assert mismatch["state"] == "mismatch"
    assert mismatch["acceptance"] is None and mismatch["create_proof_sha256"] is None
    invoke(
        "collect", *selection, *wrong, key="", exit_code=2, error_category="validation"
    )
    if grouped:
        assert (
            read_direct_create_proof(tmp_path, store, service, "0" * 64)["state"]
            == "mismatch"
        )
        retained = (
            run_directory(store)
            / "batch"
            / "operations"
            / f"{receipt['instance_id']}.json"
        )
        held = retained.with_suffix(".held")
        retained.rename(held)
        try:
            assert (
                read_direct_create_proof(tmp_path, store, service, seal)["state"]
                == "mismatch"
            )
            invoke(
                "collect",
                *selection,
                *proof_options,
                key="",
                exit_code=2,
                error_category="validation",
            )
        finally:
            held.rename(retained)
    with Repository(store) as repository:
        repository.connection.execute("UPDATE batches SET remote_id='batch_other'")
    try:
        assert (
            read_direct_create_proof(tmp_path, store, service, seal)["state"]
            == "mismatch"
        )
        invoke(
            "status",
            *selection,
            "--refresh",
            key="",
            exit_code=1,
            error_category="execution",
        )
    finally:
        with Repository(store) as repository:
            repository.connection.execute("UPDATE batches SET remote_id='batch_1'")
    if grouped:
        copied = tmp_path / "copied-store"
        shutil.copytree(store, copied)
        assert (
            read_direct_create_proof(tmp_path, copied, service, seal)["state"]
            == "mismatch"
        )
        invoke(
            "collect",
            "--run",
            "001",
            "--store",
            str(copied),
            key="",
            exit_code=1,
            error_category="execution",
        )
    assert service.events() == before
    invoke(
        "status",
        *selection,
        "--refresh",
        key="synthetic-replacement-key",
        exit_code=2,
        error_category="validation",
    )
    assert service.events() == [*before, ("LOOKUP", "openai")]
    invoke("status", *selection, "--refresh")
    publish = () if grouped else ("--publish-settled-cut",)
    partial_result = invoke(
        "collect",
        *selection,
        *proof_options,
        *publish,
        "--wait",
        exit_code=3,
        error_category="partial_completion",
    )
    assert partial_result["batch"]["missing_members"] == 0
    assert partial_result["batch"]["recovery_required"]
    assert partial_result["create_proof_sha256"] == commitment
    assert "settled_cut" not in partial_result
    if grouped:
        settled = invoke("resume", *selection, *proof_options)
        final = cli(tmp_path, "results", "provenance", *selection)
    else:
        partial_audit = cli(tmp_path, "results", "provenance", *selection)
        settled = invoke("collect", *selection, *proof_options, *publish)
        cut = settled["settled_cut"]
        bundle = ("--bundle-id", cut["bundle_id"])
        digest = ("--settled-audit-sha256", cut["audit_manifest_sha256"])
        read = partial(cli, tmp_path, "results", "provenance", *selection)
        assert cut["create_proof_sha256"] == commitment
        assert (
            cut["run_id"],
            cut["source_manifest_sha256"],
            cut["provider"],
            cut["model"],
        ) == ("001", seal, "openai", "gpt-6.1-terra")
        assert (
            invoke("collect", *selection, *proof_options, *publish)["settled_cut"]
            == cut
        )

        other = cli(tmp_path, "results", "provenance", *selection)
        foreign_selection = ("--run", "002", "--store", str(store))
        invoke(
            "prepare",
            *foreign_selection,
            "--config",
            str(tmp_path / "scoring.json"),
            key="",
        )
        foreign = cli(tmp_path, "results", "provenance", *foreign_selection)
        before_store, before_service = snapshot(store), service.events()
        final = read(*bundle, *digest)
        assert final["settled_cut"] == cut
        assert bytes_digest(Path(final["manifest_path"]).read_bytes()) == digest[1]
        historical = read(
            "--bundle-id", partial_audit["manifest"]["bundle_id"], full_envelope=True
        )
        assert historical["run_status"] == "completed"
        assert "settled_cut" not in historical["data"]
        assert (
            companion(partial_audit, "results.jsonl").read_bytes()
            == companion(final, "results.jsonl").read_bytes()
        )
        read(*digest, exit_code=2)
        read(*bundle, "--settled-audit-sha256", "0" * 64, exit_code=1)
        for wrong in (partial_audit, other, foreign):
            read(
                "--bundle-id",
                wrong["manifest"]["bundle_id"],
                "--settled-audit-sha256",
                bytes_digest(Path(wrong["manifest_path"]).read_bytes()),
                exit_code=1,
            )
        original = (
            Path(final["manifest_path"]).parents[2]
            / "batch"
            / "operations"
            / f"{receipt['instance_id']}.json"
        )
        held = original.with_suffix(".held")
        original.rename(held)
        try:
            read(*bundle, *digest, exit_code=1)
        finally:
            held.rename(original)
        assert snapshot(store) == before_store and service.events() == before_service
    assert not settled["batch"]["recovery_required"]
    assert settled["create_proof_sha256"] == commitment
    invoke("resume", *selection)
    replay = cli(tmp_path, "results", "provenance", *selection)
    for name in ("members.jsonl", "results.jsonl", "operations.jsonl"):
        assert (
            companion(replay, name).read_bytes() == companion(final, name).read_bytes()
        )
    assert [event for event in service.events() if event[0] == "POST"] == POSTS
    assert ("GET", "/v1/batches") not in service.events()
    assert (
        read_direct_create_proof(tmp_path, store, service, seal, *proof_options)
        == proof
    )

    for cut in (prepared, final):
        verified = cli(
            tmp_path,
            "results",
            "provenance",
            *selection,
            "--bundle-id",
            cut["manifest"]["bundle_id"],
        )
        assert verified["manifest"] == cut["manifest"]
    assert records(companion(prepared, "results.jsonl")) == []
    assert records(companion(prepared, "operations.jsonl")) == []
    (first_member,) = records(companion(prepared, "members.jsonl"))
    (final_member,) = records(companion(final, "members.jsonl"))
    assert final_member["preparation"] == first_member["preparation"]
    with ReadOnlyRepository(store) as repository:
        (private,) = repository.connection.execute(
            "SELECT record_json FROM batch_facts WHERE entity_id='openai-direct-sender'"
        ).fetchone()
    controls = companion(final, "controls.jsonl").read_bytes()
    for field in ("nonce", "key_mac", "store_sha256"):
        assert json.loads(private)[field].encode() not in controls
    for path in tmp_path.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            for credential in (b"synthetic-batch-key", b"synthetic-replacement-key"):
                assert (
                    credential not in content
                    and bytes_digest(credential).encode() not in content
                )

    envelope = tmp_path / "submission.json"
    envelope.write_text(
        json.dumps(
            {
                "submission": submitted,
                "proof": proof,
                "partial": partial_result,
                "settled": settled,
                "verified_settled_cut": final.get("settled_cut"),
            }
        ),
        encoding="utf-8",
    )
    script = """
args <- commandArgs(TRUE)
read_jsonl <- function(path) lapply(readLines(path, encoding = "UTF-8"),
                                  jsonlite::fromJSON, simplifyVector = FALSE)
saved <- jsonlite::read_json(args[1])
submission <- saved$submission
jobs <- read_jsonl(args[2])
operations <- read_jsonl(args[3])
members <- read_jsonl(args[4])
results <- read_jsonl(args[5])
csv <- read.csv(args[6], colClasses = "character", na.strings = "NA", encoding = "UTF-8")
receipt <- submission$data$create_receipt
proof <- saved$proof
acceptance <- proof$acceptance
stopifnot(proof$proof_version == 1L, proof$state == "accepted",
  acceptance$run_id == submission$run_id,
  acceptance$source_manifest_sha256 == submission$data$source_manifest_sha256,
  acceptance$shard_id == jobs[[1L]]$preparation$shard_id,
  acceptance$submission_id == jobs[[1L]]$submission_id,
  identical(acceptance$create_receipt, receipt),
  identical(saved$partial$create_proof_sha256, proof$create_proof_sha256),
  identical(saved$settled$create_proof_sha256, proof$create_proof_sha256))
if (!is.null(saved$settled$settled_cut)) {
  stopifnot(identical(saved$settled$settled_cut, saved$verified_settled_cut),
    identical(saved$verified_settled_cut$create_proof_sha256, proof$create_proof_sha256),
    identical(saved$verified_settled_cut$model, args[8]))
}
expected <- as.integer(args[7])
stopifnot(submission$run_id == "001", submission$command == "batch submit",
  length(jobs) == 1L, length(operations) == 2L, length(members) == 1L,
  identical(receipt[sort(names(receipt))], operations[[2L]]$receipt),
  receipt$remote_id == jobs[[1L]]$remote_id, receipt$instance_id == jobs[[1L]]$submission_id,
  length(results) == expected, nrow(csv) == expected,
  all(csv$run_id == "001"), all(csv$item_id == "0001"),
  all(csv$manifest_sha256 == submission$data$source_manifest_sha256),
  all(csv$status == "complete"), all(csv$category_label == "0"),
  all(as.numeric(csv$numeric_category_value) == 0), all(is.na(csv$probabilities_json)),
  all(csv$explanation == "Synthetic caf\u00e9"),
  all(csv$model == args[8]), all(csv$mode == "batch_native"))
physical <- members[[1L]]$evidence
stopifnot(physical$usage$total_tokens == 30L, is.null(physical$usage$reported_cost),
  physical$identity$submission_id == receipt$instance_id)
for (i in seq_along(results)) {
  row <- results[[i]]
  coding <- jsonlite::fromJSON(csv$resolved_levels_json[i])
  stopifnot(identical(coding$label, c("0", "1", "2")),
    identical(as.numeric(coding$numeric_value), c(0, 1, 2)),
    is.null(row$probabilities), row$trait_id == csv$trait_id[i],
    row$task_id == csv$task_id[i], row$explanation == csv$explanation[i],
    row$attempt_id == csv$attempt_id[i], row$attempt_id == physical$identity$attempt_id,
    row$request_uid == csv$request_uid[i], row$request_uid == physical$identity$request_uid)
}
"""
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            script,
            str(envelope),
            *(
                str(companion(final, name))
                for name in (
                    "jobs.jsonl",
                    "operations.jsonl",
                    "members.jsonl",
                    "results.jsonl",
                    "results_r.csv",
                )
            ),
            "12" if grouped else "1",
            "gpt-6-luna" if grouped else "gpt-6.1-terra",
        ],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)


@pytest.mark.parametrize("lost", ["upload", "create"])
def test_installed_ordinary_direct_lost_ack(tmp_path: Path, lost: str) -> None:
    store, service, prepared = prepare(tmp_path, grouped=False)
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    seal = prepared["manifest"]["cut"]["source_manifest_sha256"]
    assert (
        read_direct_create_proof(tmp_path, store, service, seal)["state"]
        == "unresolved"
    )
    service.set(f"lose_{lost}_ack", True)
    invoke("submit", *selection, exit_code=3, error_category="partial_completion")
    before = service.events()
    assert before == [("LOOKUP", "openai"), *(POSTS if lost == "create" else POSTS[:1])]
    service.set(f"lose_{lost}_ack", False)
    service.set("comparative_read_only", True)
    proof = read_direct_create_proof(tmp_path, store, service, seal)
    assert proof["state"] == "unresolved"
    assert proof["acceptance"] is None and proof["create_proof_sha256"] is None
    invoke(
        "collect",
        *selection,
        "--wait",
        "--expected-create-proof-sha256",
        "0" * 64,
        key="",
        exit_code=2,
        error_category="validation",
    )
    for command, extra in (
        ("submit", ()),
        ("status", ("--refresh",)),
        ("collect", ("--wait",)),
        ("resume", ()),
    ):
        data = invoke(
            command,
            *selection,
            *extra,
            key="",
            exit_code=3,
            error_category="partial_completion",
        )
        assert data["batch"]["accepted_jobs"] == 0 and "create_receipt" not in data
    assert service.events() == before


@pytest.mark.parametrize("drift", ["after_verification", "after_lookup"])
def test_installed_direct_create_reference_drift(tmp_path: Path, drift: str) -> None:
    store, service, _ = prepare(tmp_path, grouped=False)
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, cut="create_receipt", exit_code=77)
    run = run_directory(store)
    with ReadOnlyRepository(store) as repository:
        (instance_id,) = repository.connection.execute(
            "SELECT instance_id FROM batch_operations WHERE kind='create'"
        ).fetchone()
    name = f"batch/operations/{instance_id}.json"
    path = run / name
    original = path.read_bytes()
    before = service.events()
    service.set("create_reference_drift", drift)
    lookup = drift == "after_lookup"
    invoke(
        "status",
        *selection,
        "--refresh",
        exit_code=3 if lookup else 1,
        error_category="partial_completion" if lookup else "execution",
    )
    assert json.loads(path.read_bytes())["remote_id"] == "batch_other"
    assert service.events() == before + ([("LOOKUP", "openai")] if lookup else [])
    with ReadOnlyRepository(store) as repository:
        assert repository.get_submission("001", instance_id).remote_id == (
            "batch_1" if lookup else None
        )
    service.set("create_reference_drift", None)
    path.unlink()
    artifacts = ArtifactStore(run, create=False)
    artifacts.publish_reference(artifacts.put(original, "application/json"), name)
    assert invoke("submit", *selection, key="")["create_receipt"] == json.loads(
        original
    )
    assert invoke("submit", *selection, key="")["create_receipt"] == json.loads(
        original
    )
    assert service.events() == before + ([("LOOKUP", "openai")] if lookup else [])
    with ReadOnlyRepository(store) as repository:
        (registered,) = repository.connection.execute(
            "SELECT receipt_sha256 FROM batch_facts WHERE kind='operation' AND entity_id=?",
            (instance_id,),
        )
        assert registered[0] == bytes_digest(original)


def test_installed_proof_bound_wait_recovers_original_create(tmp_path: Path) -> None:
    store, service, prepared = prepare(tmp_path, grouped=False)
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection, cut="create_receipt", exit_code=77)
    seal = prepared["manifest"]["cut"]["source_manifest_sha256"]
    proof = read_direct_create_proof(tmp_path, store, service, seal)
    assert proof["state"] == "accepted"
    digest = proof["create_proof_sha256"]
    expected = ("--expected-create-proof-sha256", digest)
    name = f"batch/operations/{proof['acceptance']['submission_id']}.json"
    artifacts = ArtifactStore(run_directory(store), create=False)
    path = artifacts.reference_path(name)
    original = path.read_bytes()
    before = service.events()
    service.set("create_reference_drift", "after_verification")
    invoke(
        "collect",
        *selection,
        "--wait",
        *expected,
        key="",
        exit_code=2,
        error_category="validation",
    )
    assert service.events() == before
    assert invoke("status", *selection, key="")["batch"]["accepted_jobs"] == 0
    assert (
        read_direct_create_proof(tmp_path, store, service, seal, *expected)["state"]
        == "mismatch"
    )
    service.set("create_reference_drift", None)
    path.unlink()
    artifacts.publish_reference(artifacts.put(original, "application/json"), name)
    partial_result = invoke(
        "collect",
        *selection,
        "--wait",
        *expected,
        exit_code=3,
        error_category="partial_completion",
    )
    assert partial_result["batch"]["accepted_jobs"] == 1
    assert partial_result["create_proof_sha256"] == digest
    final = invoke("resume", *selection, *expected)
    assert not final["batch"]["recovery_required"]
    assert final["create_proof_sha256"] == digest
    assert read_direct_create_proof(tmp_path, store, service, seal, *expected) == proof
    assert [event for event in service.events() if event[0] == "POST"] == POSTS


@pytest.mark.parametrize("metadata", ["manifest", "shard", "operation"])
def test_installed_direct_rejects_mismatched_job_metadata(
    tmp_path: Path, metadata: str
) -> None:
    store, service, _ = prepare(tmp_path, grouped=False)
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    invoke("submit", *selection)
    with service.connect() as db:
        (raw,) = db.execute("SELECT body FROM jobs WHERE id='batch_1'").fetchone()
        job = json.loads(raw)
        job["metadata"][f"judgmentllm_{metadata}"] = "wrong"
        db.execute("UPDATE jobs SET body=? WHERE id='batch_1'", (json.dumps(job),))
    before = service.events()
    result = invoke(
        "resume", *selection, exit_code=3, error_category="partial_completion"
    )
    assert result["batch"]["accepted_jobs"] == 1
    assert service.events() == before + [
        ("LOOKUP", "openai"),
        ("GET", "/v1/batches/batch_1"),
    ]
    with ReadOnlyRepository(store) as repository:
        assert (
            repository.connection.execute(
                "SELECT 1 FROM batch_facts WHERE kind='status' OR entity_id LIKE 'openai-ready:%'"
            ).fetchone()
            is None
        )
        assert list(repository.iter_results("001")) == []
    with service.connect() as db:
        db.execute("UPDATE jobs SET body=? WHERE id='batch_1'", (raw,))
    invoke("status", *selection, "--refresh")
    assert [event for event in service.events() if event[0] == "POST"] == POSTS
