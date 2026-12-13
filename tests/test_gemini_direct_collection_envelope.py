"""The sealed Gemini Developer result File boundary for grouped rubric work."""

import json
from base64 import b64encode
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_anthropic_direct_collection_envelope import explanation
from test_gemini_batch import facts
from test_gemini_batch_study import installed_cli

from judgmentllm import (
    BatchControlOptionsV1,
    export_run_results,
    native_batch,
    plan_batch_jobs,
)
from judgmentllm.batch_models import (
    GEMINI_DIRECT_RESULT_FILE_BYTES,
    BatchMemberReceiptV1,
)
from judgmentllm.gemini_batch_models import (
    GeminiBatchCreateReceiptV1,
    GeminiBatchEOFV1,
    GeminiBatchEOFV2,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.preparation import PreparationError, open_prepared_run, prepare_run
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV16,
    ExecutableRunManifestV17,
)
from judgmentllm.results import RubricResult
from scripts.gemini_batch_fixture import INPUT, JOB, Service, installed, write_case

_MODEL = "gemini-3.8-flash"
_MEMBERS = 16
_FILE_LIMIT = 65_536
_LABELS = {"01": "top", "02": "001"}
_CODES = {"01": 7, "02": 1}
_OUTPUT_CAP = 2_048
_USAGE = (640, 1_024, 1_664)


def _explanation(item: str, trait: str, *, oversized: bool) -> str:
    paragraphs = explanation(item, trait).split("\n\n")[: 3 if trait == "01" else 2]
    if not oversized and trait == "01":
        paragraphs[-1] = paragraphs[-1].rsplit(". ", 1)[0] + "."
    return "\n\n".join(paragraphs)


def _result_row(key: str, item: str, *, oversized: bool) -> bytes:
    scores = [
        {
            "trait_id": trait,
            "category_label": label,
            "explanation": _explanation(item, trait, oversized=oversized),
        }
        for trait, label in _LABELS.items()
    ]
    return canonical_bytes(
        {
            "key": key,
            "response": {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": canonical_bytes({"scores": scores}).decode()}
                            ],
                        },
                    }
                ],
                "modelVersion": "synthetic-envelope",
                "usageMetadata": dict(
                    zip(
                        ("promptTokenCount", "candidatesTokenCount", "totalTokenCount"),
                        _USAGE,
                        strict=True,
                    )
                ),
            },
        }
    )


def _create_receipt(root: Path) -> GeminiBatchCreateReceiptV1:
    (body,) = (
        body
        for body in facts(root, "")
        if body.get("record_type") == "gemini_batch_create_v1"
    )
    return GeminiBatchCreateReceiptV1.model_validate(body)


@pytest.mark.parametrize(
    "extended, count, expected_sizes",
    [
        pytest.param(True, 17, (16, 1), id="v17-two-shards"),
        pytest.param(True, 16, (16,), id="v17-one-shard"),
        pytest.param(False, 17, (16, 1), id="v16-two-shards"),
    ],
)
def test_gemini_direct_seal_validates_final_shards(
    tmp_path: Path, extended: bool, count: int, expected_sizes: tuple[int, ...]
) -> None:
    config = write_case(tmp_path, count=count)
    root = tmp_path / "store"
    source = tmp_path / "responses.jsonl"
    originals = (config.read_bytes(), source.read_bytes())
    service = Service(tmp_path)
    with installed(service, developer_wire=True):
        if extended and len(expected_sizes) == 2:
            with pytest.raises(PreparationError, match="at most one rubric shard"):
                with prepare_run(
                    config,
                    store=root,
                    run_id="001",
                    _gemini_execution=True,
                    _gemini_direct_envelope=True,
                ):
                    pytest.fail("two-shard V17 preparation returned successfully")
            with ReadOnlyRepository(root) as repository:
                shard_sizes = tuple(
                    size
                    for (size,) in repository.connection.execute(
                        "SELECT json_extract(record_json, '$.member_count') "
                        "FROM batch_preparations WHERE run_id=? ORDER BY ordinal",
                        ("001",),
                    )
                )
                assert shard_sizes == expected_sizes
                assert repository.get_run("001").manifest_sha256 is None
                assert not (repository.run_directory("001") / "manifest.json").exists()
            with pytest.raises(PreparationError, match="requires a sealed run"):
                open_prepared_run("001", store=root)
        else:
            with prepare_run(
                config,
                store=root,
                run_id="001",
                _gemini_execution=True,
                _gemini_direct_envelope=extended,
            ) as prepared:
                manifest = prepared.manifest
                assert type(manifest) is (
                    ExecutableRunManifestV17 if extended else ExecutableRunManifestV16
                )
                shards = tuple(
                    iter_verified_batch_shards(prepared.repository, manifest)
                )
                assert tuple(len(members) for _, members in shards) == expected_sizes
                directory = prepared.repository.run_directory("001")
                raw = (directory / "manifest.json").read_bytes()
                seal = prepared.manifest_sha256
                assert raw == canonical_bytes(manifest)
                assert seal == bytes_digest(raw)
            with open_prepared_run("001", store=root) as reopened:
                assert reopened.manifest_sha256 == seal
                reopened_manifest = reopened.manifest
                assert isinstance(reopened_manifest, ExecutableRunManifestV16)
                assert reopened_manifest == manifest
                reopened_shards = tuple(
                    iter_verified_batch_shards(reopened.repository, reopened_manifest)
                )
                assert reopened_shards == shards
            assert (directory / "manifest.json").read_bytes() == raw
    assert service.calls() == []
    assert (config.read_bytes(), source.read_bytes()) == originals


@pytest.mark.serial
@pytest.mark.parametrize(
    "extended, large, unknown_size, reject, foreign_row",
    [
        pytest.param(False, False, False, False, False, id="v16-fits"),
        pytest.param(False, True, False, True, False, id="v16-above-bound"),
        pytest.param(True, True, False, False, False, id="v17-known-size"),
        pytest.param(True, True, True, False, False, id="v17-unknown-size"),
        pytest.param(True, True, False, True, False, id="v17-above-bound-known"),
        pytest.param(True, True, True, True, False, id="v17-above-bound-unknown"),
        pytest.param(True, True, False, False, True, id="v17-foreign-row"),
    ],
)
def test_gemini_direct_grouped_result_file_boundary(
    tmp_path: Path,
    extended: bool,
    large: bool,
    unknown_size: bool,
    reject: bool,
    foreign_row: bool,
) -> None:
    config = write_case(tmp_path, count=_MEMBERS)
    data = json.loads(config.read_bytes())
    data["model"] = _MODEL
    data["prompt"] = {
        "structured_output": "native",
        "native_mechanism": "gemini.generate_content.response_json_schema",
    }
    data["execution"]["explanations"] = True
    data["generation"] = {"max_output_tokens": _OUTPUT_CAP}
    config.write_bytes(canonical_bytes(data))
    root = tmp_path / "store"
    service = Service(tmp_path)
    service.set("model", f"models/{_MODEL}")
    service.set("developer_wire", True)
    service.set("omit_result_size", unknown_size)
    with installed(service, developer_wire=True):
        if extended:
            with prepare_run(
                config,
                store=root,
                run_id="001",
                exhaustive_rendering=True,
                _gemini_execution=True,
                _gemini_direct_envelope=True,
            ):
                pass
        else:
            native_batch.prepare_batch(
                config, store=root, run_id="001", enable_remote=True
            )
    assert service.calls() == []
    plan = plan_batch_jobs("001", store=root)
    limits = plan.route_limits
    assert limits is not None
    assert (limits.input.max_requests, limits.input.max_input_bytes) == (
        _MEMBERS,
        16 * 1024**2,
    )
    source_limit = GEMINI_DIRECT_RESULT_FILE_BYTES if extended else _FILE_LIMIT
    assert (limits.max_result_record_bytes, limits.max_result_source_bytes) == (
        _FILE_LIMIT,
        source_limit,
    )
    (job,) = plan.jobs
    expected: dict[str, tuple[str, dict[str, str]]] = {}
    with open_prepared_run("001", store=root) as prepared:
        manifest = prepared.manifest
        assert (
            type(manifest)
            is (ExecutableRunManifestV17 if extended else ExecutableRunManifestV16)
            and not manifest.native_comparative
        )
        assert prepared.manifest_sha256 == plan.source_manifest_sha256
        if isinstance(manifest, ExecutableRunManifestV17):
            assert manifest.max_result_file_bytes == source_limit
            assert manifest.batch_context.max_source_bytes == _FILE_LIMIT
            fields = manifest.model_dump_json()
            with pytest.raises(ValidationError):
                ExecutableRunManifestV16.model_validate_json(fields)
            without_ceiling = json.loads(fields)
            del without_ceiling["max_result_file_bytes"]
            with pytest.raises(ValidationError):
                ExecutableRunManifestV17.model_validate_json(
                    canonical_bytes(without_ceiling)
                )
        ((shard, members),) = iter_verified_batch_shards(prepared.repository, manifest)
        sealed = prepared.store.read(shard.input)
        assert job.input_bytes == len(sealed) == shard.input.byte_length
        assert len(members) == len(job.members) == _MEMBERS
        for row, member, planned in zip(
            sealed.splitlines(keepends=True), members, job.members, strict=True
        ):
            assert (
                planned.member_key,
                planned.request_uid,
                planned.attempt_id,
                planned.position,
            ) == (
                member.member_key,
                member.request_uid,
                member.attempt_id,
                member.position,
            )
            assert (len(row), bytes_digest(row)) == (
                planned.row_bytes,
                planned.row_sha256,
            )
            compiled = json.loads(row)
            assert compiled["key"] == member.member_key
            generation = compiled["request"]["generationConfig"]
            assert (
                generation["maxOutputTokens"] == _OUTPUT_CAP
                and "responseJsonSchema" in generation
            )
            request = prepared.dependency_for_request(member.request_uid).request
            assert request.response is not None
            expected[member.member_key] = (
                request.response.item_id,
                {task.trait_id: task.task_id for task in request.tasks},
            )
    with installed(service, developer_wire=True):
        submitted = native_batch.submit_batch("001", store=root)
    assert submitted.batch.jobs == submitted.batch.accepted_jobs == 1
    receipt = _create_receipt(root)
    assert (receipt.remote_id, receipt.input.file, receipt.member_count) == (
        JOB,
        INPUT,
        _MEMBERS,
    )
    assert (receipt.input.size, receipt.input.sha256) == (
        len(sealed),
        bytes_digest(sealed),
    )
    assert service.get("keys") == list(expected)
    assert service.get("digest") == b64encode(receipt.input.sha256.encode()).decode()

    result_rows = {
        key: _result_row(key, item, oversized=large)
        for key, (item, _) in reversed(tuple(expected.items()))
    }
    raw = b"\n".join(result_rows.values()) + b"\n"
    assert max(map(len, result_rows.values())) + 1 < _FILE_LIMIT
    assert len(raw) == (66_448 if large else 64_416)
    assert (len(raw) > _FILE_LIMIT) == large
    if foreign_row:
        foreign_key = "f" * 64
        assert foreign_key not in expected
        raw += _result_row(foreign_key, "foreign sentinel", oversized=True) + b"\n"
    if extended and reject:
        # Two copies still fit the physical-record admission count. The File
        # must fail on aggregate bytes before any row can produce evidence.
        raw *= 2
        assert source_limit < len(raw) < source_limit + 2_048
    service.set("result", raw.decode())
    if extended:
        with pytest.raises(LifecycleError, match="remote controls are disabled"):
            native_batch.resume_batch("001", store=root)

    if not reject:
        with installed(service, developer_wire=True):
            unfit = native_batch.collect_batch(
                "001",
                store=root,
                wait=True,
                options=BatchControlOptionsV1(max_io_steps=420),
            )
        assert unfit.collection is not None
        assert unfit.collection.codes == ("collection_budget_unfit",)
        assert not facts(root, "gemini-admission:") and "media" not in service.calls()
    with installed(service, developer_wire=True):
        first = native_batch.collect_batch(
            "001",
            store=root,
            wait=True,
            options=BatchControlOptionsV1(max_result_rows=1),
        )
    selection = ("--run", "001", "--store", str(root))
    if reject:
        assert first.outcome == "error" and first.batch.missing_members == _MEMBERS
        assert first.collection is not None and first.collection.codes == (
            "source_integrity",
        )
        assert service.calls()[-1] == ("media" if unknown_size else "file")
        assert bool(facts(root, "gemini-file:")) is unknown_size
        assert bool(facts(root, "gemini-admission:")) is unknown_size
        for prefix in ("gemini-eof:", "gemini-source:"):
            assert not facts(root, prefix)
        restarted = installed_cli(tmp_path, "batch", "resume", *selection, expected=1)[
            "data"
        ]
        assert restarted["batch"]["missing_members"] == _MEMBERS
        assert restarted["collection"]["codes"] == ["source_integrity"]
        with ReadOnlyRepository(root) as repository:
            assert list(repository.iter_results("001")) == []
            for table in ("batch_member_receipts", "observations"):
                assert (
                    repository.connection.execute(
                        f"SELECT count(*) FROM {table}"
                    ).fetchone()[0]
                    == 0
                )
        assert service.calls().count("media") == int(unknown_size)
    else:
        assert (
            first.outcome == "partial" and first.batch.missing_members == _MEMBERS - 1
        )
        checkpoint = native_batch.export_batch_provenance("001", store=root)
        saved_cut = Path(checkpoint.manifest_path).read_bytes()
        restarted = installed_cli(
            tmp_path, "batch", "resume", *selection, expected=3 if foreign_row else 0
        )["data"]
        assert restarted["batch"]["missing_members"] == 0
        (proof_raw,) = facts(root, "gemini-eof:")
        proof_model = GeminiBatchEOFV2 if extended else GeminiBatchEOFV1
        proof = proof_model.model_validate_json(canonical_bytes(proof_raw))
        assert proof.binding.submission_id == receipt.instance_id
        assert proof.binding.size == (None if unknown_size else len(raw))
        assert proof.scan is not None
        if foreign_row:
            assert proof.scan.unknown_key_rows == 1
            assert proof.scan.byte_length is proof.scan.local_sha256 is None
        else:
            assert (proof.scan.byte_length, proof.scan.local_sha256) == (
                len(raw),
                bytes_digest(raw),
            )
        if extended:
            with pytest.raises(ValidationError):
                GeminiBatchEOFV1.model_validate_json(canonical_bytes(proof_raw))
            above_ceiling = proof.model_dump(mode="json")
            above_ceiling["binding"]["size"] = source_limit + 1
            above_ceiling["scan"]["byte_length"] = source_limit + 1
            with pytest.raises(ValidationError):
                GeminiBatchEOFV2.model_validate_json(canonical_bytes(above_ceiling))
        assert tuple(row.key for row in proof.rows) == tuple(result_rows)
        assert facts(root, "gemini-source:")[-1]["exhausted"] is True
        with ReadOnlyRepository(root) as repository:
            store = ArtifactStore(repository.run_directory("001"), create=False)
            results = list(repository.iter_results("001"))
            receipts = [
                BatchMemberReceiptV1.model_validate_json(record)
                for (record,) in repository.connection.execute(
                    "SELECT record_json FROM batch_member_receipts ORDER BY rowid"
                )
            ]
            assert len(results) == 2 * _MEMBERS
            assert (
                len(receipts)
                == len({row.identity.observation_id for row in receipts})
                == _MEMBERS
            )
            assert (
                repository.connection.execute(
                    "SELECT count(*) FROM observations"
                ).fetchone()[0]
                == _MEMBERS
            )
            planned_by_key = {member.member_key: member for member in job.members}
            for position, member_receipt in enumerate(receipts):
                key = member_receipt.member_key
                member_plan = planned_by_key[key]
                identity = member_receipt.identity
                assert (identity.run_id, identity.request_uid, identity.attempt_id) == (
                    "001",
                    member_plan.request_uid,
                    member_plan.attempt_id,
                )
                assert (identity.submission_id, member_receipt.source_position) == (
                    receipt.instance_id,
                    position,
                )
                assert member_receipt.source_id == proof.binding.source_id
                usage = member_receipt.usage
                assert (
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.total_tokens,
                ) == _USAGE
                assert usage.reported_model == "synthetic-envelope"
                assert member_receipt.disposition == "exact"
                assert store.read(member_receipt.retained) == result_rows[key]
                item, tasks = expected[key]
                grouped = [
                    row for row in results if row.attempt_id == identity.attempt_id
                ]
                assert len(grouped) == len(tasks)
                for row in grouped:
                    assert isinstance(row, RubricResult)
                    assert (row.item_id, row.task_id, row.request_uid) == (
                        item,
                        tasks[row.trait_id],
                        identity.request_uid,
                    )
                    assert row.category_label == _LABELS[row.trait_id]
                    assert row.primary_score == _CODES[row.trait_id]
                    assert (
                        row.primary_score_kind == "category_code"
                        and row.probabilities is None
                    )
                    assert row.explanation == _explanation(
                        item, row.trait_id, oversized=large
                    )
                    assert row.status == "complete"
        assert service.calls().count("media") == 2
        reopened = native_batch.export_batch_provenance(
            "001", store=root, bundle_id=checkpoint.manifest.bundle_id
        )
        assert reopened.manifest == checkpoint.manifest
        assert Path(reopened.manifest_path).read_bytes() == saved_cut
        if extended and unknown_size:
            complete = native_batch.export_batch_provenance("001", store=root)
            assert complete.manifest.cut.member_receipt_count == _MEMBERS
            assert (
                native_batch.export_batch_provenance(
                    "001", store=root, bundle_id=complete.manifest.bundle_id
                ).manifest
                == complete.manifest
            )
            for export in (
                export_run_results("001", store=root),
                export_run_results("001", store=root, format="csv", view="r"),
            ):
                assert export.row_count == 2 * _MEMBERS and not export.incomplete_source
    assert _create_receipt(root) == receipt
    assert service.calls()[:4] == ["start", "finalize", "input", "create"]
    assert all(
        service.calls().count(stage) == 1 for stage in ("start", "finalize", "create")
    )
