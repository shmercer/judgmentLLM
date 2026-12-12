"""Exact, offline job sizing from public Batch preparation."""

import json
from pathlib import Path
from typing import cast

import pytest
from assessment_fixture import assessment_case
from fixture_artifacts import snapshot
from gemini_fixture import batch_preparation_case
from test_batch_preparation_rejections import corrupt_row
from test_native_batch import batch_spec, service_counts

from judgmentllm import (
    BatchJobSizeV1,
    BatchLimitsV1,
    BatchMockOptions,
    GenerationSpec,
    get_batch_crosswalk,
    get_batch_status,
    plan_batch_jobs,
    prepare_batch,
    submit_batch,
)
from judgmentllm.batch_models import (
    AnthropicBatchShardV1,
    BatchMemberV1,
    BatchShardV1,
    OpenAIBatchShardV1,
)
from judgmentllm.io import write_jsonl
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.models import ResponseItem
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.native_batch import put, register
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository


def shard_bytes(root: Path, model: type[BatchShardV1]) -> bytes:
    with ReadOnlyRepository(root) as repository:
        (raw,) = repository.connection.execute(
            "SELECT record_json FROM batch_preparations WHERE run_id='001'"
        ).fetchall()
        shard = model.model_validate_json(raw[0])
        return ArtifactStore(repository.run_directory("001"), create=False).read(
            shard.input
        )


def test_fewer_requests_per_candidate_job_preserve_original_members(
    tmp_path: Path,
) -> None:
    spec = batch_spec(tmp_path, responses=5, traits=2, grouped=True)
    root = tmp_path / "store"
    prepared = prepare_batch(
        spec,
        store=root,
        run_id="001",
        mock=BatchMockOptions(limits=BatchLimitsV1(max_members=3)),
    )
    default = plan_batch_jobs("001", store=root)
    before = snapshot(root)
    targets = BatchJobSizeV1(max_requests=2, max_input_bytes=32 * 1024**2)
    plan = plan_batch_jobs("001", store=root, targets=targets)
    assert plan == plan_batch_jobs("001", store=root, targets=targets)
    assert [len(job.members) for job in default.jobs] == [3, 2]
    assert [len(job.members) for job in plan.jobs] == [2, 2, 1]
    assert [job.ordinal for job in plan.jobs] == [0, 1, 2]
    original = tuple(member for job in default.jobs for member in job.members)
    assert [member.position for member in original] == list(range(5))
    assert tuple(member for job in plan.jobs for member in job.members) == original
    assert (
        plan.jobs[1].members[0].source_shard_id
        != plan.jobs[1].members[1].source_shard_id
    )
    assert plan.provider_limits is plan.route_limits is plan.queue is None
    assert plan.preparation_limits.max_requests == 3
    assert plan.effective_limits.max_requests == 2
    assert plan.source_manifest_sha256 == prepared.source_manifest_sha256
    assert prepared.batch.jobs == 2
    assert plan.execution_readiness == "not_assessed"
    assert snapshot(root) == before
    assert service_counts(root) == {"forwards": 0, "jobs": 0, "cancelled": 0}


def test_minimal_capture_cannot_prove_individual_row_bytes(tmp_path: Path) -> None:
    spec = batch_spec(tmp_path, capture="minimal")
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001")
    before = snapshot(root)
    with pytest.raises(LifecycleError, match="requires retained shard input") as error:
        plan_batch_jobs("001", store=root)
    assert error.value.category == "unsupported_capability"
    assert snapshot(root) == before


@pytest.mark.parametrize("fault", ["same-total-length-swap", "row-digest"])
def test_planning_checks_receipts_against_unchanged_sealed_input(
    tmp_path: Path, fault: str
) -> None:
    spec = batch_spec(tmp_path)
    write_jsonl(
        spec.input.path,
        (
            ResponseItem(item_id="001", text="Short."),
            ResponseItem(item_id="002", text="Longer synthetic response with 雪."),
        ),
    )
    root = tmp_path / "store"
    prepared = prepare_batch(spec, store=root, run_id="001")
    targets = BatchJobSizeV1(max_requests=1, max_input_bytes=16 * 1024**2)
    normal = plan_batch_jobs("001", store=root, targets=targets)
    raw = shard_bytes(root, BatchShardV1)
    left, right = raw.splitlines(keepends=True)
    assert len(left) != len(right)
    assert [job.input_bytes for job in normal.jobs] == [len(left), len(right)]

    # Replace the selected registration with a valid content-addressed receipt.
    # Existing receipt and shard-index verification can both still pass.
    with Repository(root) as repository, repository.transaction():
        first, second = (
            BatchMemberV1.model_validate_json(row[0])
            for row in repository.connection.execute(
                "SELECT record_json FROM batch_prepared_members ORDER BY position"
            )
        )
        changed = (
            (
                first.model_copy(update={"row_bytes": second.row_bytes}),
                second.model_copy(update={"row_bytes": first.row_bytes}),
            )
            if fault == "same-total-length-swap"
            else (
                first.model_copy(update={"row_sha256": bytes_digest(b"wrong row")}),
                second,
            )
        )
        artifacts = [put(repository, "001", member) for member in changed]
        for artifact in artifacts:
            register(repository, "001", artifact)
    for member, artifact in zip(changed, artifacts, strict=True):
        corrupt_row(
            root,
            "batch_prepared_members",
            "UPDATE batch_prepared_members SET record_json=?,receipt_sha256=? "
            "WHERE run_id=? AND position=?",
            (canonical_bytes(member).decode(), artifact.sha256, "001", member.position),
        )

    assert shard_bytes(root, BatchShardV1) == raw
    assert (
        get_batch_status("001", store=root).source_manifest_sha256
        == prepared.source_manifest_sha256
    )
    with pytest.raises(LifecycleError, match="durable run integrity") as error:
        plan_batch_jobs("001", store=root, targets=targets)
    assert error.value.category == "execution"


def test_anthropic_exact_wrapper_comma_and_occurrence_boundaries(
    tmp_path: Path,
) -> None:
    spec, dependency, responses = assessment_case(
        tmp_path,
        provider="anthropic",
        endpoint="messages",
        mechanism="anthropic.messages.output_config.format",
        policy="native",
        layout="together",
        explanations=False,
        grouped=False,
        pairwise=True,
        ties=False,
        generation=GenerationSpec(max_output_tokens=2048),
        strict=False,
    )
    assert spec.pairs is not None
    pair = dependency.request.pair
    assert pair is not None
    # Exercise Messages framing across read buffers, including braces and quotes
    # from the rendered text that have no structural meaning in the request.
    responses["001"] = responses["001"].model_copy(
        update={"text": ('Escaped \\ text },{"custom_id": "雪"}\n' * 260)}
    )
    write_jsonl(spec.input.path, responses.values())
    # Independent physical occurrences of the same assessment, including a reversal.
    write_jsonl(
        spec.pairs.path,
        (
            pair.model_copy(update={"pair_uid": "001"}),
            pair.model_copy(
                update={"pair_uid": "002", "presented_order": ["001", "002"]}
            ),
            pair.model_copy(update={"pair_uid": "003"}),
        ),
    )
    spec = spec.model_copy(
        update={
            "model": "claude-haiku-5-5",
            "account_scope": None,
            "capture": "full",
            "execution": spec.execution.model_copy(update={"mode": "batch_native"}),
        }
    )
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001")
    plan = plan_batch_jobs("001", store=root)
    assert plan.provider_limits is not None and plan.route_limits is not None
    assert (
        plan.provider_limits.max_requests,
        plan.provider_limits.max_input_bytes,
    ) == (100_000, 256_000_000)
    assert plan.effective_limits == BatchJobSizeV1(
        max_requests=27, max_input_bytes=100_000
    )
    assert plan.route_limits.max_result_source_bytes == 1_769_472
    assert plan.route_limits.max_result_record_bytes == 65_536
    assert plan.queue is not None
    assert (
        plan.queue.unit,
        plan.queue.model,
        plan.queue.available,
        plan.queue.demand,
    ) == ("shared_queued_requests", None, None, 3)

    (job,) = plan.jobs
    raw = shard_bytes(root, AnthropicBatchShardV1)
    frame = b'{"requests":['
    assert raw.startswith(frame) and raw.endswith(b"]}")
    assert job.input_bytes == len(raw)
    records = raw[len(frame) : -2].split(b',{"custom_id":')
    rows = (records[0], *(b'{"custom_id":' + row for row in records[1:]))
    assert len(rows) == len(job.members) == 3
    assert len(rows[0]) > 8192
    assert "雪".encode() in raw
    crosswalk = get_batch_crosswalk("001", store=root)
    for row, member, link in zip(rows, job.members, crosswalk.rows, strict=True):
        assert (len(row), bytes_digest(row)) == (member.row_bytes, member.row_sha256)
        assert json.loads(row)["custom_id"] == member.member_key == link.member_key
        assert member.attempt_id == link.attempt_id
    assert [link.pair_uid for link in crosswalk.rows] == ["001", "002", "003"]

    exact = len(frame + b",".join(rows[:2]) + b"]}")
    for cap, counts in ((exact, [2, 1]), (exact - 1, [1, 1, 1])):
        bounded = plan_batch_jobs(
            "001",
            store=root,
            available_queue=0,
            targets=BatchJobSizeV1(
                max_requests=27,
                max_input_bytes=cap,
            ),
        )
        assert bounded.queue is not None and bounded.queue.available == 0
        assert [len(j.members) for j in bounded.jobs] == counts
        assert all(j.input_bytes <= cap for j in bounded.jobs)
        assert tuple(m for j in bounded.jobs for m in j.members) == job.members
        if cap == exact:
            assert bounded.jobs[0].input_bytes == exact
    one = len(frame + rows[0] + b"]}")
    with pytest.raises(LifecycleError, match="position 0 needs .* including framing"):
        plan_batch_jobs(
            "001",
            store=root,
            targets=BatchJobSizeV1(
                max_requests=27,
                max_input_bytes=one - 1,
            ),
        )


def test_openai_exact_jsonl_and_model_token_allowance(tmp_path: Path) -> None:
    spec, _, responses = assessment_case(
        tmp_path,
        provider="openai",
        endpoint="responses",
        policy="native",
        mechanism="openai.responses.text.format",
        layout="together",
        explanations=False,
        grouped=True,
        pairwise=False,
        ties=False,
        generation=GenerationSpec(max_output_tokens=256),
        strict=False,
    )
    write_jsonl(spec.input.path, responses.values())
    spec = spec.model_copy(
        update={
            "account_scope": None,
            "capture": "full",
            "execution": spec.execution.model_copy(update={"mode": "batch_native"}),
        }
    )
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001")
    rows = shard_bytes(root, OpenAIBatchShardV1).splitlines(keepends=True)
    cap = max(map(len, rows))
    plan = plan_batch_jobs(
        "001",
        store=root,
        available_queue=8_000,
        targets=BatchJobSizeV1(
            max_requests=5_000,
            max_input_bytes=cap,
        ),
    )
    assert plan.provider_limits is not None and plan.route_limits is not None
    assert (
        plan.provider_limits.max_requests,
        plan.provider_limits.max_input_bytes,
    ) == (50_000, 200_000_000)
    assert plan.effective_limits == BatchJobSizeV1(
        max_requests=1000, max_input_bytes=cap
    )
    assert plan.route_limits.max_result_source_bytes == 8 * 1024**2
    assert plan.queue is not None
    assert (
        plan.queue.unit,
        plan.queue.model,
        plan.queue.available,
        plan.queue.demand,
    ) == (
        "model_input_tokens",
        spec.model,
        8_000,
        None,
    )
    for row, job in zip(rows, plan.jobs, strict=True):
        (member,) = job.members
        assert row.endswith(b"\n") and len(row) == job.input_bytes == member.row_bytes
        assert bytes_digest(row) == member.row_sha256


def test_gemini_offline_sizing_uses_smaller_execution_envelope(tmp_path: Path) -> None:
    spec = batch_preparation_case(tmp_path)
    write_jsonl(
        spec.input.path,
        (
            ResponseItem(item_id=f"{n:03d}", text="Synthetic Batch request 雪")
            for n in range(17)
        ),
    )
    root = tmp_path / "store"
    prepared = prepare_batch(spec, store=root, run_id="001")
    plan = plan_batch_jobs("001", store=root)
    assert prepared.batch.jobs == 1 and prepared.batch.accepted_jobs == 0
    assert [len(job.members) for job in plan.jobs] == [16, 1]
    assert plan.provider_limits is not None and plan.route_limits is not None
    assert plan.provider_limits.max_requests is None
    assert plan.provider_limits.max_input_bytes == 2_000_000_000
    assert plan.effective_limits == BatchJobSizeV1(
        max_requests=16, max_input_bytes=16 * 1024**2
    )
    assert plan.route_limits.max_result_source_bytes == 65_536
    assert plan.queue is not None and plan.queue.unit == "model_input_tokens"
    assert (
        plan.queue.model == spec.model
        and plan.queue.available is plan.queue.demand is None
    )
    with pytest.raises(LifecycleError) as rejected:
        submit_batch("001", store=root)
    assert rejected.value.category == "unsupported_capability"


def test_empty_plan_and_invalid_queue_allowance(tmp_path: Path) -> None:
    spec = batch_preparation_case(tmp_path, empty=True)
    root = tmp_path / "store"
    prepare_batch(spec, store=root, run_id="001")
    assert plan_batch_jobs("001", store=root).jobs == ()
    for invalid in (-1, cast(int, True), cast(int, 0.5)):
        with pytest.raises(LifecycleError, match="nonnegative integer"):
            plan_batch_jobs("001", store=root, available_queue=invalid)
