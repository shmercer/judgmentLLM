"""Initial-wave reservation evidence in newly prepared offline stores."""

# pyright: reportPrivateUsage=false
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from textwrap import dedent

import pytest
from openai_batch_fixture import specification

from judgmentllm import (
    BatchJobPlanV2,
    BatchJobSizeV1,
    export_batch_provenance,
    plan_batch_jobs,
    prepare_batch,
)
from judgmentllm._batch_wave_reservation import (
    _MEDIA_TYPE,
    read_initial_wave_reservation,
    reserve_initial_wave,
)
from judgmentllm.batch_models import BatchOperationIntentV1, BatchStopV1
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    IntegrityError,
    OwnershipError,
    SubmissionRecord,
)
from judgmentllm.persistence.native_batch import put, register
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository

_TARGETS = BatchJobSizeV1(max_requests=1, max_input_bytes=100_000)


@pytest.fixture
def prepared(tmp_path: Path) -> tuple[Path, BatchJobPlanV2]:
    root = tmp_path / "store"
    prepare_batch(specification(tmp_path), store=root, run_id="001")
    return root, plan_batch_jobs("001", store=root, targets=_TARGETS, schema_version=2)


@contextmanager
def _owned(root: Path) -> Generator[ExecutorOwnership]:
    with Repository(root) as repository:
        ownership = ExecutorOwnership(repository, "001")
        ownership.acquire()
        try:
            yield ownership
        finally:
            ownership.release()


def _child_claim(root: Path, saved: Path) -> int:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""\
                import os
                import sys
                from pathlib import Path

                from judgmentllm import BatchJobPlanV2
                from judgmentllm._batch_wave_reservation import reserve_initial_wave
                from judgmentllm.persistence.models import OwnershipError
                from judgmentllm.persistence.ownership import ExecutorOwnership
                from judgmentllm.persistence.repository import Repository

                repository = Repository(sys.argv[1])
                ownership = ExecutorOwnership(repository, "001")
                try:
                    ownership.acquire()
                except OwnershipError:
                    sys.exit(21)
                plan = BatchJobPlanV2.model_validate_json(Path(sys.argv[2]).read_bytes())
                assert reserve_initial_wave(ownership, plan) is not None
                try:
                    raise TimeoutError("synthetic transport failure after local commit")
                except TimeoutError:
                    os._exit(22)
                """),
            str(root),
            str(saved),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.stderr == ""
    return completed.returncode


def test_initial_wave_survives_contender_and_owner_death_with_saved_cut(
    prepared: tuple[Path, BatchJobPlanV2], tmp_path: Path
) -> None:
    root, plan = prepared
    assert plan.queue is not None and plan.queue.available is None
    v1_json = plan_batch_jobs("001", store=root, targets=_TARGETS).model_dump_json()
    saved = tmp_path / "plan-v2.json"
    saved.write_text(plan.model_dump_json(), encoding="utf-8")
    cut = export_batch_provenance("001", store=root)
    cut_bytes = Path(cut.manifest_path).read_bytes()

    with _owned(root):
        assert _child_claim(root, saved) == 21
    with ReadOnlyRepository(root) as repository:
        assert read_initial_wave_reservation(repository, "001") is None
    assert _child_claim(root, saved) == 22

    with _owned(root) as ownership:
        repository = ownership.repository
        reserved = read_initial_wave_reservation(repository, "001")
        assert reserved is not None
        assert reserved.source_manifest_sha256 == plan.source_manifest_sha256
        assert reserved.job == plan.jobs[0]
        assert reserved.unit == "model_input_tokens"
        assert reserved.planned_demand == plan.jobs[0].estimated_input_tokens
        assert reserved.planned_demand is not None
        digest = bytes_digest(canonical_bytes(reserved))
        reloaded_plan = BatchJobPlanV2.model_validate_json(saved.read_bytes())
        assert reserve_initial_wave(ownership, reloaded_plan) == reserved
        combined = plan_batch_jobs("001", store=root, schema_version=2)
        assert len(combined.jobs) == 1 and len(combined.jobs[0].members) == 2
        with pytest.raises(IntegrityError, match="different initial wave"):
            reserve_initial_wave(ownership, combined)
        assert (
            repository.connection.execute(
                "SELECT sha256 FROM artifacts WHERE run_id='001' AND media_type=?",
                (_MEDIA_TYPE,),
            ).fetchone()[0]
            == digest
        )
        for table in ("batch_operations", "submissions", "batch_facts", "results"):
            assert (
                repository.connection.execute(
                    f"SELECT count(*) FROM {table}"
                ).fetchone()[0]
                == 0
            )
    assert (
        plan_batch_jobs("001", store=root, targets=_TARGETS).model_dump_json()
        == v1_json
    )
    assert (
        plan_batch_jobs("001", store=root, targets=_TARGETS, schema_version=2)
        .model_dump_json()
        .encode()
        == saved.read_bytes()
    )
    reopened = export_batch_provenance(
        "001", store=root, bundle_id=cut.manifest.bundle_id
    )
    assert reopened.manifest == cut.manifest
    assert Path(reopened.manifest_path).read_bytes() == cut_bytes


def test_initial_wave_rejects_changed_plan_and_unprojected_stop(
    prepared: tuple[Path, BatchJobPlanV2],
) -> None:
    root, plan = prepared
    with _owned(root) as ownership:
        repository = ownership.repository
        stale = plan.model_copy(update={"source_manifest_sha256": "f" * 64})
        with pytest.raises(IntegrityError, match="differs from sealed preparation"):
            reserve_initial_wave(ownership, stale)
        put(
            repository,
            "001",
            BatchStopV1(run_id="001", kind="stop"),
            reference="batch/stop.json",
        )
        assert repository.get_run("001").state == "submitted"
        with pytest.raises(IntegrityError, match="durable stop"):
            reserve_initial_wave(ownership, plan)
        assert read_initial_wave_reservation(repository, "001") is None


@pytest.mark.parametrize("submission", ["absent", "pending", "uncertain"])
def test_existing_sender_journal_blocks_new_reservation_even_without_acknowledgement(
    prepared: tuple[Path, BatchJobPlanV2], submission: str
) -> None:
    root, plan = prepared
    with _owned(root) as ownership:
        reserved = (
            reserve_initial_wave(ownership, plan) if submission != "absent" else None
        )
        if submission != "absent":
            assert reserved is not None
        owner = ownership.owner
        assert owner is not None
        repository = ownership.repository
        store = ArtifactStore(repository.run_directory("001"), create=False)
        body = store.put(b'{"synthetic":true}', "application/json")
        intent = BatchOperationIntentV1(
            run_id="001",
            shard_id=plan.jobs[0].members[0].source_shard_id,
            logical_id="b" * 64,
            instance_id="c" * 64,
            sequence=1,
            kind="create",
            service_id="synthetic",
            manifest_sha256=plan.source_manifest_sha256,
            payload_sha256=body.sha256,
            owner_token=owner.token,
        )
        with repository.execution_transaction("001", owner.token):
            artifact = put(repository, "001", intent)
            register(repository, "001", artifact)
            register(repository, "001", body)
            repository.connection.execute(
                "INSERT INTO batch_operations VALUES (?,?,?,?,?,?,?,?)",
                (
                    intent.run_id,
                    intent.logical_id,
                    intent.instance_id,
                    intent.sequence,
                    intent.kind,
                    intent.shard_id,
                    artifact.sha256,
                    canonical_bytes(intent).decode(),
                ),
            )
            if submission != "absent":
                repository._insert(
                    "submissions",
                    SubmissionRecord(
                        run_id="001",
                        submission_id=intent.instance_id,
                        correlation_id=intent.instance_id,
                        payload_sha256=intent.payload_sha256,
                        batch_uid=intent.shard_id,
                    ),
                )
                repository.transition(
                    "submission", "001", intent.instance_id, "submitting"
                )
                if submission == "uncertain":
                    repository.transition(
                        "submission", "001", intent.instance_id, "uncertain"
                    )
    with _owned(root) as ownership:
        with pytest.raises(IntegrityError, match="operation intent or submission"):
            reserve_initial_wave(ownership, plan)
        assert read_initial_wave_reservation(ownership.repository, "001") == reserved


def test_rolled_back_registration_never_debits_the_run(
    prepared: tuple[Path, BatchJobPlanV2], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, plan = prepared
    original = Repository._register_artifact

    def interrupt(
        repository: Repository,
        run_id: str,
        identity: ArtifactIdentity,
        *,
        event_state: str | None = None,
    ) -> None:
        original(repository, run_id, identity, event_state=event_state)
        if identity.media_type == _MEDIA_TYPE:
            raise OSError("synthetic interruption before commit")

    with _owned(root) as ownership, monkeypatch.context() as patches:
        patches.setattr(Repository, "_register_artifact", interrupt)
        with pytest.raises(OSError, match="before commit"):
            reserve_initial_wave(ownership, plan)
    with pytest.raises(OwnershipError):
        reserve_initial_wave(ownership, plan)
    with _owned(root) as restarted:
        assert read_initial_wave_reservation(restarted.repository, "001") is None
        assert reserve_initial_wave(restarted, plan) is not None
