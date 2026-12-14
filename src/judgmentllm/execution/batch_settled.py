"""Original receipt and store binding for an ordinary settled Batch audit."""

from pathlib import Path

from judgmentllm.batch_models import BatchSettledCutV1
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation.freezing import regular_file_stat
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    NativeBatchManifest,
)

SETTLED_CUT_EVENT = "batch-settled-cut-v1"


def read_settled_registration(
    repository: Repository, store: ArtifactStore, run_id: str
) -> tuple[BatchSettledCutV1, int] | None:
    rows = repository.connection.execute(
        "SELECT entity_id,event_seq FROM events WHERE run_id=? AND kind='artifact_registered' "
        "AND entity_kind='artifact' AND new_state=? LIMIT 2",
        (run_id, SETTLED_CUT_EVENT),
    ).fetchall()
    if not rows:
        return None
    if len(rows) != 1:
        raise IntegrityError("Batch run has conflicting settled audit registrations")
    digest, sequence = rows[0]
    raw = store.read(repository.get_registered_artifact(run_id, digest), max_bytes=4096)
    cut = BatchSettledCutV1.model_validate_json(raw)
    if canonical_bytes(cut) != raw or cut.run_id != run_id:
        raise IntegrityError("Batch settled audit registration differs from the run")
    return cut, sequence


def settled_store_sha256(root: Path) -> str:
    directory = root.stat()
    registry = regular_file_stat(root / "registry.sqlite3")
    if not directory.st_ino or not registry.st_ino:
        raise IntegrityError("Batch settled audit store identity is unavailable")
    return semantic_digest(
        "batch-settled-store-v1",
        [
            str(root),
            directory.st_dev,
            directory.st_ino,
            registry.st_dev,
            registry.st_ino,
        ],
    )


def verify_settled_create(
    repository: ReadOnlyRepository,
    manifest: NativeBatchManifest,
    seal: str,
    commitment: str,
    *,
    bounded_reads: bool = False,
) -> tuple[str, str]:
    if manifest.task_kind == "rubric" and isinstance(
        manifest, ExecutableRunManifestV13
    ):
        from judgmentllm.execution._openai_batch_admission import (
            read_ordinary_direct_create_proof,
        )

        proof = read_ordinary_direct_create_proof(
            repository, manifest.run_id, seal, commitment, bounded_reads=bounded_reads
        )
    elif manifest.task_kind == "rubric" and isinstance(
        manifest, ExecutableRunManifestV14
    ):
        from judgmentllm.execution.anthropic_batch import read_ordinary_create_proof

        proof = read_ordinary_create_proof(
            repository, manifest.run_id, seal, commitment
        )
    else:
        raise IntegrityError("settled audit requires ordinary direct rubric Batch")
    if proof.state != "accepted" or proof.acceptance is None:
        raise IntegrityError(
            "Batch settled audit differs from the original create proof"
        )
    acceptance = proof.acceptance
    return acceptance.submission_id, bytes_digest(
        canonical_bytes(acceptance.create_receipt)
    )


def require_create_at_cut(
    repository: Repository,
    run_id: str,
    fact_high_water_mark: int,
    create: tuple[str, str],
) -> None:
    submission_id, receipt_sha256 = create
    if (
        repository.connection.execute(
            "SELECT 1 FROM batch_facts WHERE run_id=? AND kind='operation' "
            "AND entity_id=? AND receipt_sha256=? AND fact_seq<=?",
            (run_id, submission_id, receipt_sha256, fact_high_water_mark),
        ).fetchone()
        is None
    ):
        raise IntegrityError(
            "Batch settled audit lacks the original acceptance at its cut"
        )
