"""Read comparative Batch identities from one verified local registry snapshot."""

from collections.abc import Iterator

from judgmentllm.batch_models import (
    BatchMemberV1,
    BatchOccurrenceCrosswalkV1,
    BatchOccurrenceLink,
)
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.repository import Repository
from judgmentllm.persistence.sources import PairStructure
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _verify_metadata  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV15,
    ExecutableRunManifestV20,
    NativeBatchManifest,
)


def read_batch_crosswalk(
    repository: Repository,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
) -> BatchOccurrenceCrosswalkV1:
    """Verify the prepared schedule and project only committed member identities."""
    return BatchOccurrenceCrosswalkV1(
        run_id=manifest.run_id,
        source_manifest_sha256=repository.get_manifest(manifest.run_id).artifact.sha256,
        presentation_version=manifest.template.presentation_version,
        rows=tuple(iter_batch_crosswalk(repository, manifest)),
    )


def iter_batch_crosswalk(
    repository: Repository,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
    *,
    through: int | None = None,
    audit_members: Iterator[BatchMemberV1] | None = None,
) -> Iterator[BatchOccurrenceLink]:
    """Project the verified membership prefix without retaining original rows."""
    run_id = manifest.run_id
    _verify_metadata(repository, manifest)
    # Both indexes are sealed, and preparation schedules one request per
    # comparative record. Check the explicit task links as well as these
    # committed positions. Provider output order is never consulted.
    pairs = repository.iter_input_records(run_id, "pair")
    pair_source = next(
        (source.source_id for source in manifest.sources if source.role == "pair"), None
    )
    members = (
        (shard.ordinal < manifest.batch_shard_count, member)
        for shard, group in iter_verified_batch_shards(
            repository, manifest, through=through
        )
        for member in group
    )
    managed_gemini = (
        repository.managed_authority
        and isinstance(manifest, ExecutableRunManifestV20)
        and manifest.native_batch_retry_version == 1
    )
    for initial, member in members:
        if audit_members is not None and next(audit_members, None) != member:
            raise IntegrityError("Batch crosswalk member differs from the audit cut")
        attempt = repository.get_attempt(run_id, member.attempt_id)
        if (
            member.request_uid != attempt.request_uid
            or member.attempt_id
            != stable_id("attempt", run_id, attempt.request_uid, attempt.attempt_number)
            or member.member_key
            != semantic_digest(
                "batch-member-key-v1",
                [run_id, attempt.request_uid, attempt.attempt_id],
            )
        ):
            raise IntegrityError("Batch crosswalk attempt differs from its member")
        request = repository.get_request(run_id, attempt.request_uid)
        if initial:
            record = next(pairs, None)
            if (
                record is None
                or (record.ordinal, request.scheduling_ordinal)
                != (member.position, member.position)
                or request.dependency_sha256 != member.dependency_sha256
                or attempt.attempt_number != 1
                or attempt.authorization_id is not None
                or member.parent_receipt_sha256 is not None
            ):
                raise IntegrityError("Batch crosswalk request differs from the seal")
            structural_json = record.structural_json
        else:
            authorization = attempt.authorization_id
            # Initial members have already passed the sealed schedule checks.
            # Look up the retry parent at its original position in that index.
            parent = repository.connection.execute(
                "SELECT i.structural_json FROM input_records i "
                "JOIN batch_prepared_members p ON p.run_id=i.run_id AND p.position=i.ordinal "
                "JOIN batch_member_receipts r ON r.run_id=p.run_id "
                "AND r.attempt_id=p.attempt_id AND r.member_key=p.member_key "
                "WHERE i.run_id=? AND i.source_id=? AND i.record_kind='pair' AND i.ordinal=? "
                "AND p.attempt_id=? AND r.receipt_sha256=?",
                (
                    run_id,
                    pair_source,
                    request.scheduling_ordinal,
                    stable_id("attempt", run_id, attempt.request_uid, 1),
                    member.parent_receipt_sha256,
                ),
            ).fetchone()
            if (
                parent is None
                or request.scheduling_ordinal >= manifest.batch_member_count
                or attempt.attempt_number <= 1
                or authorization is None
                or (
                    not managed_gemini
                    and not (
                        isinstance(
                            manifest,
                            ExecutableRunManifestV13 | ExecutableRunManifestV14,
                        )
                        and manifest.ordinary_partition is not None
                    )
                    and member.shard_id
                    != stable_id("native-batch-retry-shard", run_id, authorization)
                )
            ):
                raise IntegrityError(
                    "Batch crosswalk retry differs from its original member"
                )
            structural_json = parent[0]
        pair = PairStructure.model_validate_json(structural_json)
        task_id = stable_id("task", "pairwise", pair.pair_uid, pair.trait_id)
        task = repository.get_task(run_id, task_id)
        if (task.pair_uid, task.pair_id, task.trait_id) != (
            pair.pair_uid,
            pair.pair_id,
            pair.trait_id,
        ) or repository.request_task_ids(run_id, attempt.request_uid) != (task_id,):
            raise IntegrityError(
                "Batch crosswalk task differs from the sealed occurrence"
            )
        if (
            repository.attempt_task_ids(run_id, attempt.attempt_id) != (task_id,)
            or member.membership_sha256
            != semantic_digest("attempt-membership", [task_id])
            or attempt.membership_sha256 != member.membership_sha256
        ):
            raise IntegrityError(
                "Batch crosswalk attempt task differs from its occurrence"
            )
        yield BatchOccurrenceLink(
            pair_uid=pair.pair_uid,
            pair_id=pair.pair_id,
            trait_id=pair.trait_id,
            original_order=(pair.original_order[0], pair.original_order[1]),
            presented_order=(pair.presented_order[0], pair.presented_order[1]),
            task_id=task_id,
            request_uid=attempt.request_uid,
            attempt_id=attempt.attempt_id,
            attempt_number=attempt.attempt_number,
            shard_id=member.shard_id,
            member_key=member.member_key,
        )
    if next(pairs, None) is not None:
        raise IntegrityError("Batch crosswalk occurrences differ from the seal")
    if audit_members is not None and next(audit_members, None) is not None:
        raise IntegrityError("Batch crosswalk has extra members in the audit cut")
