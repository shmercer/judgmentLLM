"""Read comparative Batch identities from one verified local registry snapshot."""

from collections.abc import Iterator
from hashlib import sha256
from itertools import islice

from judgmentllm.batch_models import (
    BatchMemberV1,
    BatchOccurrenceCrosswalkV1,
    BatchOccurrenceLink,
    shard_model,
)
from judgmentllm.persistence.hashing import canonical_bytes, semantic_digest
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import rows
from judgmentllm.persistence.repository import Repository
from judgmentllm.persistence.sources import PairStructure
from judgmentllm.planning import stable_id
from judgmentllm.preparation import _verify_metadata  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV15,
    NativeBatchManifest,
)


def _verified_members(
    repository: Repository,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
) -> Iterator[tuple[bool, BatchMemberV1]]:
    run_id = manifest.run_id
    members = rows(repository, "batch_prepared_members", run_id, BatchMemberV1)
    index = sha256(b"judgmentllm.batch-index.v1\n")
    initial_shards = position = 0
    for ordinal, shard in enumerate(
        rows(
            repository,
            "batch_preparations",
            run_id,
            shard_model(manifest.batch_context),
        )
    ):
        initial = ordinal < manifest.batch_shard_count
        if (shard.run_id, shard.ordinal) != (
            run_id,
            ordinal,
        ) or shard.member_count > manifest.batch_context.limits.max_members:
            raise IntegrityError("Batch crosswalk shard differs from preparation")
        if initial:
            if shard.shard_id != stable_id("native-batch-shard", run_id, ordinal) or (
                shard.context != manifest.batch_context
            ):
                raise IntegrityError("Batch crosswalk shard differs from the seal")
            index.update(canonical_bytes(shard) + b"\n")
            initial_shards += 1
        elif isinstance(manifest, ExecutableRunManifestV15) or shard.member_count != 1:
            raise IntegrityError("Batch crosswalk contains an unexpected child shard")
        group = tuple(islice(members, shard.member_count))
        registered = repository.connection.execute(
            "SELECT b.position,b.attempt_id,p.position,p.member_key "
            "FROM batch_members b LEFT JOIN batch_prepared_members p "
            "ON p.run_id=b.run_id AND p.shard_id=b.batch_uid AND p.attempt_id=b.attempt_id "
            "WHERE b.run_id=? AND b.batch_uid=? ORDER BY b.position LIMIT ?",
            (run_id, shard.shard_id, shard.member_count + 1),
        )
        if (
            len(group) != shard.member_count
            or tuple(tuple(row) for row in registered)
            != tuple(
                (offset, m.attempt_id, m.position, m.member_key)
                for offset, m in enumerate(group)
            )
            or shard.membership_sha256
            != semantic_digest("batch-shard-members-v1", [m.member_key for m in group])
        ):
            raise IntegrityError("Batch crosswalk membership differs from preparation")
        for member in group:
            if (member.run_id, member.shard_id, member.position) != (
                run_id,
                shard.shard_id,
                position,
            ):
                raise IntegrityError(
                    "Batch crosswalk member position differs from preparation"
                )
            yield initial, member
            position += 1
    if next(members, None) is not None or (initial_shards, index.hexdigest()) != (
        manifest.batch_shard_count,
        manifest.batch_index_sha256,
    ):
        raise IntegrityError("Batch crosswalk shard index differs from the seal")


def read_batch_crosswalk(
    repository: Repository,
    manifest: NativeBatchManifest | ExecutableRunManifestV15,
) -> BatchOccurrenceCrosswalkV1:
    """Verify the prepared schedule and project only committed member identities."""
    run_id = manifest.run_id
    _verify_metadata(repository, manifest)
    # Both indexes are sealed, and preparation schedules one request per
    # comparative record. Check the explicit task links as well as these
    # committed positions. Provider output order is never consulted.
    pairs = repository.iter_input_records(run_id, "pair")
    originals: dict[str, BatchOccurrenceLink] = {}
    links: list[BatchOccurrenceLink] = []
    for initial, member in _verified_members(repository, manifest):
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
        if initial:
            record = next(pairs, None)
            request = repository.get_request(run_id, attempt.request_uid)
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
            pair = PairStructure.model_validate_json(record.structural_json)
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
            link = BatchOccurrenceLink(
                pair_uid=pair.pair_uid,
                pair_id=pair.pair_id,
                trait_id=pair.trait_id,
                original_order=(pair.original_order[0], pair.original_order[1]),
                presented_order=(pair.presented_order[0], pair.presented_order[1]),
                task_id=task_id,
                request_uid=attempt.request_uid,
                attempt_id=attempt.attempt_id,
                attempt_number=1,
                shard_id=member.shard_id,
                member_key=member.member_key,
            )
            originals[attempt.request_uid] = link
        else:
            parent = originals.get(attempt.request_uid)
            authorization = attempt.authorization_id
            if (
                parent is None
                or attempt.attempt_number <= 1
                or authorization is None
                or member.shard_id
                != stable_id("native-batch-retry-shard", run_id, authorization)
                or not repository.connection.execute(
                    "SELECT 1 FROM batch_member_receipts WHERE run_id=? AND attempt_id=? "
                    "AND member_key=? AND receipt_sha256=?",
                    (
                        run_id,
                        parent.attempt_id,
                        parent.member_key,
                        member.parent_receipt_sha256,
                    ),
                ).fetchone()
            ):
                raise IntegrityError(
                    "Batch crosswalk retry differs from its original member"
                )
            link = parent.model_copy(
                update={
                    "attempt_id": attempt.attempt_id,
                    "attempt_number": attempt.attempt_number,
                    "shard_id": member.shard_id,
                    "member_key": member.member_key,
                }
            )
        if (
            repository.attempt_task_ids(run_id, attempt.attempt_id) != (link.task_id,)
            or member.membership_sha256
            != semantic_digest("attempt-membership", [link.task_id])
            or attempt.membership_sha256 != member.membership_sha256
        ):
            raise IntegrityError(
                "Batch crosswalk attempt task differs from its occurrence"
            )
        links.append(link)
    if next(pairs, None) is not None or len(originals) != manifest.batch_member_count:
        raise IntegrityError("Batch crosswalk occurrences differ from the seal")
    return BatchOccurrenceCrosswalkV1(
        run_id=run_id,
        source_manifest_sha256=repository.get_manifest(run_id).artifact.sha256,
        presentation_version=manifest.template.presentation_version,
        rows=tuple(links),
    )
