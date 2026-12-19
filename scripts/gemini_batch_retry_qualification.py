#!/usr/bin/env python3
"""Prepare and operate the original jobs for a small Gemini qualification."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from judgmentllm.batch_models import BatchControlOptionsV1
from judgmentllm.evidence._base import EvidenceModel
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    collect_batch,
    export_batch_provenance,
    get_batch_status,
    inspect_gemini_batch_retry,
    prepare_batch,
    submit_batch,
)
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import SHA256
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV20,
    ExecutableRunManifestV21,
)

Backend = Literal["developer", "vertex"]
Study = Literal["rubric", "comparative"]
RUN = "qualification"
STUDIES: tuple[Study, ...] = ("rubric", "comparative")
MODELS: dict[Backend, str] = {
    "developer": "gemini-3.5-flash-lite",
    "vertex": "gemini-3.1-flash-lite",
}


class Campaign(EvidenceModel):
    schema_version: Literal[1] = 1
    backend: Backend
    model: str
    original_manifests: dict[Study, SHA256]
    original_request_cap: Literal[4] = 4
    proposed_replay_cap: Literal[1] = 1
    max_output_tokens: Literal[512] = 512

    @model_validator(mode="after")
    def exact_scope(self) -> Self:
        if self.model != MODELS[self.backend] or set(self.original_manifests) != set(
            STUDIES
        ):
            raise ValueError("Campaign must bind the two fixed synthetic studies")
        return self


def _jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("xb") as output:
        for row in rows:
            output.write(canonical_bytes(row) + b"\n")


def _prepare(root: Path, backend: Backend) -> Campaign:
    root.mkdir(mode=0o700)
    manifests: dict[Study, str] = {}
    provider = "gemini" if backend == "developer" else "vertex"
    for study in STUDIES:
        directory = root / study
        directory.mkdir()
        rubric = study == "rubric"
        source = directory / "responses.jsonl"
        _jsonl(
            source,
            [
                {
                    "item_id": "essay_01",
                    "text": "Plants need light. In shade they grow slowly.",
                },
                {
                    "item_id": "essay_02",
                    "text": "A window plant bent toward light after five days.",
                },
            ],
        )
        spec: dict[str, object] = {
            "schema_version": 3,
            "task_kind": "rubric" if rubric else "pairwise",
            "provider": provider,
            "model": MODELS[backend],
            "endpoint": "models.generate_content",
            "input": str(source),
            "capture": "full",
            "prompt": {
                "structured_output": "native",
                "native_mechanism": f"{provider}.generate_content.response_json_schema",
            },
            "execution": {"mode": "batch_native", "grouping": "independent"},
            "generation": {"max_output_tokens": 512},
        }
        if rubric:
            spec["rubric"] = {
                "rubric_id": "clarity",
                "name": "Clarity",
                "traits": [
                    {
                        "trait_id": "evidence",
                        "name": "Evidence",
                        "description": "Concrete supporting detail",
                        "levels": [
                            {"label": "001", "numeric_value": 1},
                            {"label": "002", "numeric_value": 2},
                        ],
                    }
                ],
            }
        else:
            pairs = directory / "pairs.jsonl"
            forward = ["essay_01", "essay_02"]
            _jsonl(
                pairs,
                [
                    {
                        "pair_id": "pair_01",
                        "pair_uid": uid,
                        "trait_id": "evidence",
                        "left_item_id": forward[0],
                        "right_item_id": forward[1],
                        "presented_order": order,
                    }
                    for uid, order in (("01", forward), ("02", list(reversed(forward))))
                ],
            )
            spec["pairs"] = str(pairs)
            spec["criteria"] = [
                {
                    "trait_id": "evidence",
                    "name": "Evidence",
                    "description": "Concrete supporting detail",
                }
            ]
        config = directory / "run.json"
        config.write_bytes(canonical_bytes(spec))
        status = prepare_batch(config, store=directory / "store", run_id=RUN)
        if status.source_manifest_sha256 is None or status.batch.jobs != 1:
            raise ValueError("Each qualification study must seal one original job")
        manifests[study] = status.source_manifest_sha256
    campaign = Campaign(
        backend=backend, model=MODELS[backend], original_manifests=manifests
    )
    (root / "campaign.json").write_bytes(canonical_bytes(campaign))
    return campaign


def _record(
    store: Path, bundle: str | None, selected: str | None = None
) -> dict[str, object]:
    audit = export_batch_provenance(RUN, store=store, bundle_id=bundle)
    bundle = audit.manifest.bundle_id
    candidates = inspect_gemini_batch_retry(
        RUN,
        store=store,
        bundle_id=bundle,
        request_uids=(selected,) if selected else None,
    )
    return {
        "audit": audit.manifest.model_dump(mode="json"),
        "audit_path": str(audit.manifest_path),
        "retry_inspection": candidates.model_dump(mode="json"),
    }


def _replay_packet(
    root: Path, study: Study, campaign: Campaign, bundle: str, selected: str
) -> Path:
    store = root / study / "store"
    inspection = inspect_gemini_batch_retry(
        RUN, store=store, bundle_id=bundle, request_uids=(selected,)
    )
    (candidate,) = inspection.candidates
    with open_prepared_run(RUN, store=store) as prepared:
        if not isinstance(
            prepared.manifest, (ExecutableRunManifestV20, ExecutableRunManifestV21)
        ):
            raise ValueError(
                "Replay preparation requires the original Gemini study seal"
            )
        ((shard, members),) = iter_verified_batch_shards(
            prepared.repository, prepared.manifest, through=0
        )
        (member,) = (item for item in members if item.request_uid == selected)
        rows = prepared.store.read(shard.input).splitlines(keepends=True)
        row = rows[member.position]
        if bytes_digest(row) != member.row_sha256:
            raise ValueError(
                "Selected synthetic input row differs from the sealed request"
            )
        body = json.loads(row)
    identity_field = "key" if campaign.backend == "developer" else "member_key"
    if (
        set(body) != {identity_field, "request"}
        or body[identity_field] != member.member_key
    ):
        raise ValueError("Selected synthetic wire row has an unexpected identity")
    new_key = semantic_digest(
        "gemini-batch-qualification-replay-v1", [bundle, member.member_key]
    )
    replay = {identity_field: new_key, "request": body["request"]}
    packet = {
        "backend": campaign.backend,
        "model": campaign.model,
        "study": study,
        "original_bundle_id": bundle,
        "original_candidate": candidate.model_dump(mode="json"),
        "original_attempt_id": member.attempt_id,
        "request_sha256": bytes_digest(canonical_bytes(body["request"])),
        "original_wire_row_sha256": member.row_sha256,
        "proposed_new_wire_row_sha256": bytes_digest(canonical_bytes(replay) + b"\n"),
        "proposed_new_wire_row": replay,
    }
    path = root / "one-member-replay-review.json"
    with path.open("xb") as output:
        output.write(canonical_bytes(packet))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="Seal four synthetic originals offline")
    plan.add_argument("backend", choices=tuple(MODELS))
    plan.add_argument("root", type=Path)
    for action in ("submit-original", "collect-original", "inspect", "prepare-replay"):
        command = sub.add_parser(action)
        command.add_argument("root", type=Path)
        command.add_argument("study", choices=STUDIES)
        if action in ("submit-original", "collect-original"):
            command.add_argument("--authorized-plan-sha256", required=True)
        if action in ("inspect", "prepare-replay"):
            command.add_argument("--bundle-id", required=action == "prepare-replay")
        if action == "prepare-replay":
            command.add_argument("--request-uid", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.action == "plan":
            campaign = _prepare(root, args.backend)
            print(
                json.dumps(
                    {
                        "plan_sha256": bytes_digest(canonical_bytes(campaign)),
                        "campaign": campaign.model_dump(mode="json"),
                    }
                )
            )
            return
        raw = (root / "campaign.json").read_bytes()
        campaign = Campaign.model_validate_json(raw)
        store = root / args.study / "store"
        seal = campaign.original_manifests[args.study]
        status = get_batch_status(RUN, store=store)
        if (
            seal != status.source_manifest_sha256
            or status.gemini_capacity is None
            or status.gemini_capacity.backend != campaign.backend
            or status.batch.jobs != 1
            or status.original_jobs is None
            or getattr(status.original_jobs[0], "member_count", None) != 2
        ):
            raise ValueError("Original run differs from the bounded qualification plan")
        if args.action == "inspect":
            print(json.dumps(_record(store, args.bundle_id)))
        elif args.action == "prepare-replay":
            print(
                _replay_packet(
                    root, args.study, campaign, args.bundle_id, args.request_uid
                )
            )
        else:
            if bytes_digest(raw) != args.authorized_plan_sha256:
                raise ValueError(
                    "An explicit authorization for this exact campaign is required"
                )
            control = (
                submit_batch
                if args.action == "submit-original"
                else partial(collect_batch, wait=True, wait_seconds=30)
            )
            result = control(
                RUN,
                store=store,
                options=BatchControlOptionsV1(deadline_seconds=30),
                gemini_developer_seal=seal if campaign.backend == "developer" else None,
                gemini_vertex_seal=seal if campaign.backend == "vertex" else None,
            )
            print(result.model_dump_json())
    except (LifecycleError, OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
