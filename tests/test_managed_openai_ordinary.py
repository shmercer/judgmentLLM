"""Installed native ordinary Responses with synthetic SDK transport."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from openai_batch_fixture import Service, install, specification
from test_managed_decisions_cut import private_directory as private_directory
from test_openai_comparative_batch_cli import study_config

from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchMockOptions,
    OpenAIJobOptionsV1,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    collect_batch,
    prepare_batch,
    resume_batch,
    submit_batch,
)
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_repository import authority_repository


@pytest.mark.parametrize(
    "comparative,capture,lose_create",
    [
        (False, "minimal", False),
        (True, "minimal", False),
        (False, "full", False),
        (True, "full", False),
        pytest.param(False, "minimal", True, id="unknown-create"),
    ],
)
def test_managed_ordinary_openai_collects_and_advances_only_explicitly(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
    capture: str,
    lose_create: bool,
) -> None:
    root = private_directory
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    if comparative:
        config = study_config("gpt-6-luna")
        items = root / "items.jsonl"
        items.write_text(
            '{"item_id":"001","text":"First synthetic essay."}\n'
            '{"item_id":"002","text":"Second synthetic essay."}\n',
            encoding="utf-8",
        )
        pairs = root / "pairs.jsonl"
        pairs.write_text(
            "".join(
                json.dumps(
                    {
                        "pair_id": "01",
                        "pair_uid": f"{index:03d}",
                        "trait_id": "01",
                        "left_item_id": "001",
                        "right_item_id": "002",
                        "presented_order": ["002", "001"]
                        if index % 2
                        else ["001", "002"],
                    }
                )
                + "\n"
                for index in (1, 2, 3)
            ),
            encoding="utf-8",
        )
        config["input"] = {"path": str(items), "format": "jsonl"}
        config["pairs"] = {"path": str(pairs), "format": "jsonl"}
        config["criteria"] = [
            {"trait_id": "01", "name": "Quality", "description": "Compare"}
        ]
        answer = {"winner_id": "essay_01"}
        config["capture"] = capture
    else:
        config = specification(root, capture=capture, responses=3).model_dump(
            mode="json"
        )
        config["prompt"].update(
            structured_output="native", native_mechanism="openai.responses.text.format"
        )
        config["generation"] = {"max_output_tokens": 1024}
        trait = config["rubric"]["traits"][0]
        answer = {
            "scores": [
                {
                    "trait_id": trait["trait_id"],
                    "category_label": trait["levels"][0]["label"],
                }
            ]
        }
    spec = root / "spec.json"
    spec.write_text(json.dumps(config), encoding="utf-8")
    service = Service(root / "synthetic.sqlite")
    service.set("stream_uploads", True)
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    jobs = 2 if capture == "full" else 1
    assert (
        prepare_batch(
            spec,
            store=catalog.root,
            run_id="ordinary",
            openai_job_options=OpenAIJobOptionsV1(max_requests=2)
            if jobs == 2
            else None,
        ).batch.jobs
        == jobs
    )
    with (
        authority_repository(catalog, read_only=True) as repository,
        service.connect() as ledger,
    ):
        rows = repository.connection.execute(
            "SELECT member_key FROM batch_prepared_members"
        )
        ledger.executemany(
            "INSERT INTO outputs VALUES (?,?)",
            [(row[0], json.dumps(answer)) for row in rows],
        )

    assert collect_batch("ordinary", store=catalog.root).batch.accepted_jobs == 0
    with pytest.raises(LifecycleError, match="qualified provider controller"):
        submit_batch("ordinary", store=catalog.root, use_frozen_snapshot=True)
    with pytest.raises(LifecycleError, match="qualified provider controller"):
        submit_batch("ordinary", store=catalog.root, mock=BatchMockOptions())
    assert service.events() == []
    if lose_create:
        service.set("lose_create_ack", True)
        first = submit_batch("ordinary", store=catalog.root)
        assert first.batch.accepted_jobs == 0 and first.batch.unresolved_operations == 1
        activity = service.events()
        assert activity == [("POST", "/v1/files"), ("POST", "/v1/batches")]
        monkeypatch.delenv("OPENAI_API_KEY")
        assert submit_batch("ordinary", store=catalog.root) == first
        assert (
            resume_batch("ordinary", store=catalog.root).batch.unresolved_operations
            == 1
        )
        assert service.events() == activity
        return
    accepted = submit_batch("ordinary", store=catalog.root)
    assert accepted.batch.accepted_jobs == 1 and accepted.create_receipt is not None
    first = collect_batch(
        "ordinary", store=catalog.root, options=BatchControlOptionsV1(max_result_rows=1)
    )
    assert first.batch.missing_members == 2
    with monkeypatch.context() as changed:
        changed.setenv("OPENAI_API_KEY", "another-synthetic-key")
        before = service.events()
        with pytest.raises(LifecycleError, match="original credential"):
            collect_batch("ordinary", store=catalog.root)
        assert service.events() == before
    second = resume_batch("ordinary", store=catalog.root)
    assert second.batch.accepted_jobs == 1
    if jobs == 2:
        assert second.batch.missing_members == 1
        advanced = collect_batch(
            "ordinary",
            store=catalog.root,
            wait=True,
            wait_seconds=5,
            advance_waves=True,
        )
        assert advanced.batch.accepted_jobs == 2
    finished = collect_batch("ordinary", store=catalog.root)
    assert finished.run_status == "completed" and finished.batch.missing_members == 0
    collect_batch("ordinary", store=catalog.root)
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ] * jobs
    with authority_repository(catalog, read_only=True) as repository:
        results = list(repository.iter_results("ordinary"))
        assert len(results) == 3 and all(
            result.status == "complete" for result in results
        )
        assert (
            repository.connection.execute(
                "SELECT COUNT(*) FROM batch_member_receipts"
            ).fetchone()[0]
            == 3
        )
        assert (
            repository.connection.execute(
                "SELECT COALESCE(SUM(remaining),0) FROM authority_reservations"
            ).fetchone()[0]
            == 0
        )
