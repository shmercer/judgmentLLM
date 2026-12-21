"""Installed direct Messages Batch with synthetic SDK transport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_managed_decisions_cut import private_directory as private_directory

from judgmentllm.batch_job_plan import BatchJobSizeV1
from judgmentllm.batch_models import AnthropicBatchContextV1, BatchControlOptionsV1
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    collect_batch,
    export_batch_provenance,
    inspect_anthropic_batch_retry,
    prepare_batch,
    resume_batch,
    submit_batch,
)
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from scripts.anthropic_batch_fixture import Service, installed, write_case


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
def test_managed_ordinary_messages_batch_uses_one_direct_create_per_job(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
    capture: str,
    lose_create: bool,
) -> None:
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    root = private_directory / "inputs"
    config = write_case(root, capture=capture, pairwise=comparative, count=2)
    spec = json.loads(config.read_bytes())
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 1024}
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(root / "service.sqlite")
    original = AnthropicBatchAdapter.__init__

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(ledger.request)
        original(self, context, **kwargs)

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    jobs = 2 if capture == "full" else 1
    with installed(ledger, admit_legacy=False):
        assert (
            prepare_batch(
                config,
                store=catalog.root,
                run_id="ordinary",
                job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=65536)
                if jobs == 2
                else None,
            ).batch.jobs
            == jobs
        )
        assert collect_batch("ordinary", store=catalog.root).batch.accepted_jobs == 0
        if lose_create:

            def lose_reply(stage: str, _instance: str) -> None:
                if stage == "after_batch_forward":
                    raise RuntimeError("synthetic interruption after Messages create")

            with pytest.raises(LifecycleError):
                submit_batch("ordinary", store=catalog.root, _fault=lose_reply)
            original_events = ledger.events()
            assert original_events == [("POST", "/v1/messages/batches")]
            for control in (collect_batch, resume_batch, submit_batch):
                pending = control("ordinary", store=catalog.root)
                assert pending.batch.unresolved_operations == 1
                assert pending.batch.accepted_jobs == 0
            assert ledger.events() == original_events
            return
        accepted = submit_batch("ordinary", store=catalog.root)
        assert accepted.batch.accepted_jobs == 1 and accepted.create_receipt is not None
        status = collect_batch(
            "ordinary",
            store=catalog.root,
            options=BatchControlOptionsV1(max_result_rows=1),
        )
        assert status.batch.missing_members == 1
        with monkeypatch.context() as changed:
            changed.setenv("ANTHROPIC_API_KEY", "another-synthetic-key")
            before = ledger.events()
            with pytest.raises(LifecycleError, match="original ANTHROPIC_API_KEY"):
                collect_batch("ordinary", store=catalog.root)
            assert ledger.events() == before
        resumed = resume_batch("ordinary", store=catalog.root)
        assert resumed.batch.accepted_jobs == 1
        if jobs == 2:
            assert (
                collect_batch(
                    "ordinary",
                    store=catalog.root,
                    wait=True,
                    wait_seconds=5,
                    advance_waves=True,
                ).batch.accepted_jobs
                == 2
            )
        assert collect_batch("ordinary", store=catalog.root).run_status == "completed"
        audit = export_batch_provenance("ordinary", store=catalog.root)
        inspected = inspect_anthropic_batch_retry(
            "ordinary", store=catalog.root, bundle_id=audit.manifest.bundle_id
        )
        assert len(inspected.requests) == 2
        assert {candidate.reason for candidate in inspected.requests} == {"successful"}
    assert [event for event in ledger.events() if event[0] == "POST"] == [
        ("POST", "/v1/messages/batches")
    ] * jobs
    with authority_repository(catalog, read_only=True) as repository:
        results = list(repository.iter_results("ordinary"))
        assert len(results) == (2 if comparative else 4) and all(
            result.status == "complete" for result in results
        )
        receipts = repository.connection.execute(
            "SELECT record_json FROM batch_member_receipts"
        ).fetchall()
        assert len(receipts) == 2
        assert {json.loads(row[0])["provider_result"] for row in receipts} == {
            "succeeded"
        }
