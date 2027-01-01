"""Installed direct Messages Batch with synthetic SDK transport."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import aclosing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
from test_managed_decisions_cut import private_directory as private_directory
from test_openai_responses_batch_study import companion, records
from typer.testing import CliRunner

from judgmentllm import native_batch
from judgmentllm.batch_job_plan import BatchJobSizeV1
from judgmentllm.batch_models import (
    AnthropicBatchContextV1,
    AnthropicOrdinaryPartitionV1,
    BatchControlOptionsV1,
)
from judgmentllm.cli import app
from judgmentllm.config import load_run_spec
from judgmentllm.execution._batch_processing import DEFERRAL, BatchCapacityDeferralV1
from judgmentllm.execution.managed_batch_exports import export_managed_batch_audit
from judgmentllm.execution.native_batch import CollectWaitPass, Fault, InvocationBudget
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    aretry_anthropic_batch,
    collect_batch,
    export_batch_provenance,
    get_batch_status,
    inspect_anthropic_batch_retry,
    managed_batch_retry,
    prepare_batch,
    resume_batch,
    retry_anthropic_batch,
    submit_batch,
)
from judgmentllm.persistence import _authority_io, authority, authority_execution
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import fact
from judgmentllm.preparation import _load_manifest  # pyright: ignore[reportPrivateUsage]
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from scripts.anthropic_batch_fixture import Service, installed, write_case


@pytest.mark.parametrize(
    "lost_acknowledgment", (False, True), ids=("rubric", "comparative")
)
def test_managed_batch_reopens_after_apfs_device_change(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    lost_acknowledgment: bool,
) -> None:
    # Model only APFS metadata on the host's qualified SQLite runtime. Leave
    # catalog I/O, transactions, POSIX locks and synthetic Batch controls real.
    offset = 0
    volume = "1" * 32
    legacy_format = "judgmentllm-managed-authority-v1"
    apfs_format = "judgmentllm-managed-authority-apfs-v2"
    selected_format = legacy_format
    original_identity = _authority_io.identity

    def mounted_identity(info: os.stat_result) -> tuple[int, int]:
        device, inode = original_identity(info)
        return device + offset, inode

    def volume_uuid(_fd: int, *, persistent_objects: bool) -> str:
        assert persistent_objects
        return volume

    def directory_is_apfs(_fd: int) -> None:
        pass

    def persistent_object(_path: Path, inode: int) -> tuple[int, int]:
        return inode, 1798815230

    for module in (_authority_io, authority, authority_execution):
        monkeypatch.setattr(module, "identity", mounted_identity)
    monkeypatch.setattr(authority, "_new_binding_format", lambda: selected_format)
    monkeypatch.setattr(_authority_io, "require_local_apfs", directory_is_apfs)
    monkeypatch.setattr(_authority_io, "apfs_volume_uuid", volume_uuid)
    monkeypatch.setattr(_authority_io, "apfs_object_generation", persistent_object)
    legacy = ManagedCatalog(private_directory / "historical")
    legacy.bootstrap()
    original_legacy_marker = (legacy.root / "authority-v1.json").read_bytes()
    selected_format = apfs_format
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    binding = (catalog.root / "authority-v1.json").read_bytes()
    assert json.loads(binding)["format"] == apfs_format

    root = private_directory / "inputs"
    config = write_case(root, capture="full", pairwise=lost_acknowledgment)
    spec = json.loads(config.read_bytes())
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 1024}
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(root / "service.sqlite")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")

    def transport(**_options: object) -> httpx2.MockTransport:
        return httpx2.MockTransport(ledger.request)

    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", transport)

    def status_cli(store: Path) -> tuple[int, dict[str, Any]]:
        result = CliRunner().invoke(
            app,
            ["batch", "status", "--store", str(store), "--run", "original", "--json"],
        )
        return result.exit_code, json.loads(result.stdout)

    def interrupt(stage: str, _instance: str) -> None:
        if stage == "after_batch_forward":
            raise RuntimeError("synthetic interruption after Messages create")

    with installed(ledger, admit_legacy=False):
        prepared = prepare_batch(config, store=catalog.root, run_id="original")
        assert prepared.batch.accepted_jobs == 0
        offset = 5
        assert status_cli(catalog.root)[0] == 0
        assert ledger.events() == []
        offset = 0
        if lost_acknowledgment:
            with pytest.raises(LifecycleError):
                submit_batch("original", store=catalog.root, _fault=interrupt)
        else:
            assert submit_batch("original", store=catalog.root).batch.accepted_jobs == 1
        before = get_batch_status("original", store=catalog.root)
        assert before.executor_active is False
        with authority_repository(catalog, read_only=True) as repository:
            row = repository.connection.execute(
                "SELECT device,inode FROM authority_executor_locks WHERE run_id='original'"
            ).fetchone()
            assert row[0] == f"apfs-v2:{volume}"
            lock_identity = tuple(row)
        events_before = ledger.events()
        offset = 5
        reopened = get_batch_status("original", store=catalog.root)
        assert reopened.source_manifest_sha256 == before.source_manifest_sha256
        assert reopened.original_jobs == before.original_jobs
        assert reopened.executor_active is False
        assert status_cli(catalog.root)[0] == 0
        resumed = resume_batch("original", store=catalog.root)
        assert ledger.events().count(("POST", "/v1/messages/batches")) == 1
        if lost_acknowledgment:
            assert ledger.events() == events_before
            assert resumed.batch.unresolved_operations == 1
            assert resumed.batch.accepted_jobs == 0
        else:
            assert resumed.batch.accepted_jobs == 1
            assert (
                collect_batch("original", store=catalog.root).batch.missing_members == 0
            )
            saved = export_batch_provenance("original", store=catalog.root)
            assert (
                export_batch_provenance(
                    "original", store=catalog.root, bundle_id=saved.manifest.bundle_id
                )
                == saved
            )
        with authority_repository(catalog, read_only=True) as repository:
            row = repository.connection.execute(
                "SELECT device,inode FROM authority_executor_locks WHERE run_id='original'"
            ).fetchone()
            assert tuple(row) == lock_identity
        volume = "2" * 32
        code, refused = status_cli(catalog.root)
        assert code == 1
        assert refused["data"]["storage_identity"]["code"] == "original_storage_changed"
        assert refused["error"]["category"] == "execution"
        code, refused = status_cli(legacy.root)
        assert code == 1
        assert (
            refused["data"]["storage_identity"]["code"]
            == "original_storage_legacy_binding"
        )
    assert (catalog.root / "authority-v1.json").read_bytes() == binding
    assert (legacy.root / "authority-v1.json").read_bytes() == original_legacy_marker


def _serial_wave_seal(
    partition: AnthropicOrdinaryPartitionV1, job_limit: int | None
) -> AnthropicOrdinaryPartitionV1:
    return partition.model_copy(update={"max_in_flight_jobs": job_limit or 1})


@pytest.mark.parametrize(
    ("layout", "keys"),
    [
        ("scores_first", ["scores", "explanations"]),
        ("explanations_first", ["explanations", "scores"]),
    ],
)
def test_managed_haiku_original_waves_forward_separated_rubric(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    keys: list[str],
) -> None:
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = write_case(private_directory / "inputs", capture="full")
    authored = json.loads(config.read_bytes())
    authored["model"] = "claude-haiku-5-5"
    authored["execution"].update(
        explanations=True,
        concurrency=1,
        batch_capacity={"basis": "available", "amount": 1},
    )
    authored["generation"] = {"max_output_tokens": 1024}
    authored["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
        output_order=layout,
    )
    config.write_text(json.dumps(authored), encoding="utf-8")
    trait_ids = [row["trait_id"] for row in authored["rubric"]["traits"]]
    answer = {
        "scores": [{"trait_id": trait, "category_label": "001"} for trait in trait_ids],
        "explanations": [
            {"trait_id": trait, "text": "Synthetic rationale."} for trait in trait_ids
        ],
    }
    ledger = Service(private_directory / "provider.sqlite")
    ledger.set("message_override", json.dumps({key: answer[key] for key in keys}))
    original = AnthropicBatchAdapter.__init__

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(ledger.request)
        original(self, context, **kwargs)

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    run, store = "managed-layout", catalog.root
    with installed(ledger, admit_legacy=False):
        prepared = prepare_batch(
            config,
            run_id=run,
            store=store,
            job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=65536),
        )
        assert prepared.original_jobs is not None
        assert len(prepared.original_jobs) == 2
        assert prepared.anthropic_capacity is not None
        assert prepared.anthropic_capacity.max_in_flight_jobs == 1
        with authority_repository(catalog, read_only=True) as reader:
            manifest = _load_manifest(reader, run, unsealed=False)
            assert isinstance(manifest, ExecutableRunManifestV14)
            assert manifest.ordinary_partition is not None
            assert manifest.ordinary_partition.original_admission == "provider_capacity"
        assert submit_batch(run, store=store).batch.accepted_jobs == 1
        settled = collect_batch(
            run,
            store=store,
            wait=True,
            advance_waves=True,
            original_only=True,
        )
        assert settled.batch.accepted_jobs == 2 and settled.batch.missing_members == 0
        assert ledger.events().count(("POST", "/v1/messages/batches")) == 2
        for ordinal in (1, 2):
            [request] = json.loads(ledger.body(ordinal))["requests"]
            params = request["params"]
            assert "thinking" not in params and "effort" not in params["output_config"]
            schema = params["output_config"]["format"]["schema"]
            assert list(schema["properties"]) == schema["required"] == keys
        saved = export_batch_provenance(run, store=store)
        assert (
            export_batch_provenance(
                run, store=store, bundle_id=saved.manifest.bundle_id
            )
            == saved
        )
        members = records(companion(saved.model_dump(mode="json"), "members.jsonl"))
        assert len(members) == 2 and all(row["evidence"]["usage"] for row in members)
        with authority_repository(catalog, read_only=True) as reader:
            results = tuple(reader.iter_results(run))
            assert len(results) == 2 * len(trait_ids)
            assert {row.status for row in results} == {"complete"}


@pytest.mark.parametrize("resume", [False, True], ids=["same-pass", "fresh-pass"])
@pytest.mark.parametrize(
    "lookup_bound",
    [None, "_BATCH_RESPONSE_LOOKUP_ROWS", "_BATCH_RESPONSE_LOOKUP_BYTES"],
    ids=["in-memory", "receipt-query-count", "receipt-query-bytes"],
)
def test_managed_messages_rejects_reused_response_id(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    resume: bool,
    lookup_bound: str | None,
) -> None:
    if lookup_bound is not None:
        from judgmentllm.execution import managed_batch_results

        monkeypatch.setattr(managed_batch_results, lookup_bound, 0)
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    root = private_directory / "inputs"
    config = write_case(root, capture="full", pairwise=True)
    spec = json.loads(config.read_bytes())
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 512}
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(root / "service.sqlite")
    original = AnthropicBatchAdapter.__init__
    original_content = AnthropicBatchAdapter.content

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(ledger.request)
        original(self, context, **kwargs)

    async def checked_content(
        self: AnthropicBatchAdapter, *args: Any, **kwargs: Any
    ) -> AsyncIterator[bytes]:
        async with aclosing(original_content(self, *args, **kwargs)) as stream:
            async for chunk in stream:
                with authority_repository(catalog, read_only=True) as reader:
                    assert reader.get_run("ordinary").run_id == "ordinary"
                yield chunk

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setattr(AnthropicBatchAdapter, "content", checked_content)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    with installed(ledger, admit_legacy=False):
        prepare_batch(config, store=catalog.root, run_id="ordinary")
        assert submit_batch("ordinary", store=catalog.root).batch.accepted_jobs == 1
        requests = json.loads(ledger.body(1))["requests"]
        first, second = ledger.result_rows(1, requests, False)
        second["result"]["message"]["id"] = first["result"]["message"]["id"]
        ledger.set("last_wire_row", json.dumps(second))
        if resume:
            first_pass = collect_batch(
                "ordinary",
                store=catalog.root,
                options=BatchControlOptionsV1(max_result_rows=1),
            )
            assert first_pass.batch.missing_members == 1
        with pytest.raises(LifecycleError, match="durable run integrity"):
            collect_batch("ordinary", store=catalog.root)
        with authority_repository(catalog, read_only=True) as repository:
            assert len(tuple(repository.iter_results("ordinary"))) == 1
            rows = repository.connection.execute(
                "SELECT member_key FROM batch_member_receipts WHERE run_id='ordinary'"
            ).fetchall()
            assert [row[0] for row in rows] == [first["custom_id"]]
        assert ledger.events().count(("POST", "/v1/messages/batches")) == 1


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
@pytest.mark.parametrize(
    "first_to_finish,lose_second",
    [(1, False), (2, False), (2, True)],
    ids=["first-settles", "second-settles", "second-uncertain"],
)
def test_managed_messages_batch_fills_two_sealed_slots(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
    first_to_finish: int,
    lose_second: bool,
) -> None:
    monkeypatch.setattr(
        AnthropicOrdinaryPartitionV1, "with_provider_capacity", _serial_wave_seal
    )
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = write_case(
        private_directory / "inputs", capture="full", pairwise=comparative, count=4
    )
    spec = json.loads(config.read_bytes())
    if comparative:
        pairs = Path(spec["pairs"])
        with pairs.open("a", encoding="utf-8") as stream:
            for index in (3, 4):
                key = f"{index:03}"
                stream.write(
                    json.dumps(
                        {
                            "pair_id": key,
                            "pair_uid": key,
                            "left_item_id": "001",
                            "right_item_id": key,
                            "trait_id": "01",
                            "presented_order": ["001", key],
                        }
                    )
                    + "\n"
                )
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 1024}
    spec["execution"]["concurrency"] = 2
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(private_directory / "provider.sqlite")
    ledger.set("pairwise", comparative)
    ledger.set("first_result", "expired")
    open_jobs: set[int] = set()
    ended: set[int] = set()
    peak = 0
    creates = 0

    async def forward(request: httpx2.Request) -> httpx2.Response:
        nonlocal peak, creates
        if request.method == "POST":
            creates += 1
            if creates in (3, 4):
                finished = {first_to_finish} if creates == 3 else {first_to_finish, 3}
                assert ended == finished
                released = first_to_finish if creates == 3 else 3
                assert any(
                    path.endswith(f"msgbatch_{released}/results")
                    for _, path in ledger.events()
                )
            if creates == 3 and first_to_finish == 1:
                assert ("GET", "/v1/messages/batches/msgbatch_2") not in ledger.events()
            open_jobs.add(creates)
            peak = max(peak, len(open_jobs))
            assert peak <= 2
        elif request.url.path.endswith("/results"):
            job = int(request.url.path.split("/")[-2].removeprefix("msgbatch_"))
            assert job in ended
        else:
            job = int(request.url.path.split("/")[-1].removeprefix("msgbatch_"))
            terminal = (
                (job == first_to_finish and creates >= 2)
                or (job == 3 and creates >= 3)
                or creates >= 4
            )
            ledger.set("status", "ended" if terminal else "in_progress")
            if terminal:
                open_jobs.discard(job)
                ended.add(job)
        return await ledger.request(request)

    original = AnthropicBatchAdapter.__init__

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(forward)
        original(self, context, **kwargs)

    def lose_receipt(stage: str, _instance: str) -> None:
        if lose_second and stage == "after_batch_forward" and creates == 2:
            raise RuntimeError("synthetic interruption after second Messages create")

    def advance(seconds: float, fault: Fault | None = None):
        return collect_batch(
            "parallel",
            store=catalog.root,
            wait=True,
            advance_waves=True,
            wait_seconds=seconds,
            _fault=fault,
        )

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    with installed(ledger, admit_legacy=False):
        prepared = prepare_batch(
            load_run_spec(config),
            store=catalog.root,
            run_id="parallel",
            job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=65536),
        )
        assert prepared.anthropic_capacity is not None
        assert prepared.anthropic_capacity.max_in_flight_jobs == 2
        assert prepared.original_jobs is not None
        assert [job.state for job in prepared.original_jobs] == [
            "ready",
            "ready",
            "capacity_waiting",
            "capacity_waiting",
        ]
        submitted = submit_batch("parallel", store=catalog.root)
        assert submitted.batch.accepted_jobs == creates == 1
        # Study rubricLLM uses the wait control for a single bounded pass.
        pending = collect_batch("parallel", store=catalog.root, wait=True)
        assert pending.outcome == "partial"
        assert pending.batch.accepted_jobs == creates == 1
        assert ("GET", "/v1/messages/batches/msgbatch_1") in ledger.events()
        if lose_second:
            with pytest.raises(LifecycleError):
                advance(8, lose_receipt)
            pending = advance(2)
            assert pending.batch.unresolved_operations == 1
            assert pending.batch.accepted_jobs == 1
            assert peak == creates == 2
        else:
            settled = advance(15)
            assert settled.run_status == "partial"
            assert settled.batch.missing_members == 0
            assert settled.batch.accepted_jobs == creates == 4
            assert peak == 2
            assert not open_jobs
            provenance = export_batch_provenance("parallel", store=catalog.root)
            inspected = inspect_anthropic_batch_retry(
                "parallel", store=catalog.root, bundle_id=provenance.manifest.bundle_id
            )
            (expired,) = [row for row in inspected.requests if row.eligible]
            assert expired.reason == "verified_expiration"
            original_schedule = InvocationBudget.schedule_pass

            def schedule_after_local_work(
                budget: InvocationBudget, scheduled: CollectWaitPass
            ) -> None:
                original_schedule(budget, scheduled)
                if scheduled.advance_retry:
                    # Model a study retry whose local validation exhausts the
                    # short per-pass default while its overall wait remains.
                    budget.deadline = asyncio.get_running_loop().time() - 1

            monkeypatch.setattr(
                InvocationBudget, "schedule_pass", schedule_after_local_work
            )
            retried = retry_anthropic_batch(
                "parallel",
                store=catalog.root,
                bundle_id=inspected.bundle_id,
                retry_id="selected",
                request_uids=(expired.request_uid,),
                expected_create_proof_sha256=inspected.create_proof_sha256,
                wait_seconds=45,
            )
            assert retried.retried_requests == 1
            assert (
                resume_batch("parallel", store=catalog.root).run_status == "completed"
            )
            assert creates == 5 and peak == 2 and not open_jobs


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
@pytest.mark.parametrize(
    "allowance,slots,pressure,cache_on",
    [
        (None, None, False, False),
        (2, None, False, False),
        (None, 2, False, False),
        (2, None, True, False),
        (None, None, False, True),
    ],
    ids=["uncapped", "two-requests", "two-jobs", "pressure-after-two", "cache-on"],
)
def test_managed_messages_submit_uses_provider_capacity_by_default(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
    allowance: int | None,
    slots: int | None,
    pressure: bool,
    cache_on: bool,
) -> None:
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = write_case(
        private_directory / "inputs", capture="full", pairwise=comparative, count=4
    )
    data = json.loads(config.read_bytes())
    if comparative:
        with Path(data["pairs"]).open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "pair_id": "003",
                        "pair_uid": "003",
                        "left_item_id": "001",
                        "right_item_id": "003",
                        "trait_id": "01",
                        "presented_order": ["001", "003"],
                    }
                )
                + "\n"
            )
    data["model"] = "claude-haiku-5-5"
    data["generation"] = {"max_output_tokens": 1024}
    if allowance is not None:
        data["execution"]["batch_capacity"] = {
            "basis": "available",
            "amount": allowance,
        }
    if slots is not None:
        data["execution"]["concurrency"] = slots
    data["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    if cache_on:
        data["execution"]["cache_policy"] = "explicit"
        data["prompt"].update(
            cache_breakpoints=[{"after": "assessment"}], anthropic_cache_ttl="1h"
        )
    config.write_text(json.dumps(data), encoding="utf-8")
    spec = load_run_spec(config)
    assert ("concurrency" in spec.execution.model_fields_set) == (slots is not None)
    prepared = prepare_batch(
        spec,
        store=catalog.root,
        run_id="default",
        job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=65536),
    )
    assert prepared.anthropic_capacity is not None
    assert prepared.anthropic_capacity.max_in_flight_jobs == slots
    assert prepared.original_jobs is not None
    count = 3 if comparative else 4
    assert [job.state for job in prepared.original_jobs] == ["ready"] * count

    ledger = Service(private_directory / "provider.sqlite")
    ledger.set("pairwise", comparative)
    ledger.set("status", "in_progress")
    original = AnthropicBatchAdapter.__init__
    pressure_calls = 0

    async def forward(request: httpx2.Request) -> httpx2.Response:
        nonlocal pressure_calls
        if cache_on and request.method == "POST":
            for row in json.loads(request.content)["requests"]:
                blocks = row["params"]["messages"][0]["content"]
                assert blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
                assert "cache_control" not in blocks[-1]
        if (
            pressure
            and request.method == "POST"
            and ledger.events().count(("POST", "/v1/messages/batches")) == 2
        ):
            pressure_calls += 1
            ledger.set("status_by_job", {"1": "ended", "2": "ended"})
            return httpx2.Response(
                429,
                json={
                    "type": "error",
                    "error": {
                        "type": "rate_limit_error",
                        "message": "synthetic pressure",
                    },
                },
            )
        response = await ledger.request(request)
        if (
            slots is not None
            and request.method == "GET"
            and request.url.path.endswith(("/msgbatch_1", "/msgbatch_2"))
        ):
            status = response.json()
            if status["processing_status"] == "ended":
                status["archived_at"] = "2026-11-03T01:00:00Z"
                status["results_url"] = None
                headers = dict(response.headers)
                headers.pop("content-length", None)
                return httpx2.Response(200, json=status, headers=headers)
        return response

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(forward)
        original(self, context, **kwargs)

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    with installed(ledger, admit_legacy=False):
        if allowance is not None:
            prepare_batch(
                spec,
                store=catalog.root,
                run_id="available-peer",
                job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=65536),
            )
        submitted = submit_batch("default", store=catalog.root)
        expected = allowance or slots or count
        assert submitted.batch.accepted_jobs == expected
        assert ledger.events() == [("POST", "/v1/messages/batches")] * expected
        if pressure:
            ledger.set("status_by_job", {"1": "ended", "2": "in_progress"})
            partial = collect_batch(
                "default",
                store=catalog.root,
                wait=True,
                wait_seconds=10,
                advance_waves=True,
            )
            assert pressure_calls == 1
            assert partial.batch.accepted_jobs == 2
            assert partial.batch.unresolved_operations == 1
            assert not partial.batch.accepted_collection_pending
            assert partial.provider_pressure[0].operation == "create"
            assert {
                path
                for method, path in ledger.events()
                if method == "GET" and path.endswith("/results")
            } == {
                "/v1/messages/batches/msgbatch_1/results",
                "/v1/messages/batches/msgbatch_2/results",
            }
            with authority_repository(catalog, read_only=True) as repository:
                assert (
                    repository.connection.execute(
                        "SELECT count(*) FROM batch_member_receipts WHERE run_id=?",
                        ("default",),
                    ).fetchone()[0]
                    == 2
                )
            activity = ledger.events()
            held = collect_batch(
                "default", store=catalog.root, wait=True, wait_seconds=10
            )
            assert held.batch.accepted_jobs == 2
            assert held.batch.unresolved_operations == 1
            assert held.batch.accepted_collection_pending is False
            assert pressure_calls == 1
            assert ledger.events() == activity
            return
        if allowance is not None:
            assert submitted.original_progress is not None
            assert submitted.original_progress.previously_capacity_deferred == 1
            pending_audit = export_batch_provenance("default", store=catalog.root)
            assert pending_audit.manifest.cut.result_high_water_mark == 0
            assert (
                export_batch_provenance(
                    "default",
                    store=catalog.root,
                    bundle_id=pending_audit.manifest.bundle_id,
                ).manifest
                == pending_audit.manifest
            )
            sibling = submit_batch("available-peer", store=catalog.root)
            assert (
                sibling.batch.accepted_jobs == sibling.batch.unresolved_operations == 0
            )
            assert ledger.events() == [("POST", "/v1/messages/batches")] * expected
            peer = private_directory / "peer.json"
            data["execution"]["batch_capacity"]["basis"] = "total"
            peer.write_text(json.dumps(data), encoding="utf-8")
            prepare_batch(
                peer,
                store=catalog.root,
                run_id="peer",
                job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=65536),
            )
            deferred = submit_batch("peer", store=catalog.root)
            assert (
                deferred.batch.accepted_jobs
                == deferred.batch.unresolved_operations
                == 0
            )
            assert ledger.events() == [("POST", "/v1/messages/batches")] * expected
            waits = 0

            async def settle_accepted(_seconds: float) -> None:
                nonlocal waits
                waits += 1
                assert waits == 1, (
                    "collect-only wait continued after both accepted jobs settled"
                )
                ledger.set("status", "ended")

            with monkeypatch.context() as patch:
                patch.setattr(native_batch, "sleep", settle_accepted)
                partial = collect_batch(
                    "default",
                    store=catalog.root,
                    wait=True,
                    wait_seconds=60,
                    original_only=not comparative,
                )
            assert waits == 1
            assert partial.outcome == "partial"
            assert partial.batch.accepted_jobs == allowance
            assert partial.batch.missing_members == count - allowance
            assert partial.batch.unresolved_operations == 0
            assert partial.batch.accepted_collection_pending is False
            assert partial.original_progress is not None
            assert partial.original_progress.unsubmitted == count - allowance
            assert (
                partial.original_jobs is not None
                and submitted.original_jobs is not None
            )
            assert [job.acceptance for job in partial.original_jobs] == [
                job.acceptance for job in submitted.original_jobs
            ]
            activity = ledger.events()
            assert [event for event in activity if event[0] == "POST"] == [
                ("POST", "/v1/messages/batches")
            ] * allowance
            if not comparative:
                assert partial.original_audit is not None
            partial_cut = export_batch_provenance(
                "default",
                store=catalog.root,
                bundle_id=partial.original_audit.bundle_id
                if partial.original_audit
                else None,
            )
            assert partial_cut.manifest.cut.member_receipt_count == allowance
            assert partial_cut.manifest.cut.result_high_water_mark == allowance * (
                1 if comparative else len(data["rubric"]["traits"])
            )
            assert (
                export_batch_provenance(
                    "default",
                    store=catalog.root,
                    bundle_id=partial_cut.manifest.bundle_id,
                ).manifest
                == partial_cut.manifest
            )
            assert ledger.events() == activity
            collect_batch(
                "default",
                store=catalog.root,
                wait=True,
                wait_seconds=10,
                advance_waves=True,
            )
        elif slots is not None:
            ledger.set("status_by_job", {"1": "ended", "2": "ended"})
            collect_batch(
                "default",
                store=catalog.root,
                wait=True,
                wait_seconds=6,
                advance_waves=True,
            )
            assert not any(path.endswith("/results") for _, path in ledger.events())
        with authority_repository(catalog.root, read_only=True) as repo:
            assert [
                row[0]
                for row in repo.connection.execute(
                    "SELECT remote_id FROM submissions WHERE run_id=? ORDER BY remote_id",
                    ("default",),
                )
            ] == [f"msgbatch_{ordinal}" for ordinal in range(1, count + 1)]
        if allowance is not None:
            resumed = submit_batch("peer", store=catalog.root)
            assert resumed.batch.accepted_jobs == allowance
            if not comparative:
                with (
                    managed_executor(catalog.root, "peer") as owner,
                    owner.repository() as repository,
                ):
                    shard = "unprepared-original"
                    fact(
                        repository,
                        "peer",
                        owner.owner.token,
                        "cursor",
                        DEFERRAL + shard,
                        BatchCapacityDeferralV1(shard_id=shard),
                    )
                with pytest.raises(
                    IntegrityError, match="differs from its prepared job"
                ):
                    export_managed_batch_audit("peer", catalog.root, bundle_id=None)


@pytest.mark.parametrize("explicit_deadline", [False, True], ids=["sized", "explicit"])
def test_managed_messages_study_submit_preserves_explicit_deadline(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit_deadline: bool,
) -> None:
    from judgmentllm.execution import _managed_anthropic_ordinary as controller

    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = write_case(private_directory / "inputs", capture="full")
    spec = json.loads(config.read_bytes())
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 1024}
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(private_directory / "provider.sqlite")
    original_init = AnthropicBatchAdapter.__init__
    original_body = controller._sealed_create_body  # pyright: ignore[reportPrivateUsage]

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(ledger.request)
        original_init(self, context, **kwargs)

    def delayed_body(owner: Any, adapter: Any, budget: Any, prepared: Any, shard: Any):
        assert budget.options.max_io_steps > 1024
        budget.deadline -= 31
        return original_body(owner, adapter, budget, prepared, shard)

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setattr(controller, "_sealed_create_body", delayed_body)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    with installed(ledger, admit_legacy=False):
        prepare_batch(config, store=catalog.root, run_id="bounded")
        status = submit_batch(
            "bounded",
            store=catalog.root,
            options=BatchControlOptionsV1(deadline_seconds=30)
            if explicit_deadline
            else None,
        )
        accepted = 0 if explicit_deadline else 1
        assert status.batch.accepted_jobs == accepted
        assert status.batch.unresolved_operations == 0
        assert (
            len([event for event in ledger.events() if event[0] == "POST"]) == accepted
        )


@pytest.mark.parametrize(
    "comparative,capture,lose_create,expire",
    [
        (False, "minimal", False, 0),
        (True, "minimal", False, 0),
        (False, "full", False, 0),
        (True, "full", False, 0),
        pytest.param(False, "minimal", True, 0, id="unknown-create"),
        pytest.param(False, "minimal", False, 1, id="direct-expired-retry"),
        pytest.param(True, "full", False, 1, id="comparative-wave-expired-retry"),
        pytest.param(False, "full", False, 2, id="two-expired-retry-waves"),
    ],
)
def test_managed_ordinary_messages_batch_uses_one_direct_create_per_job(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparative: bool,
    capture: str,
    lose_create: bool,
    expire: int,
) -> None:
    monkeypatch.setattr(
        AnthropicOrdinaryPartitionV1, "with_provider_capacity", _serial_wave_seal
    )
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    root = private_directory / "inputs"
    config = write_case(root, capture=capture, pairwise=comparative, count=2)
    spec = json.loads(config.read_bytes())
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 1024}
    if capture == "full":
        spec["execution"]["concurrency"] = 1
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(root / "service.sqlite")
    if expire == 1:
        ledger.set("first_result", "expired")
    elif expire == 2:
        ledger.set("expire_entire_jobs", [1, 2])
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
            assert (
                get_batch_status("ordinary", store=catalog.root).result_expirations
                == ()
            )
            return
        accepted = submit_batch("ordinary", store=catalog.root)
        assert accepted.batch.accepted_jobs == 1 and accepted.create_receipt is not None
        (expiry,) = get_batch_status("ordinary", store=catalog.root).result_expirations
        assert expiry.remote_job_id == accepted.create_receipt.remote_id
        assert expiry.file_id is None
        assert expiry.expires_at == datetime(2026, 11, 30, tzinfo=UTC)
        assert expiry.basis == "documented_anthropic_retention"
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
        gathered = collect_batch("ordinary", store=catalog.root)
        assert gathered.run_status == ("partial" if expire else "completed")
        audit = export_batch_provenance("ordinary", store=catalog.root)
        if jobs == 2 and comparative and not expire:
            assert export_batch_provenance("ordinary", store=catalog.root) == audit
            projection = Path(audit.manifest_path)
            projection.rename(projection.with_suffix(".saved"))
            events = ledger.events()
            with pytest.raises(LifecycleError):
                export_batch_provenance(
                    "ordinary", store=catalog.root, bundle_id=audit.manifest.bundle_id
                )
            recovered = export_batch_provenance("ordinary", store=catalog.root)
            assert (
                recovered.manifest.cut.source_manifest_sha256
                == audit.manifest.cut.source_manifest_sha256
            )
            companions = {"members.jsonl", "results.jsonl"}
            assert {
                file.name: file.artifact.sha256
                for file in recovered.manifest.files
                if file.name in companions
            } == {
                file.name: file.artifact.sha256
                for file in audit.manifest.files
                if file.name in companions
            }
            assert Path(recovered.manifest_path).is_file()
            assert (
                export_batch_provenance(
                    "ordinary",
                    store=catalog.root,
                    bundle_id=recovered.manifest.bundle_id,
                )
                == recovered
            )
            assert ledger.events() == events
            audit = recovered
        if jobs == 2:
            original_pass = collect_batch(
                "ordinary", store=catalog.root, original_only=True
            )
            assert original_pass.original_audit is not None
            named = export_batch_provenance(
                "ordinary",
                store=catalog.root,
                bundle_id=original_pass.original_audit.bundle_id,
            )
            assert original_pass.original_audit.audit_manifest_sha256 == bytes_digest(
                canonical_bytes(named.manifest)
            )
        inspected = inspect_anthropic_batch_retry(
            "ordinary", store=catalog.root, bundle_id=audit.manifest.bundle_id
        )
        assert len(inspected.requests) == 2
        if expire:
            eligible = tuple(
                candidate.request_uid
                for candidate in inspected.requests
                if candidate.eligible
            )
            assert len(eligible) == expire
            assert all(
                candidate.reason
                == ("verified_expiration" if candidate.eligible else "successful")
                for candidate in inspected.requests
            )
            if jobs == 1:

                def stop_after_registration(stage: str, _identity: str) -> None:
                    if stage == "after_anthropic_retry_attempts":
                        raise RuntimeError(
                            "synthetic interruption after retry registration"
                        )

                with pytest.raises(LifecycleError):
                    asyncio.run(
                        aretry_anthropic_batch(
                            "ordinary",
                            store=catalog.root,
                            bundle_id=inspected.bundle_id,
                            retry_id="selected",
                            request_uids=eligible,
                            expected_create_proof_sha256=inspected.create_proof_sha256,
                            _fault=stop_after_registration,
                        )
                    )
                resume_batch("ordinary", store=catalog.root)
                assert (
                    len([event for event in ledger.events() if event[0] == "POST"]) == 1
                )
            accepted_retry = retry_anthropic_batch(
                "ordinary",
                store=catalog.root,
                bundle_id=inspected.bundle_id,
                retry_id="selected",
                request_uids=eligible,
                expected_create_proof_sha256=inspected.create_proof_sha256,
            )
            assert accepted_retry.retried_requests == 1
            if jobs == 2:
                events = ledger.events()
                with pytest.raises(LifecycleError, match="a retry is registered"):
                    collect_batch("ordinary", store=catalog.root, original_only=True)
                assert ledger.events() == events
            repeated = retry_anthropic_batch(
                "ordinary",
                store=catalog.root,
                bundle_id=inspected.bundle_id,
                retry_id="selected",
                request_uids=eligible,
                expected_create_proof_sha256=inspected.create_proof_sha256,
            )
            assert repeated.retried_requests == 1
            resume_batch("ordinary", store=catalog.root)
            assert (
                len([event for event in ledger.events() if event[0] == "POST"])
                == jobs + 1
            )
            if expire == 2:
                advanced = retry_anthropic_batch(
                    "ordinary",
                    store=catalog.root,
                    bundle_id=inspected.bundle_id,
                    retry_id="selected",
                    request_uids=eligible,
                    expected_create_proof_sha256=inspected.create_proof_sha256,
                    wait_seconds=5,
                )
                assert advanced.retried_requests == 2
            assert (
                resume_batch("ordinary", store=catalog.root).run_status == "completed"
            )
        else:
            assert {candidate.reason for candidate in inspected.requests} == {
                "successful"
            }
    assert [event for event in ledger.events() if event[0] == "POST"] == [
        ("POST", "/v1/messages/batches")
    ] * (jobs + expire)
    with authority_repository(catalog, read_only=True) as repository:
        results = list(repository.iter_results("ordinary"))
        assert len(results) == (2 + expire) * (1 if comparative else 2)
        assert sum(result.status == "errored" for result in results) == expire * (
            1 if comparative else 2
        )
        receipts = repository.connection.execute(
            "SELECT record_json FROM batch_member_receipts"
        ).fetchall()
        assert len(receipts) == 2 + expire
        assert {json.loads(row[0])["provider_result"] for row in receipts} == (
            {"succeeded", "expired"} if expire else {"succeeded"}
        )


def test_managed_messages_essay_retry_resolves_verified_members(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.batch_models import BatchRunStatusV1

    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = write_case(private_directory / "inputs", capture="full", count=1)
    spec = json.loads(config.read_bytes())
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 1024}
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    spec["execution"].update(grouping="independent", explanations=False)
    traits = spec["rubric"]["traits"]
    traits.append(traits[-1] | {"trait_id": "03"})
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(private_directory / "provider.sqlite")
    ledger.set("status", "ended")
    ledger.set("first_result", "expired")
    ledger.set("invalid_positions", [1])
    original = AnthropicBatchAdapter.__init__

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(ledger.request)
        original(self, context, **kwargs)

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    run = "mixed-essay"
    store = catalog.root
    with installed(ledger, admit_legacy=False):
        prepare_batch(config, run_id=run, store=store)
        with authority_repository(catalog, read_only=True) as repository:
            traits = [
                trait
                for (trait,) in repository.connection.execute(
                    "SELECT t.trait_id FROM batch_prepared_members m "
                    "JOIN attempt_tasks a ON a.run_id=m.run_id AND a.attempt_id=m.attempt_id "
                    "JOIN tasks t ON t.run_id=a.run_id AND t.task_id=a.task_id "
                    "WHERE m.run_id=? ORDER BY m.position",
                    (run,),
                )
            ]
        rejected_trait, _, successful_trait = traits
        ledger.set("traits_1", [successful_trait])
        ledger.set("traits_2", [rejected_trait])
        submit_batch(run, store=store)
        collect_batch(run, store=store)
        with authority_repository(catalog, read_only=True) as repository:
            before = tuple(repository.iter_results(run))
        assert sorted(result.status for result in before) == [
            "complete",
            "errored",
            "errored",
        ]
        accepted = managed_batch_retry(run, store=store, item_ids=("001",))
        assert (
            isinstance(accepted, BatchRunStatusV1)
            and accepted.retry_operation is not None
        )
        assert accepted.retry_operation.authorized_requests == 1
        collect_batch(run, store=store)
        events = ledger.events()
        assert events.count(("POST", "/v1/messages/batches")) == 2
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        reopened = managed_batch_retry(run, store=store, item_ids=("001",))
        assert isinstance(reopened, BatchRunStatusV1)
        assert reopened.retry_operation is not None
        assert (
            reopened.retry_operation.operation_id
            == accepted.retry_operation.operation_id
        )
        assert reopened.retry_operation.disposition == "settled"
        assert ledger.events() == events
        with authority_repository(catalog, read_only=True) as repository:
            after = tuple(repository.iter_results(run))
        assert all(result in after for result in before) and len(after) == 4
        assert {result.trait_id for result in after if result not in before} == {
            rejected_trait
        }


@pytest.mark.parametrize("automatic_retry", [False, True])
def test_managed_anthropic_retry_disjoint_eligibility_and_saved_auto_policy(
    private_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    automatic_retry: bool,
) -> None:
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = write_case(private_directory / "inputs", capture="full", count=2)
    spec = json.loads(config.read_bytes())
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 1024}
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(private_directory / "provider.sqlite")
    ledger.set("first_result", "server_error")
    ledger.set("expire_original_positions", [1])
    original = AnthropicBatchAdapter.__init__

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(ledger.request)
        original(self, context, **kwargs)

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    run = "disjoint"
    store = catalog.root
    with installed(ledger, admit_legacy=False):
        prepare_batch(
            config,
            run_id=run,
            automatic_retry=automatic_retry,
            job_size=BatchJobSizeV1(max_requests=2, max_input_bytes=65536),
            store=store,
        )
        submit_batch(run, store=store)
        collect_batch(run, store=store)
        assert ledger.events().count(("POST", "/v1/messages/batches")) == 1
        report = managed_batch_retry(run, inspect=True, store=store)
        from judgmentllm.execution.anthropic_batch_retry import (
            AnthropicBatchRetrySelectionV1,
        )

        assert isinstance(report, AnthropicBatchRetrySelectionV1)
        from judgmentllm.execution.native_retry_inspection import (
            inspect_managed_retry_page,
        )

        page = inspect_managed_retry_page(run, catalog.root, page_size=1, cursor=None)
        assert page.eligible_explicit.physical_requests == 2
        assert page.eligible_automatic.physical_requests == 1
        assert len(page.requests) == 1 and page.next_cursor is not None

        cut = report.bundle_id
        (expired,) = [
            row for row in report.requests if row.reason == "verified_expiration"
        ]
        (server,) = [
            row for row in report.requests if row.reason == "verified_server_error"
        ]
        if automatic_retry:
            collect_batch(
                run,
                store=store,
                wait=True,
                wait_seconds=10,
                advance_waves=True,
                original_only=True,
            )
            resume_batch(run, store=store, original_only=True)
            assert ledger.events().count(("POST", "/v1/messages/batches")) == 1
        resume_batch(run, store=store)
        assert (
            ledger.events().count(("POST", "/v1/messages/batches"))
            == 1 + automatic_retry
        )

        def retry(member: str, action: Literal["retry", "new"] = "retry"):
            return managed_batch_retry(
                run, action=action, request_uids=(member,), store=store
            )

        if not automatic_retry:
            retry(expired.request_uid)
            with pytest.raises(LifecycleError, match="active Anthropic Batch retry"):
                retry(server.request_uid, "new")
        collect_batch(run, store=store)
        retry(server.request_uid, "new" if not automatic_retry else "retry")
        collect_batch(run, store=store)
        with monkeypatch.context() as offline:
            offline.delenv("ANTHROPIC_API_KEY", raising=False)
            from judgmentllm.batch_models import BatchRunStatusV1

            reopened = retry(server.request_uid)
            assert isinstance(reopened, BatchRunStatusV1)
            assert reopened.retry_operation is not None
            assert reopened.retry_operation.disposition == "settled"
            assert reopened.retry_operation.authorized_requests == 1
            if not automatic_retry:
                first = retry(expired.request_uid)
                assert isinstance(first, BatchRunStatusV1)
                assert first.retry_operation is not None
                assert (
                    first.retry_operation.operation_id
                    != reopened.retry_operation.operation_id
                )
        assert ledger.events().count(("POST", "/v1/messages/batches")) == 3
        cumulative = export_batch_provenance(run, store=store)
        assert cumulative.manifest.bundle_id != cut
    with authority_repository(catalog, read_only=True) as repository:
        results = tuple(repository.iter_results(run))
        assert len(results) == 4 * 2
        assert sum(row.status == "complete" for row in results) == 4


def test_anthropic_saved_retry_partitions_can_run_together(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.batch_models import BatchRunStatusV1

    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    config = write_case(private_directory / "inputs", capture="full", count=2)
    values = json.loads(config.read_bytes())
    values["model"] = "claude-haiku-5-5"
    values["generation"] = {"max_output_tokens": 1024}
    values["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(values), encoding="utf-8")
    ledger = Service(private_directory / "provider.sqlite")
    ledger.set("expire_entire_jobs", [1, 2])
    original_adapter = AnthropicBatchAdapter.__init__

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(ledger.request)
        original_adapter(self, context, **kwargs)

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    run, root = "concurrent-retry", catalog.root
    with installed(ledger, admit_legacy=False):
        prepare_batch(
            config,
            run_id=run,
            store=root,
            job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=65536),
        )
        assert submit_batch(run, store=root).batch.accepted_jobs == 2
        collect_batch(run, store=root)
        ledger.set("status", "in_progress")
        first = managed_batch_retry(run, store=root)
        second = resume_batch(run, store=root)
        assert isinstance(first, BatchRunStatusV1)
        assert isinstance(second, BatchRunStatusV1)
        assert first.batch.accepted_jobs == 3
        assert second.batch.accepted_jobs == 4 and second.batch.recovery_required
        assert ledger.events().count(("POST", "/v1/messages/batches")) == 4
        ledger.set("status", "ended")
        resumed = managed_batch_retry(run, store=root, action="resume")
        assert (
            isinstance(resumed, BatchRunStatusV1)
            and resumed.retry_operation is not None
        )
        assert resumed.retry_operation.disposition == "settled"
        assert ledger.events().count(("POST", "/v1/messages/batches")) == 4
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    completed = managed_batch_retry(run, store=root)
    assert isinstance(completed, BatchRunStatusV1)
    assert completed.retry_operation is not None
    assert completed.retry_operation.settled_requests == 2


@pytest.mark.parametrize("comparative", [False, True])
def test_managed_messages_cancel_exact_job_and_collect_late_rows(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch, comparative: bool
) -> None:
    from judgmentllm.native_batch import cancel_batch

    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    inputs = private_directory / "inputs"
    config = write_case(inputs, capture="full", pairwise=comparative, count=2)
    spec = json.loads(config.read_bytes())
    spec["model"] = "claude-haiku-5-5"
    spec["generation"] = {"max_output_tokens": 1024}
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="anthropic.messages.output_config.format",
    )
    config.write_text(json.dumps(spec), encoding="utf-8")
    ledger = Service(inputs / "synthetic.sqlite")
    ledger.set("pairwise", comparative)
    ledger.set("status", "in_progress")
    original_init = AnthropicBatchAdapter.__init__

    def initialize(
        self: AnthropicBatchAdapter, context: AnthropicBatchContextV1, **kwargs: Any
    ) -> None:
        kwargs["fixture_transport"] = httpx2.MockTransport(ledger.request)
        original_init(self, context, **kwargs)

    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", initialize)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-batch-key")
    with installed(ledger, admit_legacy=False):
        prepared = prepare_batch(config, store=catalog.root, run_id="control")
        seal = prepared.source_manifest_sha256
        assert seal is not None
        assert submit_batch("control", store=catalog.root).batch.accepted_jobs == 1
        with managed_executor(catalog, "control"):
            with pytest.raises(LifecycleError, match="run is active"):
                cancel_batch("control", store=catalog.root, expected_cancel_seal=seal)
        status = cancel_batch("control", store=catalog.root, expected_cancel_seal=seal)
        assert status.batch.local_stop and status.batch.accepted_jobs == 1
        assert status.batch.managed_cancellation is not None
        assert status.batch.managed_cancellation.acknowledged == 1
        cancel_batch("control", store=catalog.root, expected_cancel_seal=seal)
        before = export_batch_provenance("control", store=catalog.root)
        ledger.set("status", "ended")
        collect_batch("control", store=catalog.root)
        after = export_batch_provenance("control", store=catalog.root)
        assert before.manifest.bundle_id != after.manifest.bundle_id
        reopened = export_batch_provenance(
            "control", store=catalog.root, bundle_id=before.manifest.bundle_id
        )
        assert reopened.manifest == before.manifest
        posts = [path for method, path in ledger.events() if method == "POST"]
        assert posts == [
            "/v1/messages/batches",
            "/v1/messages/batches/msgbatch_1/cancel",
        ]
        with authority_repository(catalog, read_only=True) as repository:
            assert any(
                x.status == "complete" for x in repository.iter_results("control")
            )
