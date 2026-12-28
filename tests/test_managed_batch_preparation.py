"""Offline exact-set preparation for supported native Batch adapters."""

import asyncio
import json
from pathlib import Path
from typing import Literal

import pytest
from openai_batch_fixture import specification
from test_managed_decisions_cut import private_directory as private_directory
from test_prepared_request_preview import (  # pyright: ignore[reportPrivateUsage]
    _explicit_choice_config,  # pyright: ignore[reportPrivateUsage]
    _explicit_config,  # pyright: ignore[reportPrivateUsage]
)
from typer.testing import CliRunner

from judgmentllm.anthropic_batch_transport import batch_context as anthropic_context
from judgmentllm.batch_job_plan import BatchJobSizeV1
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchOperationIntentV1,
    GeminiStudyExecutionShardV1,
)
from judgmentllm.cli import app
from judgmentllm.config import load_run_spec
from judgmentllm.execution.native_batch import (
    InvocationBudget,
    invoke_managed_batch_operation,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.native_batch import (
    get_batch_status,
    prepare_batch,
    stop_batch,
    submit_batch,
)
from judgmentllm.openai_batch_transport import batch_context as openai_context
from judgmentllm.persistence import project_namespace
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.hashing import bytes_digest, semantic_digest
from judgmentllm.persistence.repository import ReadOnlyRepository
from judgmentllm.preparation import prepare_managed_batch_run, prepare_run
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
    ExecutableRunManifestV16,
    ExecutableRunManifestV20,
    parse_executable_manifest,
)
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
from scripts.anthropic_batch_fixture import write_case
from scripts.gemini_batch_fixture import write_case as gemini_case


def test_public_managed_store_initialization_requires_an_empty_directory(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project_namespace, "default_base", lambda: private_directory)
    root = private_directory / "active"
    runner = CliRunner()
    initialized = runner.invoke(app, ["runs", "init", "--store", str(root), "--json"])
    assert initialized.exit_code == 0, initialized.output
    data = json.loads(initialized.stdout)["data"]
    assert data["database_bytes"] > 0 and data["reserved_bytes"] == 0
    activation = root / "authority-v1.json"
    original = activation.read_bytes()
    repeated = runner.invoke(app, ["runs", "init", "--store", str(root), "--json"])
    assert repeated.exit_code == 1
    refusal = json.loads(repeated.stdout)
    assert (
        refusal["data"]["project_storage"]["code"] == "project_preparation_incomplete"
    )
    assert "already claimed this folder" in refusal["error"]["message"]
    assert activation.read_bytes() == original
    assert list(root.glob("authority*"))


def test_managed_scoring_receipts_sync_only_known_regular_files(
    private_directory: Path,
) -> None:
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    receipt = catalog.root / "run-handle.json"
    receipt.write_bytes(b"{}")
    runner = CliRunner()
    args = ["runs", "sync-scoring-receipts", "--store", str(catalog.root), "--json"]
    synced = runner.invoke(app, [*args, "--file", receipt.name])
    assert synced.exit_code == 0, synced.output
    assert json.loads(synced.stdout)["data"]["files"] == [receipt.name]
    invalid = runner.invoke(app, [*args, "--file", "../run-handle.json"])
    assert invalid.exit_code == 2
    assert receipt.read_bytes() == b"{}"


@pytest.mark.parametrize("capture", ["full", "minimal"])
@pytest.mark.parametrize("comparative", [False, True])
def test_managed_gemini_developer_preparation_reuses_its_exact_seal(
    private_directory: Path,
    capture: str,
    comparative: bool,
) -> None:
    config = gemini_case(
        private_directory / "inputs", capture=capture, pairwise=comparative
    )
    job_size = None
    if comparative:
        original = json.loads(config.read_bytes())
        original["model"] = "gemini-3.5-flash-lite"
        original["prompt"].update(
            structured_output="native",
            native_mechanism="gemini.generate_content.response_json_schema",
        )
        original["generation"] = {"max_output_tokens": 1024}
        config.write_text(json.dumps(original), encoding="utf-8")
        job_size = BatchJobSizeV1(max_requests=1, max_input_bytes=65536)
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    historical_root = private_directory / "historical"
    historical = prepare_batch(
        config,
        store=historical_root,
        run_id="gemini",
        enable_remote=True,
        job_size=job_size,
    )
    managed = prepare_batch(
        config,
        store=catalog.root,
        run_id="gemini",
        enable_remote=True,
        job_size=job_size,
    )
    assert managed.source_manifest_sha256 is not None
    assert historical.source_manifest_sha256 is not None
    args = [
        "runs",
        "preview",
        "--run",
        "gemini",
        "--store",
        str(catalog.root),
        "--expected-seal",
        managed.source_manifest_sha256,
        *(("--pair-uid", "01") if comparative else ("--item-id", "001")),
        "--json",
    ]
    preview = CliRunner().invoke(app, args)
    assert preview.exit_code == 0, preview.stdout
    preview_data = json.loads(preview.stdout)["data"]
    assert preview_data["availability"] == (
        "minimal_capture" if capture == "minimal" else "exact"
    )
    wrong = list(args)
    wrong[wrong.index("--expected-seal") + 1] = "0" * 64
    assert CliRunner().invoke(app, wrong).exit_code != 0
    assert (
        get_batch_status("gemini", store=catalog.root).source_manifest_sha256
        == managed.source_manifest_sha256
    )
    with authority_repository(catalog, read_only=True) as repository:
        manifest = parse_executable_manifest(
            repository.read_retained_artifact(
                "gemini", repository.get_manifest("gemini").artifact
            )
        )
        assert isinstance(manifest, ExecutableRunManifestV16)
        shards = tuple(iter_verified_batch_shards(repository, manifest))
        assert len(shards) == (2 if comparative else 1)
        assert sum(len(members) for _, members in shards) == 2
        assert all(
            (shard.input.relative_path is not None) == (capture == "full")
            for shard, _ in shards
        )
    if comparative:
        assert isinstance(manifest, ExecutableRunManifestV20)
        assert manifest.original_admission == "provider_capacity"
        assert managed.source_manifest_sha256 != historical.source_manifest_sha256
        historical_projection = historical.artifacts["manifest"]
        assert historical_projection is not None
        historical_manifest = parse_executable_manifest(
            Path(historical_projection).read_bytes()
        )
        assert isinstance(historical_manifest, ExecutableRunManifestV20)
        assert historical_manifest.original_admission is None
        assert historical_manifest.native_batch_retry_version is None
        assert manifest.native_batch_retry_version == 1
        scheduling_fields = {
            "original_admission",
            "batch_index_sha256",
            "native_batch_retry_version",
        }
        assert manifest.model_dump(exclude=scheduling_fields) == (
            historical_manifest.model_dump(exclude=scheduling_fields)
        )
        with ReadOnlyRepository(historical_root) as repository:
            historical_shards = tuple(
                iter_verified_batch_shards(repository, historical_manifest)
            )
        for (shard, members), (older, older_members) in zip(
            shards, historical_shards, strict=True
        ):
            assert isinstance(shard, GeminiStudyExecutionShardV1)
            assert isinstance(older, GeminiStudyExecutionShardV1)
            assert members == older_members
            assert older.estimated_input_tokens is None
            assert shard.estimated_input_tokens is not None
            assert shard.estimated_input_tokens > 0
            assert shard.model_dump(exclude={"estimated_input_tokens"}) == (
                older.model_dump(exclude={"estimated_input_tokens"})
            )
    else:
        assert managed.source_manifest_sha256 == historical.source_manifest_sha256
        with pytest.raises(LifecycleError, match="qualified provider controller"):
            submit_batch(
                "gemini",
                store=catalog.root,
                gemini_developer_seal=managed.source_manifest_sha256,
            )


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_public_managed_batch_preparation_and_local_stop(
    private_directory: Path, provider: Literal["openai", "anthropic"]
) -> None:
    inputs = private_directory / "inputs"
    inputs.mkdir()
    spec = (
        specification(inputs, capture="minimal")
        if provider == "openai"
        else load_run_spec(write_case(inputs, capture="minimal", count=2))
    )
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    run_id = "public-batch"
    prepared = prepare_batch(spec, store=catalog.root, run_id=run_id)
    assert prepared.source_manifest_sha256 is not None
    assert prepared.artifacts["registry"] is None
    projection = prepared.artifacts["manifest"]
    assert projection is not None
    path = Path(projection)
    assert bytes_digest(path.read_bytes()) == prepared.source_manifest_sha256
    path.unlink()
    reopened = get_batch_status(run_id, store=catalog.root)
    assert reopened.storage_estimate is not None
    assert reopened.storage_estimate.physical_requests == prepared.batch.missing_members
    assert reopened.model_copy(
        update={"storage_estimate": None}
    ) == prepared.model_copy(update={"storage_estimate": None})
    assert not path.exists()
    proof = CliRunner().invoke(
        app,
        [
            "runs",
            "preparation-manifest",
            "--run",
            run_id,
            "--store",
            str(catalog.root),
            "--json",
        ],
    )
    assert proof.exit_code == 0, proof.output
    assert (
        json.loads(proof.stdout)["data"]["source_manifest_sha256"]
        == prepared.source_manifest_sha256
    )
    assert bytes_digest(path.read_bytes()) == prepared.source_manifest_sha256
    with pytest.raises(
        LifecycleError,
        match="original Responses scope|native Responses settings|original direct scope",
    ):
        submit_batch(run_id, store=catalog.root, spec=spec)
    stopped = stop_batch(run_id, store=catalog.root)
    assert stopped.run_status == "cancelled"
    assert stopped.source_manifest_sha256 == prepared.source_manifest_sha256
    with authority_repository(catalog, read_only=True) as repository:
        assert tuple(repository.iter_submissions(run_id)) == ()


@pytest.mark.parametrize("capture", ["full", "minimal"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_managed_batch_preparation_preserves_production_seal(
    private_directory: Path, provider: Literal["openai", "anthropic"], capture: str
) -> None:
    inputs = private_directory / "inputs"
    inputs.mkdir()
    if provider == "openai":
        spec = specification(inputs, capture=capture)
        adapter = OpenAIBatchAdapter(openai_context(spec))
        expected = ExecutableRunManifestV13
    else:
        spec = load_run_spec(write_case(inputs, capture=capture, count=2))
        adapter = AnthropicBatchAdapter(anthropic_context(spec))
        expected = ExecutableRunManifestV14
    with prepare_run(
        spec,
        store=private_directory / "historical",
        run_id="batch",
        capabilities=adapter.capabilities(spec),
        _batch_adapter=adapter,
    ) as baseline:
        assert type(baseline.manifest) is expected
        seal = baseline.manifest
        members = tuple(iter_verified_batch_shards(baseline.repository, seal))
        assert sum(len(group) for _, group in members) == 2
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    with prepare_managed_batch_run(
        spec, store=catalog.root, run_id="batch", adapter=adapter
    ) as prepared:
        assert prepared.manifest == seal
        assert tuple(iter_verified_batch_shards(prepared.repository, seal)) == members
        manifest_sha256 = prepared.manifest_sha256

    async def require_existing_controller() -> None:
        shard, _ = members[0]
        with managed_executor(catalog, "batch") as executor:
            logical = semantic_digest(
                "batch-logical-operation-v1", ["batch", shard.shard_id, "upload", None]
            )
            intent = BatchOperationIntentV1(
                run_id="batch",
                shard_id=shard.shard_id,
                logical_id=logical,
                instance_id=semantic_digest(
                    "batch-operation-instance-v1", [logical, 1]
                ),
                sequence=1,
                kind="upload",
                service_id=adapter.identity,
                manifest_sha256=manifest_sha256,
                payload_sha256=shard.input.sha256,
                owner_token=executor.owner.token,
            )
            with pytest.raises(LifecycleError, match="qualified provider controller"):
                await invoke_managed_batch_operation(
                    executor,
                    adapter,
                    InvocationBudget(BatchControlOptionsV1()),
                    intent,
                    shard.input,
                    b"",
                    bind=lambda _repository, _intent: pytest.fail(
                        "Unexpected provider intent"
                    ),
                    evidence_bytes=1024**2,
                    admission_limit=2 * 1024**2,
                )
            with executor.repository(read_only=True) as repository:
                assert (
                    repository.connection.execute(
                        "SELECT count(*) FROM batch_operations"
                    ).fetchone()[0]
                    == 0
                )

    asyncio.run(require_existing_controller())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("pairwise", [False, True])
def test_managed_explicit_cache_prepares_and_reopens_without_dispatch(
    private_directory: Path, provider: str, pairwise: bool
) -> None:
    materials = private_directory / "inputs"
    materials.mkdir()
    config = (
        _explicit_choice_config(materials, provider=provider)
        if pairwise
        else _explicit_config(materials, provider=provider)
    )
    if pairwise:
        cfg = json.loads(config.read_text())
        cfg["generation"] = {"max_output_tokens": 2048}
        config.write_text(json.dumps(cfg))
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    status = prepare_batch(
        config,
        store=catalog.root,
        run_id="explicit",
        job_size=BatchJobSizeV1(max_requests=1, max_input_bytes=65536),
    )
    assert status.source_manifest_sha256 is not None
    assert status.batch.jobs == 2
    assert status.batch.accepted_jobs == 0
    reopened = get_batch_status("explicit", store=catalog.root)
    assert reopened.storage_estimate is not None
    assert reopened.storage_estimate.physical_requests == 2
    assert reopened.model_copy(update={"storage_estimate": None}) == status.model_copy(
        update={"storage_estimate": None}
    )
    with authority_repository(catalog, read_only=True) as repository:
        seal = repository.get_manifest("explicit").artifact
        manifest = parse_executable_manifest(
            repository.read_retained_artifact("explicit", seal)
        )
        assert isinstance(
            manifest, (ExecutableRunManifestV13, ExecutableRunManifestV14)
        )
        assert manifest.cache_policy_version == 3
        assert manifest.ordinary_partition is not None
        assert manifest.ordinary_partition.original_admission == "provider_capacity"
        assert manifest.batch_shard_count == 2
        for _, (member,) in iter_verified_batch_shards(repository, manifest):
            payload = json.loads(
                repository.read_retained_artifact("explicit", member.payload)
            )
            if provider == "openai":
                assert payload["prompt_cache_options"] == {"mode": "explicit"}
                content = payload["input"][0]["content"]
                marker = "prompt_cache_breakpoint"
            else:
                content = payload["messages"][0]["content"]
                marker = "cache_control"
            assert all(marker in block for block in content[:-1])
            assert marker not in content[-1]
    with authority_repository(catalog, read_only=True) as repository:
        assert tuple(repository.iter_submissions("explicit")) == ()
