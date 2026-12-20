"""Offline exact-set preparation for supported native Batch adapters."""

import asyncio
from pathlib import Path
from typing import Literal

import pytest
from openai_batch_fixture import specification
from test_managed_decisions_cut import private_directory as private_directory

from judgmentllm.anthropic_batch_transport import batch_context as anthropic_context
from judgmentllm.batch_models import BatchControlOptionsV1, BatchOperationIntentV1
from judgmentllm.config import load_run_spec
from judgmentllm.execution.native_batch import (
    InvocationBudget,
    invoke_managed_batch_operation,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.openai_batch_transport import batch_context as openai_context
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.hashing import semantic_digest
from judgmentllm.preparation import prepare_managed_batch_run, prepare_run
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV13,
    ExecutableRunManifestV14,
)
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
from scripts.anthropic_batch_fixture import write_case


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
                    bind=lambda _: pytest.fail("Unexpected provider intent"),
                    evidence_bytes=1024**2,
                    admission_limit=2 * 1024**2,
                    free_space_floor=0,
                )
            with executor.repository(read_only=True) as repository:
                assert (
                    repository.connection.execute(
                        "SELECT count(*) FROM batch_operations"
                    ).fetchone()[0]
                    == 0
                )

    asyncio.run(require_existing_controller())
