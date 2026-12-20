"""Offline exact-set preparation for supported native Batch adapters."""

from pathlib import Path
from typing import Literal

import pytest
from openai_batch_fixture import specification
from test_managed_decisions_cut import private_directory as private_directory

from judgmentllm.anthropic_batch_transport import batch_context as anthropic_context
from judgmentllm.config import load_run_spec
from judgmentllm.openai_batch_transport import batch_context as openai_context
from judgmentllm.persistence.authority import ManagedCatalog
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
