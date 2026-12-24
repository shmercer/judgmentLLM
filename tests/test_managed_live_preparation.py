"""Catalog-bound live preparation uses existing native wire commitments."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import test_anthropic_lifecycle as anthropic_fixture
import test_gemini_lifecycle as gemini_fixture
import test_openai_lifecycle as openai_fixture

from judgmentllm.config import RunSpecV3, validate_run_spec
from judgmentllm.lifecycle import _production_context, _profile
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.preparation import _load_manifest, _reopen_prepared_run, prepare_run
from judgmentllm.preparation.freezing import PreparationError


@pytest.fixture
def home_store() -> Iterator[Path]:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError:
        pytest.skip("Managed preparation needs a qualified runtime")
    with TemporaryDirectory(prefix=".g4-managed-prep-", dir=Path.home()) as root:
        yield Path(root)


@pytest.mark.parametrize("route", ["responses", "anthropic", "gemini"])
@pytest.mark.parametrize("mode,auto", [("live", False), ("bulk_live", True)])
def test_managed_generative_transport_index_reopens_under_original_catalog(
    home_store: Path, route: str, mode: str, auto: bool
) -> None:
    root = home_store / "store"
    inputs = home_store / "authoring"
    inputs.mkdir()
    if route == "anthropic":
        original = anthropic_fixture.production_spec(inputs, explanations=False)
    elif route == "gemini":
        original = gemini_fixture.production_spec(inputs, explanations=False)
    else:
        original = openai_fixture.production_spec(inputs, route, explanations=False)
    wire = original.model_dump()
    wire["execution"]["mode"] = mode
    spec = validate_run_spec(wire)
    assert isinstance(spec, RunSpecV3)
    catalog = ManagedCatalog(root)
    catalog.bootstrap()
    context = _production_context(spec)
    with (
        ExitStack() as scope,
        prepare_run(
            spec,
            store=root,
            run_id="g4-prepared",
            capabilities=_profile(spec, None),
            transport_context=context,
            _managed_scope=scope,
            _managed_live_auto=auto,
        ) as prepared,
    ):
        seal = prepared.manifest_sha256
        assert prepared.manifest.execution.mode == mode
        assert prepared.manifest.original_live_store_sha256 is None
        assert prepared.manifest.managed_live_retry is not None
        assert prepared.manifest.managed_live_retry.automatic_retry == auto
        assert not list(prepared.repository.iter_submissions("g4-prepared"))
    with authority_repository(root, read_only=True) as repository:
        manifest = _load_manifest(repository, "g4-prepared", unsealed=False)
        with _reopen_prepared_run(
            repository,
            "g4-prepared",
            scope=None,
            transport_context=context,
        ) as reopened:
            assert reopened.manifest == manifest
            assert reopened.manifest_sha256 == seal
            attempts = list(repository.iter_attempts("g4-prepared"))
            assert attempts and all(attempt.attempt_number == 1 for attempt in attempts)
            for attempt in attempts:
                assert (
                    reopened.transport_for_attempt(attempt.attempt_id).payload_sha256
                    == attempt.payload_sha256
                )


def test_live_retry_policy_cannot_seal_in_legacy_store(tmp_path: Path) -> None:
    with pytest.raises(PreparationError, match="managed store"):
        prepare_run(
            openai_fixture.production_spec(tmp_path, "responses", explanations=False),
            store=tmp_path / "legacy",
            run_id="test",
            _managed_live_auto=False,
        )
    assert not (tmp_path / "legacy").exists()
