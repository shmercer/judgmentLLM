"""Catalog-bound live preparation uses existing native wire commitments."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import test_anthropic_lifecycle as anthropic_fixture
import test_gemini_lifecycle as gemini_fixture
import test_openai_lifecycle as openai_fixture
from pydantic import ValidationError

from judgmentllm import production_registry, production_transport
from judgmentllm.config import GenerationSpec, RunSpecV3, validate_run_spec
from judgmentllm.lifecycle import (
    _production_context,
    _profile,
    prepare_managed_generative_live,
)
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.models import AttemptRecord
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


def _exemplar_spec(
    inputs: Path, route: str, mode: str, grouping: str, capture: str = "full"
) -> RunSpecV3:
    if route == "anthropic":
        original = anthropic_fixture.production_spec(inputs, grouping=grouping)
    elif route == "gemini":
        original = gemini_fixture.production_spec(inputs, grouping=grouping)
    else:
        original = openai_fixture.production_spec(inputs, route, grouping=grouping)
    authored = original.model_dump()
    authored["capture"] = capture
    authored["execution"]["mode"] = mode
    authored["exemplars"] = [
        {
            "exemplar_id": "reference-z",
            "text": "First reference café.",
            "scores": {"02": "high", "01": "low"},
            "rationales": {"02": "Second criterion.", "01": "First criterion."},
            "metadata": {"z": ["last", "first"], "a": {"z": 1, "a": 2}},
        },
        {
            "exemplar_id": "reference-a",
            "text": "Second reference.",
            "scores": {"01": "high"},
        },
    ]
    spec = validate_run_spec(authored)
    assert isinstance(spec, RunSpecV3)
    return spec


@pytest.mark.parametrize(
    "route,mode,grouping",
    [
        ("anthropic", "live", "independent"),
        ("anthropic", "bulk_live", "grouped"),
        ("responses", "bulk_live", "grouped"),
        ("gemini", "live", "grouped"),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_generative_exemplar_seal_survives_restart(
    home_store: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    mode: str,
    grouping: str,
    legacy: bool,
) -> None:
    from judgmentllm import native_prompts
    from judgmentllm.exemplar_rendering import render_generative_exemplar
    from judgmentllm.persistence.hashing import canonical_bytes
    from judgmentllm.prompts import _exemplar_text
    from judgmentllm.transport import physical_identity

    inputs = home_store / "input"
    inputs.mkdir()
    spec = _exemplar_spec(inputs, route, mode, grouping)
    canonical = validate_run_spec(json.loads(canonical_bytes(spec)))
    assert isinstance(canonical, RunSpecV3)
    # Quoting a second representation in ordinary response data cannot change
    # which copy is the protected reference to be reconstructed.
    (inputs / "responses.jsonl").write_text(
        json.dumps(
            {
                "item_id": "001",
                "text": "A student quotes a reference:\n"
                + render_generative_exemplar(canonical.exemplars[0]),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    catalog = home_store / "authority"
    ManagedCatalog(catalog).bootstrap()
    context = _production_context(spec)
    observations: dict[str, list[tuple[AttemptRecord, bytes, bytes]]] = {}
    for name, authored in (("authored", spec), ("canonical", canonical)):
        with monkeypatch.context() as renderer:
            if legacy:
                renderer.setattr(
                    native_prompts, "render_generative_exemplar", _exemplar_text
                )
            with (
                ExitStack() as scope,
                prepare_run(
                    authored,
                    store=catalog,
                    run_id=name,
                    capabilities=_profile(authored, None),
                    transport_context=context,
                    _managed_scope=scope,
                    _managed_live_auto=False,
                ) as prepared,
            ):
                attempts = list(prepared.repository.iter_attempts(name))
                observations[name] = [
                    (
                        attempt,
                        prepared.repository.read_retained_artifact(
                            name,
                            prepared.repository.get_registered_artifact(
                                name, attempt.prompt_sha256
                            ),
                        ),
                        prepared.repository.read_retained_artifact(
                            name,
                            prepared.repository.get_registered_artifact(
                                name, attempt.payload_sha256
                            ),
                        ),
                    )
                    for attempt in attempts
                ]
                assert attempts
    authored_prompts = [prompt for _, prompt, _ in observations["authored"]]
    canonical_prompts = [prompt for _, prompt, _ in observations["canonical"]]
    assert (authored_prompts != canonical_prompts) is legacy
    for name, entries in observations.items():
        with (
            authority_repository(catalog, read_only=True) as repository,
            _reopen_prepared_run(
                repository, name, scope=None, transport_context=context
            ) as reopened,
        ):
            for attempt, prompt, payload in entries:
                dependency = reopened.dependency_for_request(attempt.request_uid)
                wire = reopened.prepare_transport_attempt(
                    dependency,
                    physical_identity(name, attempt.request_uid, attempt.attempt_id),
                )
                assert wire.content_artifacts()["prompt"] == prompt
                assert wire.content_artifacts()["payload"] == payload
                assert wire.prompt_sha256 == attempt.prompt_sha256
                assert wire.payload_sha256 == attempt.payload_sha256
                assert prompt.index(b"First reference") < prompt.index(
                    b"Second reference"
                )
                assert b'["last", "first"]' in prompt
                score_order = (
                    b'{"02": "high", "01": "low"}'
                    if legacy and name == "authored"
                    else b'{"01": "low", "02": "high"}'
                )
                assert score_order in prompt
            assert not list(repository.iter_submissions(name))


def test_legacy_generative_reconstruction_requires_retained_committed_bytes(
    home_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm import native_prompts
    from judgmentllm.preparation.freezing import SealedRequestReconstructionError
    from judgmentllm.preparation.session import PreparedRun
    from judgmentllm.prompts import _exemplar_text
    from judgmentllm.transport import physical_identity

    inputs = home_store / "input"
    inputs.mkdir()
    spec = _exemplar_spec(inputs, "anthropic", "bulk_live", "grouped")
    catalog = home_store / "store"
    ManagedCatalog(catalog).bootstrap()
    context = _production_context(spec)
    with monkeypatch.context() as renderer:
        renderer.setattr(native_prompts, "render_generative_exemplar", _exemplar_text)
        with (
            ExitStack() as scope,
            prepare_run(
                spec,
                store=catalog,
                run_id="original",
                capabilities=_profile(spec, None),
                transport_context=context,
                _managed_scope=scope,
                _managed_live_auto=False,
            ) as prepared,
        ):
            original = next(prepared.repository.iter_attempts("original"))
    with (
        authority_repository(catalog, read_only=True) as repository,
        _reopen_prepared_run(
            repository, "original", scope=None, transport_context=context
        ) as opened,
    ):
        frozen = opened.transport_for_attempt(original.attempt_id)
        with pytest.raises(ValidationError, match="Invalid evidence record"):
            frozen.model_copy(update={"payload_sha256": "0" * 64})
        identity = physical_identity(
            "original", original.request_uid, original.attempt_id
        )
        opened.prepare_transport_attempt(
            opened.dependency_for_request(original.request_uid), identity, frozen=frozen
        )
        assert not list(repository.iter_submissions("original"))

    read_artifact = PreparedRun._read_frozen_transport_content

    def wrong_payload(
        prepared: PreparedRun, sha256: str, size: int, media_type: str
    ) -> bytes:
        raw = read_artifact(prepared, sha256, size, media_type)
        return raw[:-1] + b" " if media_type == "application/json" else raw

    with monkeypatch.context() as unverified:
        unverified.setattr(PreparedRun, "_read_frozen_transport_content", wrong_payload)
        with (
            authority_repository(catalog, read_only=True) as repository,
            pytest.raises(SealedRequestReconstructionError, match="committed bytes"),
        ):
            _reopen_prepared_run(
                repository, "original", scope=None, transport_context=context
            )

    with (inputs / "responses.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(
            '{"item_id":"changed","text":"Changed after original preparation."}\n'
        )
    with (
        authority_repository(catalog, read_only=True) as repository,
        pytest.raises(PreparationError, match="original sources changed"),
    ):
        _reopen_prepared_run(
            repository, "original", scope=None, transport_context=context
        )
    with authority_repository(catalog, read_only=True) as repository:
        assert list(repository.iter_attempts("original")) == [original]
        assert not list(repository.iter_submissions("original"))


@pytest.mark.parametrize("automatic", [False, True])
def test_documented_responses_scope_excludes_managed_automatic_retry(
    home_store: Path, monkeypatch: pytest.MonkeyPatch, automatic: bool
) -> None:
    original = openai_fixture.production_spec(home_store / "inputs", explanations=False)
    spec = original.model_copy(
        update={
            "account_scope": None,
            "generation": GenerationSpec(max_output_tokens=64),
            "prompt": original.prompt.model_copy(
                update={
                    "structured_output": "native",
                    "native_mechanism": "openai.responses.text.format",
                }
            ),
        }
    )
    config = home_store / "spec.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    lookups: list[object] = []

    def observe(scope: object) -> None:
        lookups.append(scope)

    monkeypatch.setattr(production_registry, "_profile_for", observe)
    monkeypatch.setattr(production_transport, "_profile_for", observe)
    root = home_store / "store"
    result = prepare_managed_generative_live(
        config, run_id="documented-live", store=root, automatic_retry=automatic
    )
    assert result.generative_run is not None
    with authority_repository(root, read_only=True) as repository:
        manifest = _load_manifest(repository, "documented-live", unsealed=False)
        assert manifest.managed_live_retry is not None
        assert manifest.managed_live_retry.automatic_retry == automatic
        assert not list(repository.iter_submissions("documented-live"))
    assert bool(lookups) == automatic
