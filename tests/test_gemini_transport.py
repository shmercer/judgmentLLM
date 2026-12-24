"""Offline production byte commitments without synthetic execution authority."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import json
import os
import socket
import sqlite3
import subprocess
import sys
from base64 import b64encode
from collections.abc import AsyncIterator, Callable
from contextlib import closing
from dataclasses import replace
from datetime import date
from pathlib import Path
from shutil import copytree
from typing import TYPE_CHECKING, Any, Literal, cast, get_type_hints

import pytest
from gemini_batch_sdk_probe import (
    AuthorityEvent,
    AuthorityFixture,
    AuthorityReadFixture,
    AuthorityStore,
    StreamTrace,
    authority_events,
    streamed_fixture,
)
from gemini_fixture import batch_preparation_case, case, wire_for
from test_batch_compatibility import HistoricalCopy
from test_batch_compatibility import historical_copy as historical_copy
from transport_contract import (
    assert_frozen_reconstruction_and_subset_lineage,
    assert_probe_selection_does_not_claim_serving_model_support,
    assert_protected_templates_limits_and_mutation_guard,
)

from judgmentllm import _gemini_batch_wire, lifecycle, native_batch, preparation
from judgmentllm._gemini_batch_wire import (
    CONTROL_LIMIT,
    MAX_READS,
    MEDIA_LIMIT,
    BatchWireError,
    CancellationSafeStream,
    FileWire,
    JobWire,
    project_file,
    project_job,
    project_result_row,
    read_body,
)
from judgmentllm.batch_models import (
    BatchLimitsV1,
    BatchMockOptions,
    BatchOperationReceiptV1,
    BatchShardV1,
    GeminiBatchContextV1,
    GeminiBatchShardV1,
)
from judgmentllm.config import (
    ExecutionSpec,
    GenerationSpec,
    PromptSpecV3,
    RunSpecV3,
    load_run_spec,
    validate_run_spec,
)
from judgmentllm.evidence.scope import EvidenceProvenance
from judgmentllm.execution.processing import interpret
from judgmentllm.gemini_batch_transport import compile_row
from judgmentllm.gemini_registry import _QualifiedProfile
from judgmentllm.gemini_transport import (
    GeminiProductionContext,
    OutputCommitmentV6,
    PreparedRequestV6,
    TransportCommitmentV4,
    build_output_commitment_v6,
    prepare_production_request,
    production_context,
    production_context_digest,
)
from judgmentllm.lifecycle_models import ExecutionPlan, LifecycleError
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError, RunRecord, utc_now
from judgmentllm.persistence.native_batch import put, register, rows
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import PlannedRequest, plan_record, stable_id
from judgmentllm.preparation import RequestDependency
from judgmentllm.preparation.batch import members_for
from judgmentllm.preparation.freezing import PreparationError
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV15,
    parse_executable_manifest,
)
from judgmentllm.providers import ParsedResponse
from judgmentllm.providers.gemini_response import _generate_content_output, _usage
from judgmentllm.reasoning import ReasoningSpec
from judgmentllm.results import PairwiseResult, RubricResult
from judgmentllm.service_tiers import ServiceQualificationScope
from judgmentllm.transport import TransportIntegrityError, _contract, physical_identity

if TYPE_CHECKING:
    from httpx2 import Response


@pytest.fixture(autouse=True)
def external_network_forbidden(monkeypatch: pytest.MonkeyPatch) -> None:
    original = socket.socket.connect
    original_dns = socket.getaddrinfo

    def connect(current: socket.socket, address: Any) -> Any:
        if current.family in {socket.AF_INET, socket.AF_INET6} and address[0] not in {
            "127.0.0.1",
            "::1",
        }:
            raise AssertionError("External network blocked offline")
        return original(current, address)

    def dns(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError("External DNS blocked offline")
        return original_dns(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", dns)


def test_unqualified_native_and_strict_auto_cannot_execute(tmp_path: Path) -> None:
    for policy, strict in (("native", False), ("auto", True)):
        with pytest.raises((TransportIntegrityError, ValueError)):
            wire_for(tmp_path, policy=policy, strict=strict)
    wire, _, _, _ = wire_for(tmp_path, policy="auto")
    assert wire.output_commitment.selection.mechanism == "text"
    assert wire.output_commitment.selection.native_support == "unknown"


def test_frozen_reconstruction_and_subset_lineage(tmp_path: Path) -> None:
    assert_frozen_reconstruction_and_subset_lineage(
        tmp_path, wire_for, prepare_production_request
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("payload", b"{}"),
        ("rendered_text", "changed"),
        ("model", "changed"),
        ("task_ids", ("changed",)),
        ("dependency_sha256", "f" * 64),
    ],
)
def test_current_prepared_objects_revalidate_without_content_leaks(
    tmp_path: Path, field: str, value: Any
) -> None:
    wire, _, _, _ = wire_for(tmp_path)
    with pytest.raises(ValueError) as exc:
        PreparedRequestV6.model_validate({**dict(wire), field: value})
    assert "seed grows" not in str(exc.value)
    assert "low 雪" not in str(exc.value)


def test_receipt_round_trip_duplicate_ingress_and_versions(tmp_path: Path) -> None:
    wire, _, _, _ = wire_for(tmp_path)
    receipt = wire.transport_commitment
    assert (
        TransportCommitmentV4.model_validate_json(canonical_bytes(receipt)) == receipt
    )
    for changed in (
        {"transport_commitment_version": 4.0},
        {"store": 0},
        {"commitment_sha256": "a" * 64},
        {"payload_sha256": "b" * 64},
    ):
        with pytest.raises(ValueError):
            TransportCommitmentV4.model_validate({**dict(receipt), **changed})
    raw = canonical_bytes(receipt)
    with pytest.raises(ValueError):
        TransportCommitmentV4.model_validate_json(
            b'{"transport_commitment_version":4,' + raw[1:]
        )
    changed = receipt.model_dump(mode="json", exclude={"commitment_sha256"})
    changed["payload_sha256"] = "b" * 64
    changed["commitment_sha256"] = semantic_digest(
        "gemini-transport-commitment-v4", changed
    )
    with pytest.raises(ValueError):
        PreparedRequestV6.model_validate(
            {
                **dict(wire),
                "transport_commitment": TransportCommitmentV4.model_validate_json(
                    canonical_bytes(changed)
                ),
            }
        )


def test_protected_templates_limits_and_mutation_guard(tmp_path: Path) -> None:
    assert_protected_templates_limits_and_mutation_guard(
        tmp_path, wire_for, prepare_production_request
    )


def test_scope_generation_and_parent_changes_fail_closed(tmp_path: Path) -> None:
    wire, spec, dep, context = wire_for(tmp_path)
    changed_context = replace(
        context, scope=context.scope.model_copy(update={"sdk_version": "2.3.1"})
    )
    with pytest.raises(TransportIntegrityError):
        production_context_digest(changed_context)
    changed = spec.model_copy(
        update={"generation": GenerationSpec(max_output_tokens=10)}
    )
    with pytest.raises(TransportIntegrityError):
        prepare_production_request(
            changed,
            dep,
            wire.transport_plan.identity,
            context,
            frozen=wire.transport_commitment,
        )
    with pytest.raises(TransportIntegrityError):
        prepare_production_request(
            spec,
            dep,
            physical_identity("another-run", dep.request.request_uid, "attempt-002"),
            context,
            parent=wire.transport_commitment,
        )
    with pytest.raises(TransportIntegrityError):
        prepare_production_request(
            spec,
            dep,
            wire.transport_plan.identity,
            context,
            parent=wire.transport_commitment,
        )
    with pytest.raises(TransportIntegrityError):
        prepare_production_request(
            spec,
            dep,
            physical_identity("run-001", "another-request", "attempt-002"),
            context,
        )


def test_pure_preparation_never_discovers_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, dep, _ = case(tmp_path)
    context = production_context(spec)
    original_getitem = type(os.environ).__getitem__

    def environment_getitem(environment: Any, key: Any) -> Any:
        if os.fsdecode(key).startswith(("ANTHROPIC_", "AWS_", "GOOGLE_", "GEMINI_")):
            raise AssertionError("Credential discovery forbidden during preparation")
        return original_getitem(environment, key)

    with monkeypatch.context() as restricted:
        restricted.setattr(type(os.environ), "__getitem__", environment_getitem)
        wire = prepare_production_request(
            spec,
            dep,
            physical_identity("run-001", dep.request.request_uid, "attempt-001"),
            context,
        )
    receipt = canonical_bytes(wire.transport_commitment)
    assert b"seed grows" not in receipt and "low 雪" not in receipt.decode()
    assert "seed grows" not in repr(wire)
    assert "low 雪" not in repr(wire.output_commitment)


def test_output_ingress_sanitizes_invalid_private_configuration(tmp_path: Path) -> None:
    spec, dep, _ = case(tmp_path)
    context = production_context(spec)
    changed = spec.model_copy(
        update={"private-canary-config-field": "private-canary-value"}
    )
    with pytest.raises(ValueError) as exc:
        build_output_commitment_v6(changed, dep.request, context)
    assert "private-canary" not in str(exc.value)


def _reviewed_profile(
    context: GeminiProductionContext, **changes: Any
) -> _QualifiedProfile:
    fields: dict[str, Any] = {
        "scope": context.scope.model_copy(
            update={"sdk_version": context.required_sdk_version}
        ),
        "service_scopes": (
            ServiceQualificationScope(
                account_scope="synthetic-account",
                tier="standard",
                features=(
                    "rubric_scores",
                    "rubric_grouped",
                    "assessment_presentation_v2",
                ),
            ),
        ),
        "mechanism": "gemini.generate_content.response_json_schema",
        "schema_dialect": "gemini.json-schema.v1",
        "qualification_date": date(2026, 11, 7),
        "source_commit": "a" * 40,
        "support_status": "supported",
        "request_acceptance": "accepted",
        "assessment_behavior": "verified",
        "native_schema_behavior": "verified",
        "supported_features": (
            "rubric_scores",
            "rubric_grouped",
            "assessment_presentation_v2",
        ),
        "documentation_sha256": "a" * 64,
        "offline_fixture_sha256": "b" * 64,
        "independent_live_sha256": "c" * 64,
        "provenance": tuple(
            EvidenceProvenance(
                kind=cast(Any, kind),
                source_sha256=digest * 64,
                recorded_on=date(2026, 11, 7),
            )
            for kind, digest in (
                ("documentation", "a"),
                ("offline_fixture", "b"),
                ("independent_live", "c"),
            )
        ),
    }
    return _QualifiedProfile.model_validate(fields | changes)


@pytest.mark.parametrize(
    "change",
    [
        {"translator_version": True},
        {"source_commit": "private-config-canary"},
        {"request_acceptance": "unknown"},
        {"assessment_behavior": "unknown"},
        {"native_schema_behavior": "unknown"},
        {"support_status": "unknown"},
        {"provenance": ()},
        {"unsupported_features": ("rubric_scores",)},
        {"supported_features": ("rubric_scores", "rubric_scores")},
        {"api_scope": "private-api-scope-canary"},
    ],
)
def test_reviewed_profiles_reject_incomplete_or_conflicting_qualification(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    context = production_context(case(tmp_path)[0])
    with pytest.raises(ValueError) as exc:
        _reviewed_profile(context, **change)
    assert "private-" not in str(exc.value)


def test_known_unsupported_auto_and_changed_registry_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm import gemini_registry

    spec, dep, _ = case(tmp_path, policy="auto")
    spec.strict_capabilities = True
    context = production_context(spec)
    unsupported = _reviewed_profile(
        context,
        support_status="unsupported",
        supported_features=(),
        unsupported_features=("rubric_scores",),
        native_schema_behavior="unsupported",
    )
    monkeypatch.setattr(gemini_registry, "_QUALIFIED_PROFILES", (unsupported,))
    output = build_output_commitment_v6(spec, dep.request, context)
    assert output.selection.mechanism == "text"
    assert output.selection.native_support == "unsupported"
    supported = _reviewed_profile(context)
    monkeypatch.setattr(gemini_registry, "_QUALIFIED_PROFILES", (supported,))
    output = build_output_commitment_v6(spec, dep.request, context)
    assert output.selection.mechanism != "text"
    wire = prepare_production_request(
        spec,
        dep,
        physical_identity("run-001", dep.request.request_uid, "attempt-001"),
        context,
    )
    monkeypatch.setattr(gemini_registry, "_QUALIFIED_PROFILES", ())
    with pytest.raises(TransportIntegrityError):
        prepare_production_request(
            spec,
            dep,
            wire.transport_plan.identity,
            context,
            frozen=wire.transport_commitment,
        )
    monkeypatch.setattr(gemini_registry, "_QUALIFIED_PROFILES", (supported, supported))
    with pytest.raises(TransportIntegrityError):
        production_context_digest(context)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_text", "private-schema-canary"),
        ("schema_sha256", "a" * 64),
        ("projection", None),
        ("sdk_config_fragment_text", "private-config-canary"),
        ("repetition", "canonical_neutral"),
    ],
)
def test_production_output_current_values_and_duplicate_keys_are_strict(
    tmp_path: Path, field: str, value: Any
) -> None:
    wire, _, _, _ = wire_for(tmp_path, policy="native", probe=True)
    output = wire.output_commitment
    with pytest.raises(ValueError) as exc:
        OutputCommitmentV6.model_validate({**dict(output), field: value})
    assert "private-" not in str(exc.value)
    with pytest.raises(ValueError):
        OutputCommitmentV6.model_validate_json(
            b'{"commitment_version":6,' + canonical_bytes(output)[1:]
        )


def test_probe_selection_does_not_claim_serving_model_support(tmp_path: Path) -> None:
    assert_probe_selection_does_not_claim_serving_model_support(
        tmp_path, wire_for, prepare_production_request
    )


@pytest.mark.parametrize(
    "changed",
    [
        {"api_version": "2023-06-01"},
        {"provider": "openai"},
        {"endpoint": "responses"},
        {"sdk_package": "openai"},
        {"model_scope": "unresolved"},
    ],
)
def test_foreign_or_unversioned_scope_never_reuses_production_identity(
    tmp_path: Path, changed: dict[str, Any]
) -> None:
    _, spec, _, context = wire_for(tmp_path)
    with pytest.raises(ValueError):
        forged = replace(context, scope=context.scope.model_copy(update=changed))
        production_context_digest(forged)
    assert production_context(spec) == context


_BATCH_HEADER = 'Fixture "text" \\ sample.\n'
_BATCH_RUBRIC = (
    _BATCH_HEADER + "{{ rubric }}\n{{ response }}\n{{ output_instructions }}"
)
_BATCH_PAIR = _BATCH_HEADER + (
    "{{ criterion }}\n{{ first_response }}\n{{ second_response }}\n{{ output_instructions }}"
)


def _batch_inputs(
    tmp_path: Path, *, native: bool = False
) -> tuple[
    RunSpecV3,
    PlannedRequest,
    Callable[[Literal["response", "pair"], str], ResponseItem | PairTask],
]:
    spec, dependency, items = case(
        tmp_path,
        pairwise=not native,
        policy="native" if native else "text",
        explanations=native,
        layout="scores_first" if native else "together",
        generation=(
            GenerationSpec(temperature=0, top_p=0.75, max_output_tokens=128)
            if native
            else None
        ),
    )
    spec = spec.model_copy(
        update={
            "execution": spec.execution.model_copy(update={"mode": "batch_native"}),
            "account_scope": None,
            "model": "synthetic-batch",
            "prompt": spec.prompt.model_copy(
                update={"preset": None, "file": tmp_path / "batch.j2"}
            ),
        }
    )
    pair = dependency.request.pair

    def lookup(
        kind: Literal["response", "pair"], identifier: str
    ) -> ResponseItem | PairTask:
        if kind == "pair":
            assert pair is not None and identifier == pair.pair_uid
            return pair
        return items[identifier]

    request = next(
        plan_record(
            spec,
            pair or items["001"],
            template_text=_BATCH_RUBRIC if native else _BATCH_PAIR,
        )
    )
    return spec, request, lookup


def _batch_rows(tmp_path: Path) -> bytes:
    spec, request, lookup = _batch_inputs(tmp_path, native=True)
    rubric = compile_row(
        spec,
        request,
        lookup,
        member_key="a" * 64,
        template=_BATCH_RUBRIC,
        native_fixture=True,
    )
    spec, request, lookup = _batch_inputs(tmp_path)
    pair = compile_row(spec, request, lookup, member_key="b" * 64, template=_BATCH_PAIR)
    # Treat the fixture as UTF-8 text so checkout newline conversion is harmless.
    expected = (
        (Path(__file__).with_name("fixtures") / "gemini_batch_requests.jsonl")
        .read_text(encoding="utf-8")
        .encode("utf-8")
    )
    assert rubric + pair == expected
    return rubric + pair


def test_batch_file_rows_keep_exact_jsonl(tmp_path: Path) -> None:
    _batch_rows(tmp_path)


def test_batch_auto_keeps_text(tmp_path: Path) -> None:
    spec, request, lookup = _batch_inputs(tmp_path)
    auto = spec.model_copy(
        update={"prompt": spec.prompt.model_copy(update={"structured_output": "auto"})}
    )
    assert compile_row(
        auto, request, lookup, member_key="b" * 64, template=_BATCH_PAIR
    ) == compile_row(spec, request, lookup, member_key="b" * 64, template=_BATCH_PAIR)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        pytest.param(
            {
                "provider": "vertex",
                "prompt": PromptSpecV3(structured_output="text", file=Path("batch.j2")),
            },
            "generateContent",
            id="vertex",
        ),
        pytest.param(
            {
                "endpoint": "decisions",
                "prompt": PromptSpecV3(structured_output="text", file=Path("batch.j2")),
            },
            "generateContent",
            id="decisions",
        ),
        pytest.param(
            {"execution": ExecutionSpec(mode="live", cache_policy="off")},
            "batch_native",
            id="mode",
        ),
        pytest.param(
            {"execution": ExecutionSpec(mode="batch_native", cache_policy="explicit")},
            "Unsupported Gemini Developer Batch cache policy",
            id="cache",
        ),
        pytest.param(
            {
                "execution": ExecutionSpec(
                    mode="batch_native", cache_policy="off", tier="default"
                )
            },
            "tier",
            id="tier",
        ),
        pytest.param({"account_scope": "synthetic"}, "account overrides", id="account"),
        pytest.param(
            {"generation": GenerationSpec(reasoning=ReasoningSpec(effort="low"))},
            "Gemini Batch reasoning requires native JSON Schema output",
            id="reasoning",
        ),
        pytest.param({"strict_capabilities": True}, "unverified", id="strict"),
        pytest.param(
            {
                "prompt": PromptSpecV3(
                    structured_output="native",
                    file=Path("batch.j2"),
                    native_mechanism="gemini.generate_content.response_json_schema",
                )
            },
            "available offline with",
            id="native",
        ),
    ],
)
def test_batch_file_rejects_unsupported_options(
    tmp_path: Path, changed: dict[str, object], message: str
) -> None:
    spec, request, _ = _batch_inputs(tmp_path)

    def deny_lookup(_kind: str, _identifier: str) -> ResponseItem:
        raise AssertionError("Invalid Batch options reached rendering")

    with pytest.raises(ValueError, match=message):
        compile_row(
            spec.model_copy(update=changed), request, deny_lookup, member_key="a" * 64
        )


def test_batch_file_rejects_invalid_key_and_fixture_mechanism(tmp_path: Path) -> None:
    spec, request, lookup = _batch_inputs(tmp_path, native=True)
    with pytest.raises(ValueError, match="sealed member key"):
        compile_row(spec, request, lookup, member_key='name"\n', native_fixture=True)
    prompt = spec.prompt.model_copy(
        update={"native_mechanism": "gemini.generate_content.response_schema"}
    )
    with pytest.raises(ValueError, match="JSON Schema mechanism"):
        compile_row(
            spec.model_copy(update={"prompt": prompt}),
            request,
            lookup,
            member_key="a" * 64,
            native_fixture=True,
        )


@pytest.mark.serial
def test_batch_file_through_locked_sdk(tmp_path: Path) -> None:
    from test_native_batch import batch_spec

    compiled_rows = _batch_rows(tmp_path)
    spec = batch_preparation_case(tmp_path / "sealed", pairwise=True).model_copy(
        update={"capture": "full"}
    )
    store = tmp_path / "store"
    status = native_batch.prepare_batch(spec, store=store, run_id="001")
    assert (status.batch.jobs, status.batch.accepted_jobs) == (1, 0)
    with preparation.open_prepared_run("001", store=store, spec=spec) as opened:
        assert isinstance(opened.manifest, ExecutableRunManifestV15)
        assert isinstance(opened.spec, RunSpecV3)
        assert opened.manifest.execution.cache_policy == "off"
        assert opened.spec.prompt.structured_output == "text"
        (shard,) = rows(
            opened.repository, "batch_preparations", "001", GeminiBatchShardV1
        )
        (member,) = members_for(opened, shard.shard_id)
        assert shard.context.model == "synthetic-batch"
        assert (shard.input.sha256, shard.input.byte_length) == (
            member.row_sha256,
            member.row_bytes,
        )
        sealed = opened.store.verify(shard.input)
        assert sealed is not None

    # Only the disposable V12 fixtures receive journal writes in the child.
    journal_spec = batch_spec(tmp_path / "journal-inputs", responses=1)
    accepted = tmp_path / "accepted-journal"
    ambiguous = tmp_path / "ambiguous-journal"
    for root in (accepted, ambiguous):
        journal = native_batch.prepare_batch(journal_spec, store=root, run_id="001")
        assert (
            journal.batch.jobs,
            journal.batch.accepted_jobs,
            journal.batch.missing_members,
        ) == (1, 0, 1)

    probe = Path(__file__).resolve().with_name("gemini_batch_sdk_probe.py")
    # The cold interpreter inherits only system launcher and locale settings.
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "LANG", "LC_ALL")
        if key in os.environ
    }
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(probe),
            str(sealed),
            shard.input.sha256,
            member.member_key,
            str(accepted),
            str(ambiguous),
        ],
        input=compiled_rows,
        capture_output=True,
        cwd=tmp_path,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert result.stdout == b""
    assert native_batch.get_batch_status("001", store=store).batch == status.batch

    from httpx2 import Response

    assert get_type_hints(read_body)["response"] is Response
    _check_batch_receipt_authority(tmp_path / "authority", probe, env)


def _authority_snapshot(root: Path) -> dict[str, bytes | None]:
    # Keep directory entries and every file, including WAL and SHM sidecars.
    return {
        path.relative_to(root).as_posix(): None if path.is_dir() else path.read_bytes()
        for path in root.rglob("*")
    }


@pytest.mark.serial
def test_batch_named_media_through_locked_sdk(tmp_path: Path) -> None:
    probe = Path(__file__).resolve().with_name("gemini_batch_sdk_probe.py")
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "LANG", "LC_ALL")
        if key in os.environ
    }
    _check_batch_receipt_authority(tmp_path / "authority", probe, env, named_media=True)


def _check_batch_receipt_authority(
    directory: Path, probe: Path, env: dict[str, str], *, named_media: bool = False
) -> None:
    from test_batch_compatibility import _edit_v12_row
    from test_native_batch import batch_spec

    from judgmentllm.execution.native_batch import BatchSession
    from judgmentllm.persistence.native_batch import latest, read_reference

    directory.mkdir()
    child_env = env | {key: str(directory) for key in ("TEMP", "TMP", "TMPDIR")}

    def child(
        mode: Literal[
            "authority-produce", "authority-read", "authority-repair", "authority-media"
        ],
        fixture: AuthorityFixture,
        diagnostic: str | None = None,
    ) -> list[AuthorityEvent]:
        before = authority_events(fixture)
        config = directory / "fixture.json"
        config.write_bytes(canonical_bytes(fixture))
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(probe), mode, str(config)],
            capture_output=True,
            cwd=directory,
            env=child_env,
            timeout=30,
            check=False,
        )
        assert result.returncode == (0 if diagnostic is None else 2), (
            result.stderr.decode("utf-8", errors="replace")
        )
        assert result.stdout == b""
        assert result.stderr.decode("utf-8").splitlines() == (
            [] if diagnostic is None else [diagnostic]
        )
        after = authority_events(fixture)
        assert after[: len(before)] == before
        return after[len(before) :]

    def selected_store(
        root: Path, run_id: str, model: type[BatchShardV1]
    ) -> tuple[AuthorityStore, BatchShardV1]:
        with ReadOnlyRepository(root, preserve_files=True) as inspection:
            (shard,) = rows(inspection, "batch_preparations", run_id, model)
            return {
                "root": str(root),
                "run_id": run_id,
                "shard_id": shard.shard_id,
                "manifest_sha256": inspection.get_manifest(run_id).artifact.sha256,
            }, shard

    def prepare_seal(run_id: str) -> tuple[AuthorityStore, GeminiBatchShardV1]:
        root = directory / ("v15-" + run_id)
        spec = batch_preparation_case(directory / ("inputs-" + run_id))
        native_batch.prepare_batch(spec, store=root, run_id=run_id)
        seal, shard = selected_store(root, run_id, GeminiBatchShardV1)
        assert isinstance(shard, GeminiBatchShardV1)
        assert shard.member_count == 2 and shard.context.model == "synthetic-batch"
        return seal, shard

    journal_spec = batch_spec(directory / "mock", responses=1)

    def produce(
        name: str,
        seal: AuthorityStore,
        *,
        model: str = "models/synthetic-batch",
        lost: bool = False,
    ) -> AuthorityReadFixture:
        root = directory / name
        native_batch.prepare_batch(journal_spec, store=root, run_id=name)
        journal, _ = selected_store(root, name, BatchShardV1)
        fixture: AuthorityFixture = {
            "journal": journal,
            "seal": seal,
            "producer": name,
            "ledger": str(directory / (name + ".jsonl")),
            "create_model": model,
            "lose_create_ack": lost,
        }
        child("authority-produce", fixture)
        with ReadOnlyRepository(root, preserve_files=True) as inspection:
            assert inspection.get_owner(name) is None
            upload, create = inspection.connection.execute(
                "SELECT kind,instance_id FROM batch_operations WHERE run_id=? "
                "AND shard_id=? AND sequence=1 ORDER BY rowid",
                (name, journal["shard_id"]),
            ).fetchall()
            assert (upload["kind"], create["kind"]) == ("upload", "create")
            current = inspection.get_submission(name, create["instance_id"])
            assert (current.state, current.certainty, current.remote_id) == (
                "submitting",
                "unknown",
                None,
            )
            assert (
                latest(
                    inspection,
                    name,
                    "operation",
                    create["instance_id"],
                    BatchOperationReceiptV1,
                )
                is None
            )
        return {
            **fixture,
            "upload_instance": upload["instance_id"],
            "create_instance": create["instance_id"],
        }

    def read(
        fixture: AuthorityReadFixture,
        *,
        job_name: str | None = None,
        diagnostic: str | None = None,
    ) -> None:
        roots = [Path(fixture[part]["root"]) for part in ("journal", "seal")]
        before = [_authority_snapshot(root) for root in roots]
        events = child("authority-read", fixture, diagnostic)
        assert [_authority_snapshot(root) for root in roots] == before
        if diagnostic is not None:
            assert events == []
            return
        assert job_name is not None
        (forward,) = events
        assert forward["event"] == "forward" and forward["phase"] == "read"
        assert forward["instance_id"] == fixture["create_instance"]
        assert (forward["method"], forward["url"], forward["body_length"]) == (
            "GET",
            "https://gemini-batch.invalid/v1beta/" + job_name,
            0,
        )
        assert forward["body_sha256"] == bytes_digest(b"")

    seal, shard = prepare_seal("001")
    if named_media:
        fixture = produce("named-media", seal)
        roots = [Path(fixture[part]["root"]) for part in ("journal", "seal")]
        before = [_authority_snapshot(root) for root in roots]
        events = child("authority-media", fixture)
        assert events == []
        assert [_authority_snapshot(root) for root in roots] == before
        return

    donor_seal, donor_shard = prepare_seal("002")
    original = produce("original", seal)
    donor = produce("donor", donor_seal)
    wrong_model = produce("wrong-model", seal, model="models/synthetic-other")
    lost = produce("lost", seal, lost=True)

    def acknowledgments(fixture: AuthorityReadFixture, payload: str) -> tuple[str, str]:
        events = authority_events(fixture)
        start, finalize, create = [
            event
            for event in events
            if event["event"] == "forward" and event["phase"] == "produce"
        ]
        assert [
            (event["method"], event["url"]) for event in (start, finalize, create)
        ] == [
            ("POST", "https://gemini-batch.invalid/upload/v1beta/files"),
            ("POST", "https://gemini-batch.invalid/upload-fixture"),
            (
                "POST",
                "https://gemini-batch.invalid/v1beta/"
                + fixture["create_model"]
                + ":batchGenerateContent",
            ),
        ]
        assert finalize["body_sha256"] == payload
        names = [
            (event["instance_id"], event["name"])
            for event in events
            if event["event"] == "ack"
        ]
        (upload_instance, file_name), (create_instance, job_name) = names
        assert (upload_instance, create_instance) == (
            fixture["upload_instance"],
            fixture["create_instance"],
        )
        return file_name, job_name

    assert shard.input.sha256 != donor_shard.input.sha256
    assert original["create_model"] == donor["create_model"]
    original_file, original_job = acknowledgments(original, shard.input.sha256)
    donor_file, donor_job = acknowledgments(donor, donor_shard.input.sha256)
    assert original_file != donor_file and original_job != donor_job
    read(original, job_name=original_job)
    read(donor, job_name=donor_job)
    read(
        {**donor, "seal": seal},
        diagnostic="Gemini Batch upload differs from the V15 shard",
    )
    acknowledgments(wrong_model, shard.input.sha256)
    read(
        wrong_model,
        diagnostic="Gemini Batch create URL model differs from the V15 seal",
    )

    corrupt = directory / "crosswalk"
    copytree(seal["root"], corrupt)
    crosswalk = (
        "SELECT position,attempt_id FROM batch_members WHERE run_id=? "
        "AND batch_uid=? ORDER BY position"
    )
    binding = (seal["run_id"], shard.shard_id)
    with Repository(corrupt) as writer:
        first, second = [
            tuple(row) for row in writer.connection.execute(crosswalk, binding)
        ]
        assert (first[0], second[0]) == (0, 1)
        _edit_v12_row(
            writer,
            "batch_members_no_update",
            "UPDATE batch_members SET position=2 WHERE run_id=? AND batch_uid=? AND position=1",
            binding,
        )
        assert [
            tuple(row) for row in writer.connection.execute(crosswalk, binding)
        ] == [first, (2, second[1])]
        assert writer.connection.execute("PRAGMA foreign_key_check").fetchall() == []
    with ReadOnlyRepository(corrupt, preserve_files=True) as inspection:
        artifact = ArtifactStore(inspection.run_directory(seal["run_id"]), create=False)
        assert bytes_digest(artifact.read(shard.input)) == shard.input.sha256
    assert {
        path: data
        for path, data in _authority_snapshot(corrupt).items()
        if not path.startswith("registry.sqlite3")
    } == {
        path: data
        for path, data in _authority_snapshot(Path(seal["root"])).items()
        if not path.startswith("registry.sqlite3")
    }
    read(
        {**original, "seal": {**seal, "root": str(corrupt)}},
        diagnostic="Gemini Batch shard crosswalk differs from its members",
    )

    repaired = directory / "repaired"
    copytree(original["journal"]["root"], repaired)
    repaired_fixture: AuthorityReadFixture = {
        **original,
        "journal": {**original["journal"], "root": str(repaired)},
    }
    assert child("authority-repair", repaired_fixture) == []
    run_id, instance = original["journal"]["run_id"], original["create_instance"]
    reference = BatchSession.receipt_reference(instance)

    def repaired_evidence() -> tuple[Path, BatchOperationReceiptV1, bytes]:
        with ReadOnlyRepository(repaired, preserve_files=True) as inspection:
            assert inspection.get_owner(run_id) is None
            submission = inspection.get_submission(run_id, instance)
            assert (submission.state, submission.certainty, submission.remote_id) == (
                "acknowledged",
                "accepted",
                original_job,
            )
            fact = latest(
                inspection,
                run_id,
                "operation",
                instance,
                BatchOperationReceiptV1,
                require_retained=True,
            )
            assert fact is not None and fact.outcome == "accepted"
            assert fact.remote_id == original_job
            store = ArtifactStore(inspection.run_directory(run_id), create=False)
            identity = inspection.get_artifact(
                run_id, bytes_digest(canonical_bytes(fact))
            )
            return store.reference_path(reference), fact, store.read(identity)

    retained = repaired_evidence()
    named, fact, raw = retained
    assert named.read_bytes() == raw == canonical_bytes(fact)
    read(repaired_fixture, job_name=original_job)

    conflicting = directory / "shard-remote-id"
    copytree(repaired, conflicting)
    with Repository(conflicting) as writer:
        changes = writer.connection.total_changes
        writer.connection.execute(
            "UPDATE batches SET remote_id=? WHERE run_id=? AND batch_uid=? AND remote_id=?",
            (donor_job, run_id, original["journal"]["shard_id"], original_job),
        )
        assert writer.connection.total_changes == changes + 1
    read(
        {
            **repaired_fixture,
            "journal": {**repaired_fixture["journal"], "root": str(conflicting)},
        },
        diagnostic="Gemini Batch shard remote ID differs from its create projection",
    )

    without_reference = _authority_snapshot(repaired)
    assert without_reference.pop(named.relative_to(repaired).as_posix()) == raw
    named.unlink()
    assert repaired_evidence() == retained
    assert _authority_snapshot(repaired) == without_reference
    missing = "Named Gemini Batch create receipt is missing"
    read(repaired_fixture, diagnostic=missing)

    with ReadOnlyRepository(lost["journal"]["root"], preserve_files=True) as inspection:
        assert (
            read_reference(
                inspection,
                lost["journal"]["run_id"],
                BatchSession.receipt_reference(lost["create_instance"]),
                BatchOperationReceiptV1,
            )
            is None
        )
    read(lost, diagnostic=missing)
    for fixture, expected_reads in (
        (original, 2),
        (donor, 1),
        (wrong_model, 0),
        (lost, 0),
    ):
        forwards = [
            event for event in authority_events(fixture) if event["event"] == "forward"
        ]
        assert [(event["phase"], event["method"]) for event in forwards] == [
            ("produce", "POST")
        ] * 3 + [("read", "GET")] * expected_reads


_WIRE_JOB = "batches/Synthetic_Job"
_WIRE_FILE = "files/Synthetic_File_" + "X" * 41
_WIRE_MODEL = "models/synthetic-batch"


def test_batch_wire_job_keeps_independent_raw_fields() -> None:
    def project(**fields: object) -> JobWire:
        return project_job(
            json.dumps({"name": _WIRE_JOB, **fields}).encode("utf-8"),
            expected_name=_WIRE_JOB,
            expected_model=_WIRE_MODEL,
            expected_input=_WIRE_FILE,
        )

    assert project() == JobWire(_WIRE_JOB)
    assert project(done=False, metadata={"state": "BATCH_STATE_RUNNING"}) == JobWire(
        _WIRE_JOB, done=False, state="BATCH_STATE_RUNNING"
    )
    assert project(
        response={"responsesFile": "ignored"},
        metadata={
            "model": _WIRE_MODEL,
            "inputConfig": {"fileName": _WIRE_FILE},
            "output": {"responsesFile": "files/Other_Output"},
            "batchStats": {"requestCount": "0", "failedRequestCount": None},
            "state": "BATCH_STATE_SUCCEEDED",
        },
    ) == JobWire(
        _WIRE_JOB,
        model=_WIRE_MODEL,
        input_file=_WIRE_FILE,
        output_file="files/Other_Output",
        state="BATCH_STATE_SUCCEEDED",
        outcome="response",
        request_count=0,
    )
    assert project(response={"responsesFile": _WIRE_FILE}).output_file is None


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"name": "batches/synthetic_job"}, id="wrong-job"),
        pytest.param({"done": None}, id="null-done"),
        pytest.param({"done": 0}, id="nonboolean-done"),
        pytest.param({"metadata": None}, id="null-metadata"),
        pytest.param({"metadata": {"state": "batch_state_running"}}, id="state-case"),
        pytest.param(
            {"metadata": {"state": "JOB_STATE_RUNNING"}}, id="projected-state"
        ),
        pytest.param({"metadata": {"model": "models/other"}}, id="wrong-model"),
        pytest.param(
            {"metadata": {"inputConfig": {"fileName": "files/Other"}}}, id="wrong-input"
        ),
        pytest.param(
            {"metadata": {"inputConfig": {"requests": {}}}}, id="inline-input"
        ),
        pytest.param(
            {"metadata": {"output": {"inlinedResponses": {}}}}, id="inline-output"
        ),
        pytest.param(
            {"metadata": {"output": {"responsesFile": "files/safe%2Fother"}}},
            id="unsafe-output",
        ),
        pytest.param(
            {"metadata": {"batchStats": {"requestCount": 0}}}, id="numeric-count"
        ),
        pytest.param(
            {"metadata": {"batchStats": {"requestCount": "9223372036854775808"}}},
            id="count-overflow",
        ),
        pytest.param({"response": {}, "error": {}}, id="two-outcomes"),
        pytest.param({"done": False, "error": {}}, id="unfinished-outcome"),
        pytest.param({"error": None}, id="null-outcome"),
    ],
)
def test_batch_wire_job_rejects_invalid_fields(fields: dict[str, object]) -> None:
    with pytest.raises(BatchWireError, match="^Invalid Gemini Batch wire metadata$"):
        project_job(
            json.dumps({"name": _WIRE_JOB, **fields}).encode("utf-8"),
            expected_name=_WIRE_JOB,
            expected_model=_WIRE_MODEL,
            expected_input=_WIRE_FILE,
        )


def test_batch_wire_file_uses_only_applicable_upload_digest() -> None:
    expected = bytes(32)
    cases: tuple[tuple[str | None, bytes | None, Literal[True] | None], ...] = (
        (None, None, None),
        ("SOURCE_UNSPECIFIED", expected, None),
        ("GENERATED", expected, None),
        ("UPLOADED", None, None),
        ("UPLOADED", expected, True),
    )
    for source, digest, matches in cases:
        fields: dict[str, object] = {
            "name": _WIRE_FILE,
            "sizeBytes": "0",
            "state": {"ignored": "synthetic"},
            "downloadUri": None,
            "sha256Hash": b64encode(expected).decode("ascii")
            if matches
            else {"ignored": True},
        }
        if source is not None:
            fields["source"] = source
        assert project_file(
            json.dumps(fields).encode("utf-8"),
            expected_name=_WIRE_FILE,
            expected_source="GENERATED" if source == "GENERATED" else "UPLOADED",
            expected_sha256=digest,
        ) == FileWire(_WIRE_FILE, source, 0, matches)

    assert project_file(
        json.dumps({"name": _WIRE_FILE, "source": "UPLOADED"}).encode("utf-8"),
        expected_name=_WIRE_FILE,
        expected_source="UPLOADED",
        expected_sha256=expected,
    ) == FileWire(_WIRE_FILE, "UPLOADED")

    upload = b'{"key":"sample"}\n'
    hex_digest = bytes_digest(upload)
    expected_digest = bytes.fromhex(hex_digest)
    receipt = (
        "ZDhiNGQ0NGQ5ZTcxNmU5NTJkNjcwMzNlYzk5YWM4MGNjMTIwMmUwYzQ0NzgwNjAx"
        "ODk5M2MxMjg1NDg2ZmNjNQ=="
    )

    def project_upload(digest_receipt: str) -> FileWire:
        return project_file(
            json.dumps(
                {
                    "name": _WIRE_FILE,
                    "source": "UPLOADED",
                    "sizeBytes": "17",
                    "sha256Hash": digest_receipt,
                }
            ).encode("utf-8"),
            expected_name=_WIRE_FILE,
            expected_source="UPLOADED",
            expected_sha256=expected_digest,
        )

    assert project_upload(receipt) == FileWire(_WIRE_FILE, "UPLOADED", 17, True)
    for invalid in (
        receipt[:-4] + "NR==",  # Same decoded hex with noncanonical pad bits.
        b64encode(hex_digest.upper().encode("ascii")).decode("ascii"),
        b64encode(b"g" * 64).decode("ascii"),
        b64encode(bytes_digest(upload[:-1]).encode("ascii")).decode("ascii"),
    ):
        with pytest.raises(
            BatchWireError, match="^Invalid Gemini Batch wire metadata$"
        ):
            project_upload(invalid)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"name": "files/synthetic_other"}, id="wrong-file"),
        pytest.param({"name": "files/../other"}, id="path-segment"),
        pytest.param({"name": "files/" + "x" * 161}, id="name-bound"),
        pytest.param({"source": "GENERATED"}, id="wrong-role"),
        pytest.param({"source": None}, id="null-role"),
        pytest.param({"sizeBytes": 0}, id="numeric-size"),
        pytest.param({"sizeBytes": "00"}, id="noncanonical-size"),
        pytest.param({"sha256Hash": None}, id="null-upload-digest"),
        pytest.param({"sha256Hash": "malformed"}, id="bad-upload-digest"),
        pytest.param(
            {"sha256Hash": b64encode(b"X" * 32).decode("ascii")},
            id="different-upload-digest",
        ),
    ],
)
def test_batch_wire_file_rejects_invalid_fields(fields: dict[str, object]) -> None:
    with pytest.raises(BatchWireError, match="^Invalid Gemini Batch wire metadata$"):
        project_file(
            json.dumps({"name": _WIRE_FILE, "source": "UPLOADED", **fields}).encode(
                "utf-8"
            ),
            expected_name=_WIRE_FILE,
            expected_source="UPLOADED",
            expected_sha256=bytes(32),
        )


def test_batch_wire_file_rejects_duplicate_and_oversize_metadata() -> None:
    def project(raw: bytes) -> FileWire:
        return project_file(raw, expected_name=_WIRE_FILE, expected_source="UPLOADED")

    name = json.dumps(_WIRE_FILE).encode("ascii")
    metadata = b'{"name":' + name + b"}"
    assert project(metadata) == FileWire(_WIRE_FILE)
    with pytest.raises(BatchWireError, match="^Invalid Gemini Batch wire metadata$"):
        project(cast(bytes, metadata.decode("ascii")))
    with pytest.raises(BatchWireError, match="^Invalid Gemini Batch wire metadata$"):
        project(b'{"name":' + name + b',"name":' + name + b"}")

    at_cap = metadata.ljust(1_048_576, b" ")
    assert project(at_cap) == FileWire(_WIRE_FILE)
    with pytest.raises(
        BatchWireError, match="^Gemini Batch metadata exceeds the byte limit$"
    ):
        project(at_cap + b" ")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "headers"),
    [
        pytest.param(
            302, [("location", "https://synthetic.invalid/redirect")], id="redirect"
        ),
        pytest.param(206, [], id="partial"),
        pytest.param(200, [("content-range", "bytes 0-0/1")], id="range"),
        pytest.param(200, [("content-encoding", "gzip")], id="compression"),
        pytest.param(
            200,
            [("content-length", "1"), ("transfer-encoding", "chunked")],
            id="ambiguous-framing",
        ),
        pytest.param(
            200,
            [("content-length", "1"), ("content-length", "1")],
            id="duplicate-length",
        ),
        pytest.param(200, [("content-length", "-1")], id="negative-length"),
        pytest.param(
            200, [("content-length", str(CONTROL_LIMIT + 1))], id="oversized-length"
        ),
    ],
)
async def test_batch_wire_read_rejects_framing_before_advancing(
    status: int, headers: list[tuple[str, str]]
) -> None:
    response, trace = streamed_fixture((b"x",), status=status, headers=headers)
    with pytest.raises(BatchWireError):
        await read_body(response, deadline=asyncio.get_running_loop().time() + 5)
    assert trace == StreamTrace(response_closed=True)


@pytest.mark.asyncio
async def test_batch_wire_read_accepts_exact_byte_cap_at_eof() -> None:
    data = b"x" * CONTROL_LIMIT
    response, trace = streamed_fixture(
        (data,), headers=[("content-length", str(len(data)))]
    )
    assert (
        await read_body(response, deadline=asyncio.get_running_loop().time() + 5)
        == data
    )
    assert trace == StreamTrace(2, True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "length", "message", "advances"),
    [
        pytest.param(
            (b"x" * CONTROL_LIMIT, b"z"), None, "admitted length", 2, id="cap-plus-one"
        ),
        pytest.param((b"x", b"z"), "1", "admitted length", 2, id="declared-overrun"),
        pytest.param((b"x",), "2", "ended before", 2, id="declared-underrun"),
        pytest.param(
            (cast(bytes, bytearray(b"x")),),
            None,
            "response chunk",
            1,
            id="nonbytes-chunk",
        ),
    ],
)
async def test_batch_wire_read_rejects_invalid_chunks_or_length(
    chunks: tuple[bytes, ...],
    length: str | None,
    message: str,
    advances: int,
) -> None:
    response, trace = streamed_fixture(
        chunks, headers=[] if length is None else [("content-length", length)]
    )
    with pytest.raises(BatchWireError, match=message):
        await read_body(response, deadline=asyncio.get_running_loop().time() + 5)
    assert trace == StreamTrace(advances, True, True)


@pytest.mark.asyncio
async def test_batch_wire_read_charges_empty_chunks_and_eof() -> None:
    deadline = asyncio.get_running_loop().time() + 5
    response, trace = streamed_fixture((b"",) * (MAX_READS - 1))
    assert await read_body(response, deadline=deadline) == b""
    assert trace == StreamTrace(MAX_READS, True, True)

    response, trace = streamed_fixture((b"",) * MAX_READS)
    with pytest.raises(BatchWireError, match="read limit"):
        await read_body(response, deadline=deadline)
    assert trace == StreamTrace(MAX_READS, True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("stall_at", ["read", "iterator", "response"])
async def test_batch_wire_read_awaits_deadline_bound_cleanup(
    stall_at: Literal["read", "iterator", "response"],
) -> None:
    chunk = b"xx" if stall_at == "iterator" else b"x"
    response, trace = streamed_fixture((chunk,), stall_at=(stall_at,))
    deadline = asyncio.get_running_loop().time() + (0.1 if stall_at == "read" else 5)
    message = "read timed out" if stall_at == "read" else "cleanup timed out"
    with pytest.raises(BatchWireError, match=message):
        await read_body(response, deadline=deadline, byte_limit=1)
    assert trace.iterator_closed and trace.response_closed


@pytest.mark.asyncio
async def test_batch_wire_read_timeout_reaches_blocking_teardown() -> None:
    response, trace = streamed_fixture((b"x",), stall_at=("read", "iterator"))
    pending = asyncio.all_tasks()
    async with asyncio.timeout(3) as outer:
        with pytest.raises(BatchWireError, match="cleanup timed out"):
            await read_body(response, deadline=asyncio.get_running_loop().time() + 0.1)
    assert not outer.expired()
    assert trace == StreamTrace(1, True, True, read_cancelled=True)
    assert response.is_closed
    assert not (asyncio.all_tasks() - pending)


@pytest.mark.asyncio
async def test_batch_wire_read_closes_self_iterator_once() -> None:
    from httpx2 import AsyncByteStream, Response

    class SelfIterator(AsyncByteStream, CancellationSafeStream):
        sent = False
        closes = 0

        def __aiter__(self) -> SelfIterator:
            return self

        async def __anext__(self) -> bytes:
            if self.sent:
                raise StopAsyncIteration
            self.sent = True
            return b"x"

        async def aclose(self) -> None:
            self.closes += 1
            assert self.closes == 1

    stream = SelfIterator()
    response = Response(200, headers={"content-length": "1"}, stream=stream)
    assert (
        await read_body(response, deadline=asyncio.get_running_loop().time() + 5)
        == b"x"
    )
    assert response.is_closed and stream.closes == 1


@pytest.mark.asyncio
async def test_batch_wire_read_requires_cancellation_safe_stream() -> None:
    from httpx2 import AsyncByteStream, Response

    class UnmarkedStream(AsyncByteStream):
        advanced = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            self.advanced = True
            yield b"x"

    stream = UnmarkedStream()
    response = Response(200, stream=stream)
    with pytest.raises(BatchWireError, match="response admission"):
        await read_body(response, deadline=asyncio.get_running_loop().time() + 5)
    assert not stream.advanced and not response.is_closed
    await response.aclose()


@pytest.mark.parametrize(
    "fault",
    [
        "advance-error",
        "iterator-close-error",
        "expired-before-advance",
        "already-consumed",
        "late-eof",
    ],
)
def test_batch_wire_read_failure_preserves_ownership(
    fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traceback import format_exception

    from httpx2 import AsyncByteStream, Response

    expected_message, expected_advances = {
        "advance-error": ("Gemini Batch response read failed", 1),
        "iterator-close-error": ("Gemini Batch response cleanup failed", 2),
        "expired-before-advance": ("Gemini Batch response read timed out", 0),
        "already-consumed": ("Invalid Gemini Batch response admission", 1),
        "late-eof": ("Gemini Batch response read timed out", 2),
    }[fault]
    advance_detail = "synthetic private advance detail"
    close_detail = "synthetic private close detail"
    advances = iterator_closes = stream_closes = 0

    class ChunkIterator:
        def __aiter__(self) -> ChunkIterator:
            return self

        async def __anext__(self) -> bytes:
            nonlocal advances
            advances += 1
            if fault == "advance-error":
                raise OSError(advance_detail)
            if advances == 1:
                return b"x"
            raise StopAsyncIteration

        async def aclose(self) -> None:
            nonlocal iterator_closes
            iterator_closes += 1
            if fault == "iterator-close-error":
                raise OSError(close_detail)

    class Stream(AsyncByteStream, CancellationSafeStream):
        def __aiter__(self) -> ChunkIterator:
            return ChunkIterator()

        async def aclose(self) -> None:
            nonlocal stream_closes
            stream_closes += 1

    async def probe() -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (-1 if fault == "expired-before-advance" else 5)
        response = Response(200, headers={"content-length": "1"}, stream=Stream())
        raw = response.aiter_raw() if fault == "already-consumed" else None
        pending = asyncio.all_tasks()
        async with asyncio.timeout(3) as outer:
            try:
                if raw is not None:
                    assert await anext(raw) == b"x"
                    assert response.is_stream_consumed and not response.is_closed
                    assert (advances, stream_closes) == (1, 0)
                with monkeypatch.context() as clock:
                    if fault == "late-eof":
                        # The final advance returns EOF before the timer can run.
                        real_time = loop.time
                        clock.setattr(
                            loop,
                            "time",
                            lambda: deadline if advances >= 2 else real_time(),
                        )
                    with pytest.raises(BatchWireError) as denied:
                        await read_body(response, deadline=deadline)
                assert str(denied.value) == expected_message
                if fault in {"advance-error", "iterator-close-error"}:
                    formatted = "".join(format_exception(denied.value, chain=True))
                    assert advance_detail not in formatted
                    assert close_detail not in formatted
                assert response.is_closed and stream_closes == 1
                assert iterator_closes == (0 if raw is not None else 1)
            finally:
                if raw is not None:
                    await raw.aclose()
        assert not outer.expired()
        assert (advances, stream_closes) == (expected_advances, 1)
        assert not asyncio.all_tasks() - pending

    asyncio.run(probe())


_NAMED_RESULT_FILE = "files/Synthetic_Results"
_NAMED_RESULT_BYTES = b"opaque synthetic result\n"
_NAMED_REQUEST_COUNT = 2
_NAMED_FETCHES = (
    (_WIRE_JOB, None),
    (_NAMED_RESULT_FILE, None),
    (_NAMED_RESULT_FILE, len(_NAMED_RESULT_BYTES)),
    (_NAMED_RESULT_FILE, None),
    (_WIRE_JOB, None),
)
_RESPONSE_CLOSED = ("response-close", "response-closed")
_BODY_READ = ("data", "eof", "iterator-close", "iterator-closed", *_RESPONSE_CLOSED)


def _named_job_body(
    *,
    done: bool = True,
    output: str = _NAMED_RESULT_FILE,
    response_file: str | None = None,
) -> bytes:
    metadata: dict[str, object] = {
        "model": _WIRE_MODEL,
        "inputConfig": {"fileName": _WIRE_FILE},
        "state": "BATCH_STATE_SUCCEEDED" if done else "BATCH_STATE_RUNNING",
        "batchStats": {"requestCount": str(_NAMED_REQUEST_COUNT)},
    }
    job: dict[str, object] = {"name": _WIRE_JOB, "done": done, "metadata": metadata}
    if done:
        metadata["output"] = {"responsesFile": output}
        job["response"] = {
            "responsesFile": output if response_file is None else response_file
        }
    return json.dumps(job).encode("utf-8")


def _named_file_body(size: int | None = len(_NAMED_RESULT_BYTES)) -> bytes:
    metadata = {"name": _NAMED_RESULT_FILE, "source": "GENERATED"}
    if size is not None:
        metadata["sizeBytes"] = str(size)
    return json.dumps(metadata).encode("utf-8")


def _named_wire_replies(media: Response) -> list[Response]:
    job, file = _named_job_body(), _named_file_body()
    return [
        streamed_fixture((job,))[0],
        streamed_fixture((file,))[0],
        media,
        streamed_fixture((file,))[0],
        streamed_fixture((job,))[0],
    ]


async def _read_named_wire(
    replies: list[Response],
    events: list[str | tuple[str, int | None]],
    *,
    deadline: float,
    after_read: Callable[[Response, bytes], None] | None = None,
) -> bytes:
    script = zip(_NAMED_FETCHES, replies, strict=True)

    async def fetch(name: str, size: int | None) -> bytes:
        events.append((name, size))
        expected, response = next(script)
        assert (name, size) == expected
        body = await read_body(
            response,
            deadline=deadline,
            byte_limit=CONTROL_LIMIT if size is None else MEDIA_LIMIT,
            expected_size=size,
            deadline_owned_by_caller=True,
        )
        if after_read is not None:
            after_read(response, body)
        return body

    return await _gemini_batch_wire.read_named_result(
        fetch,
        job_name=_WIRE_JOB,
        model=_WIRE_MODEL,
        input_file=_WIRE_FILE,
        request_count=_NAMED_REQUEST_COUNT,
        deadline=deadline,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "exact-eof",
        "nonterminal-job",
        "conflicting-job-output",
        "missing-file-size",
        "content-length-conflict",
        "file-confirmation-changed",
        "job-confirmation-changed",
    ],
)
async def test_batch_wire_named_result_binding(case: str) -> None:
    events: list[str | tuple[str, int | None]] = []
    changed_size = len(_NAMED_RESULT_BYTES) + 1
    other_output = "files/Synthetic_Other_Results"
    length_conflict = case == "content-length-conflict"
    media, trace = streamed_fixture(
        (_NAMED_RESULT_BYTES,),
        headers=[("content-length", str(changed_size))] if length_conflict else [],
        observe_event=events.append,
    )
    assert ("content-length" in media.headers) == length_conflict
    replies = _named_wire_replies(media)
    count, diagnostic = 5, None
    if case == "nonterminal-job":
        replies[0] = streamed_fixture((_named_job_body(done=False),))[0]
        count, diagnostic = 1, "Gemini Batch job does not bind the result File"
    elif case == "conflicting-job-output":
        replies[0] = streamed_fixture((_named_job_body(response_file=other_output),))[0]
        count, diagnostic = 1, "Gemini Batch job has conflicting result Files"
    elif case == "missing-file-size":
        replies[1] = streamed_fixture((_named_file_body(None),))[0]
        count, diagnostic = 2, "Invalid Gemini Batch generated File binding"
    elif length_conflict:
        count, diagnostic = 3, "Gemini Batch Content-Length differs from File size"
    elif case == "file-confirmation-changed":
        replies[3] = streamed_fixture((_named_file_body(changed_size),))[0]
        count, diagnostic = 4, "Gemini Batch result File binding changed"
    elif case == "job-confirmation-changed":
        replies[4] = streamed_fixture((_named_job_body(output=other_output),))[0]
        diagnostic = "Gemini Batch job binding changed"

    read = _read_named_wire(
        replies, events, deadline=asyncio.get_running_loop().time() + 5
    )
    if diagnostic is None:
        assert await read == _NAMED_RESULT_BYTES
    else:
        with pytest.raises(BatchWireError) as denied:
            await read
        assert str(denied.value) == diagnostic

    stream_events: tuple[str, ...] = ()
    if length_conflict:
        stream_events = _RESPONSE_CLOSED
        assert trace == StreamTrace(response_closed=True)
    elif count >= 3:
        stream_events = _BODY_READ
        assert trace == StreamTrace(2, True, True)
    assert events == [
        *_NAMED_FETCHES[: min(count, 3)],
        *stream_events,
        *_NAMED_FETCHES[3:count],
    ]
    assert [response.is_closed for response in replies] == [
        index < count for index in range(5)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["nonfinite", "expired-before-fetch", "late-fetch-return", "late-final-projection"],
)
async def test_batch_wire_named_result_deadline(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str | tuple[str, int | None]] = []
    media, _ = streamed_fixture((_NAMED_RESULT_BYTES,), observe_event=events.append)
    replies = _named_wire_replies(media)
    confirmation_body = _named_file_body()
    confirmation, confirmation_trace = streamed_fixture((confirmation_body,))
    replies[3] = confirmation
    loop = asyncio.get_running_loop()
    deadline = float("inf") if case == "nonfinite" else 10.0
    now = deadline if case == "expired-before-fetch" else 0.0

    def after_read(response: Response, body: bytes) -> None:
        nonlocal now
        if response is confirmation:
            assert body == confirmation_body
            assert response.is_closed and confirmation_trace == StreamTrace(
                2, True, True
            )
            assert loop.time() < deadline
            events.append("file-confirmation-closed")
            now = deadline

    project = _gemini_batch_wire._result_job
    projected: list[JobWire] = []

    def project_then_advance(
        raw: bytes, job_name: str, model: str, input_file: str, request_count: int
    ) -> JobWire:
        nonlocal now
        job = project(raw, job_name, model, input_file, request_count)
        if projected:
            assert job == projected[0]
            assert events[-1] == _NAMED_FETCHES[4] and replies[4].is_closed
            assert loop.time() < deadline
            events.append("job-confirmation-projected")
            now = deadline
        projected.append(job)
        return job

    with monkeypatch.context() as clock:
        clock.setattr(loop, "time", lambda: now)
        if case == "late-final-projection":
            clock.setattr(_gemini_batch_wire, "_result_job", project_then_advance)
        with pytest.raises(BatchWireError) as denied:
            await _read_named_wire(
                replies,
                events,
                deadline=deadline,
                after_read=after_read if case == "late-fetch-return" else None,
            )
    assert str(denied.value) == (
        "Invalid Gemini Batch response admission"
        if case == "nonfinite"
        else "Gemini Batch response read timed out"
    )
    if case == "late-fetch-return":
        assert events == [
            *_NAMED_FETCHES[:3],
            *_BODY_READ,
            _NAMED_FETCHES[3],
            "file-confirmation-closed",
        ]
    elif case == "late-final-projection":
        assert events == [
            *_NAMED_FETCHES[:3],
            *_BODY_READ,
            *_NAMED_FETCHES[3:],
            "job-confirmation-projected",
        ]
    else:
        assert events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "caller-during-clean-close",
        "caller-during-failing-close",
        "deadline-only-failing-close",
    ],
)
async def test_batch_wire_named_result_cleanup(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str | tuple[str, int | None]] = []
    held, release = asyncio.Event(), asyncio.Event()
    deadline_only = case == "deadline-only-failing-close"
    clean_close = case == "caller-during-clean-close"
    loop = asyncio.get_running_loop()
    real_time = loop.time
    budget = 10.0
    deadline = real_time() + budget

    async def hold_advance() -> None:
        events.append("advance-held")
        held.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            assert not release.is_set() and loop.time() >= deadline
            events.append("advance-cancelled")
            raise

    async def close_iterator() -> None:
        if not deadline_only:
            events.append("iterator-held")
            held.set()
            await release.wait()
        if not clean_close:
            events.append("iterator-close-failed")
            raise OSError("Synthetic iterator close failure")

    media, trace = streamed_fixture(
        (_NAMED_RESULT_BYTES,),
        observe_event=events.append,
        before_eof=hold_advance if deadline_only else None,
        before_iterator_close=close_iterator,
    )
    replies = _named_wire_replies(media)
    prefix = [*_NAMED_FETCHES[:3], "data"]
    prefix.extend(
        ("advance-held",)
        if deadline_only
        else ("eof", "iterator-close", "iterator-held")
    )
    expected = [
        *prefix,
        *(("advance-cancelled", "iterator-close") if deadline_only else ()),
        "iterator-closed" if clean_close else "iterator-close-failed",
        *_RESPONSE_CLOSED,
    ]
    pending = asyncio.all_tasks()

    async def read_and_check_cleanup() -> bytes:
        try:
            return await _read_named_wire(replies, events, deadline=deadline)
        finally:
            assert events == expected
            assert media.is_closed and trace == StreamTrace(2, True, True)
            assert not replies[3].is_closed and not replies[4].is_closed
            assert not asyncio.all_tasks() - pending - {asyncio.current_task(), gate}

    with monkeypatch.context() as clock:
        gate = asyncio.create_task(held.wait())
        owner = asyncio.create_task(read_and_check_cleanup())
        try:
            await asyncio.wait(
                (owner, gate), timeout=5, return_when=asyncio.FIRST_COMPLETED
            )
            assert held.is_set() and not owner.done()
            assert events == prefix
            if deadline_only:
                # Cross the original deadline with the final advance still suspended.
                clock.setattr(loop, "time", lambda: real_time() + budget)
            else:
                assert owner.cancel()
                await asyncio.sleep(0)
                assert not owner.done() and events == prefix
                release.set()

            done, _ = await asyncio.wait((owner,), timeout=5)
            assert owner in done
            if deadline_only:
                with pytest.raises(BatchWireError) as denied:
                    await owner
                assert str(denied.value) == "Gemini Batch response cleanup failed"
            else:
                with pytest.raises(asyncio.CancelledError):
                    await owner
        finally:
            release.set()
            if not owner.done():
                owner.cancel()
            gate.cancel()
            await asyncio.gather(owner, gate, return_exceptions=True)

    assert not asyncio.all_tasks() - pending


_RUBRIC_RESULT_KEY = "a" * 64
_RESULT_PREFIX = b'{"key":"' + _RUBRIC_RESULT_KEY.encode("ascii") + b'",'
_RESULT_ROW = _RESULT_PREFIX + b'"response":{"candidates":[]}}'


@pytest.mark.parametrize(
    ("raw", "admitted"),
    [
        pytest.param(_RESULT_ROW.ljust(MEDIA_LIMIT), True, id="exact-cap-no-metadata"),
        pytest.param(_RESULT_ROW.ljust(MEDIA_LIMIT + 1), False, id="over-cap"),
        pytest.param(b"", False, id="empty"),
        pytest.param(bytearray(_RESULT_ROW), False, id="nonbytes"),
        pytest.param(_RESULT_ROW + b"\r", False, id="carriage-return"),
        pytest.param(_RESULT_ROW + b"\n", False, id="line-feed"),
        pytest.param(_RESULT_ROW + b"\xff", False, id="invalid-utf8"),
        pytest.param(_RESULT_ROW[:-1], False, id="invalid-json"),
        pytest.param(
            _RESULT_PREFIX + b'"response":{"candidates":[],"candidates":[]}}',
            False,
            id="duplicate-nested-field",
        ),
        pytest.param(
            _RESULT_PREFIX + b'"response":{"candidates":[],"usageMetadata":NaN}}',
            False,
            id="nonfinite",
        ),
        pytest.param(b"[]", False, id="non-object-row"),
        pytest.param(
            _RESULT_ROW.replace(b"a" * 64, b"b" * 64), False, id="unknown-key"
        ),
        pytest.param(
            _RESULT_ROW.replace(b"a" * 64, b"A" * 64), False, id="uppercase-key"
        ),
        pytest.param(
            b'{"key":1,"response":{"candidates":[]}}', False, id="non-string-key"
        ),
        pytest.param(_RESULT_PREFIX + b'"status":{}}', False, id="status-wrapper"),
        pytest.param(_RESULT_ROW[:-1] + b',"error":{}}', False, id="mixed-wrapper"),
        pytest.param(
            _RESULT_PREFIX + b'"response":null}', False, id="non-object-response"
        ),
        pytest.param(
            _RESULT_PREFIX + b'"response":{"promptFeedback":{"blockReason":"SAFETY"}}}',
            False,
            id="candidate-less-feedback",
        ),
        pytest.param(
            _RESULT_PREFIX + b'"response":{"candidates":{}}}',
            False,
            id="non-array-candidates",
        ),
    ],
)
def test_batch_result_row_admission(raw: object, admitted: bool) -> None:
    keys = {_RUBRIC_RESULT_KEY, _RUBRIC_RESULT_KEY.upper()}
    if admitted:
        assert project_result_row(cast(bytes, raw), expected_keys=keys) == (
            _RUBRIC_RESULT_KEY,
            {"candidates": []},
        )
    else:
        with pytest.raises(BatchWireError, match="^Invalid Gemini Batch result row$"):
            project_result_row(cast(bytes, raw), expected_keys=keys)


@pytest.mark.parametrize(
    ("fault", "error_kind"),
    [
        pytest.param("duplicate", "duplicate_output", id="duplicate-score"),
        pytest.param("missing", "missing_output", id="missing-score"),
        pytest.param("blank", "invalid_output", id="blank-explanation"),
    ],
)
def test_batch_result_rows_interpret_two_contexts_by_key(
    tmp_path: Path, fault: str, error_kind: str
) -> None:
    rubric_spec, rubric_request, _ = _batch_inputs(tmp_path / "rubric", native=True)
    pair_spec, pair_request, _ = _batch_inputs(tmp_path / "pair")
    assert rubric_request.request_uid != pair_request.request_uid
    rubric_key, pair_key = _RUBRIC_RESULT_KEY, "b" * 64
    contexts = {
        rubric_key: (rubric_spec, rubric_request, "001", "attempt-rubric"),
        pair_key: (pair_spec, pair_request, "002", "attempt-pair"),
    }

    def candidate_row(key: str, text: str, prompt: int, output: int) -> bytes:
        return json.dumps(
            {
                "key": key,
                "response": {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {"role": "model", "parts": [{"text": text}]},
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": prompt,
                        "candidatesTokenCount": output,
                    },
                    "modelVersion": "synthetic-reported-model",
                },
            },
            ensure_ascii=False,
        ).encode("utf-8")

    good_score = {"trait_id": "01", "category_label": "low 雪"}
    second_score = {"trait_id": "02", "category_label": "limited"}
    scores = [second_score, good_score]
    if fault == "duplicate":
        scores.append(second_score)
    elif fault == "missing":
        scores.remove(second_score)
    explanation = 'Synthetic "note" 雪.\nSecond line.'
    rubric_text = json.dumps(
        {
            "scores": scores,
            "explanations": [
                {"trait_id": "01", "text": explanation},
                {
                    "trait_id": "02",
                    "text": " \t\n" if fault == "blank" else "Synthetic.",
                },
            ],
        },
        ensure_ascii=False,
    )
    # Two independent task contexts, with the result rows in reverse order.
    rows = (
        candidate_row(pair_key, '{"winner_id":"essay_01"}', 7, 3),
        candidate_row(rubric_key, rubric_text, 20, 4),
    )

    def admit(raw_rows: tuple[bytes, ...]) -> dict[str, dict[str, object]]:
        admitted: dict[str, dict[str, object]] = {}
        for raw in raw_rows:
            key, body = project_result_row(raw, expected_keys=contexts.keys())
            if key in admitted:
                raise BatchWireError("Duplicate synthetic Gemini result key")
            admitted[key] = body
        return admitted

    with pytest.raises(BatchWireError, match="^Duplicate synthetic Gemini result key$"):
        admit((*rows, rows[1]))
    assert admit(rows[:1]).keys() == {pair_key}
    admitted = admit(rows)
    assert tuple(admitted) == tuple(reversed(contexts))

    results: dict[str, tuple[RubricResult | PairwiseResult, ...]] = {}
    usage_by_key: list[tuple[str, int | None, int | None]] = []
    for key, body in admitted.items():
        spec, request, run_id, attempt_id = contexts[key]
        assert body["modelVersion"] == "synthetic-reported-model"
        kind, text, outcome = _generate_content_output(body)
        assert kind == "response" and outcome == "completed" and text is not None
        parsed = ParsedResponse.model_validate(
            {"kind": kind, "output": decode_assessment_output(text)}
        )
        usage = _usage(spec.endpoint, body.get("usageMetadata"))
        assert usage is not None and usage.total_tokens is None
        usage_by_key.append((key, usage.input_tokens, usage.output_tokens))
        interpreted = interpret(
            parsed,
            spec,
            RequestDependency(request=request, dependency_sha256="0" * 64),
            run_id,
            attempt_id,
            contract=_contract(spec, request, presentation_version=2),
        )
        assert [
            (result.run_id, result.request_uid, result.attempt_id, result.task_id)
            for result in interpreted.results
        ] == [
            (run_id, request.request_uid, attempt_id, task.task_id)
            for task in request.tasks
        ]
        assert all(
            result.input_tokens is result.output_tokens is None
            for result in interpreted.results
        )
        results[key] = interpreted.results

    assert usage_by_key == [(pair_key, 7, 3), (rubric_key, 20, 4)]
    good, invalid = results[rubric_key]
    assert isinstance(good, RubricResult) and isinstance(invalid, RubricResult)
    assert good.item_id == invalid.item_id == "001"
    assert (good.trait_id, good.status, good.category_label, good.explanation) == (
        "01",
        "complete",
        "low 雪",
        explanation,
    )
    assert (invalid.trait_id, invalid.status, invalid.error_kind) == (
        "02",
        "invalid",
        error_kind,
    )
    assert (
        invalid.category_label is invalid.primary_score is invalid.explanation is None
    )
    (pair,) = results[pair_key]
    assert isinstance(pair, PairwiseResult)
    assert (pair.status, pair.winner_id) == ("complete", "002")
    assert pair.original_order == ["001", "002"]
    assert pair.presented_order == ["002", "001"]


def _deny_v15_effect(*_: object, **_kwargs: object) -> None:
    pytest.fail("Gemini Batch reached a writer, ownership or provider dispatch")


def _v15_store_snapshot(store: Path) -> tuple[dict[str, bytes], tuple[str, ...]]:
    with ReadOnlyRepository(store) as repository:
        database = tuple(repository.connection.iterdump())
    sidecars = {store / "registry.sqlite3-wal", store / "registry.sqlite3-shm"}
    files = {
        path.relative_to(store).as_posix(): path.read_bytes()
        for path in store.rglob("*")
        if path not in sidecars and path.is_file()
    }
    return files, database


def _copy_empty_v15_seal(
    tmp_path: Path, store: Path, run_id: str
) -> ExecutableRunManifestV15:
    donor = tmp_path / "donor"
    spec = batch_preparation_case(tmp_path / "inputs", empty=True)
    native_batch.prepare_batch(spec, store=donor, run_id=run_id)
    with ReadOnlyRepository(donor) as repository:
        run = repository.get_run(run_id)
        seal = repository.get_manifest(run_id)
        directory = repository.run_directory(run_id)
        raw = (directory / "manifest.json").read_bytes()
        assert ArtifactStore(directory, create=False).read(seal.artifact) == raw
    manifest = ExecutableRunManifestV15.model_validate_json(raw)
    assert manifest.run_id == run.run_id == run_id
    assert (manifest.batch_shard_count, manifest.batch_member_count) == (0, 0)
    assert canonical_bytes(manifest) == raw
    assert run.manifest_sha256 == seal.artifact.sha256 == bytes_digest(raw)

    # Copy only the sealed run metadata, as in an incomplete archive restore.
    with Repository(store) as repository:
        repository.create_run(
            run.model_copy(update={"state": "created", "manifest_sha256": None})
        )
        artifacts = ArtifactStore(repository.run_directory(run_id))
        artifact = artifacts.put(raw, "application/json")
        assert artifact == seal.artifact
        repository.register_artifact(run_id, artifact)
        artifacts.publish_manifest(artifact)
        repository.seal_run(run_id, seal)
    return manifest


def test_gemini_v15_schema3_rejects_copied_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, historical_copy: HistoricalCopy
) -> None:
    store, original_id, _, original_raw, _ = historical_copy
    run_id = "new-v15"
    schema = "SELECT type,name,sql FROM sqlite_master ORDER BY type,name"
    migrations = "SELECT * FROM schema_migrations ORDER BY version"
    with ReadOnlyRepository(store) as repository:
        assert repository.connection.execute("PRAGMA user_version").fetchone()[0] == 3
        original_run = repository.get_run(original_id)
        original_seal = repository.get_manifest(original_id)
        original_path = repository.run_directory(original_id) / "manifest.json"
        original_schema = repository.connection.execute(schema).fetchall()
        original_migrations = repository.connection.execute(migrations).fetchall()
    original_files, _ = _v15_store_snapshot(store)

    manifest = _copy_empty_v15_seal(tmp_path, store, run_id)
    files_before, database_before = _v15_store_snapshot(store)
    assert all(
        files_before[path] == raw
        for path, raw in original_files.items()
        if path != "registry.sqlite3"
    )
    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    monkeypatch.setattr(lifecycle, "_execution_adapter", _deny_v15_effect)
    with pytest.raises(LifecycleError) as denied:
        lifecycle.get_run(run_id, store=store)
    error = denied.value
    assert (error.category, error.message, error.retryable) == (
        "execution",
        "durable run integrity or storage operation failed",
        False,
    )
    cause = error.__context__
    assert error.__suppress_context__ and isinstance(cause, PreparationError)
    assert str(cause) == "Gemini Batch preparation requires schema 4"
    assert lifecycle.get_run(original_id, store=store).batch is None
    with ReadOnlyRepository(store) as repository:
        assert repository.get_run(original_id) == original_run
        assert repository.get_manifest(original_id) == original_seal
        assert repository.connection.execute("PRAGMA user_version").fetchone()[0] == 3
        assert repository.connection.execute(schema).fetchall() == original_schema
        assert (
            repository.connection.execute(migrations).fetchall() == original_migrations
        )
        assert repository.get_manifest(run_id).artifact.sha256 == bytes_digest(
            canonical_bytes(manifest)
        )
    assert original_path.read_bytes() == original_raw
    assert _v15_store_snapshot(store) == (files_before, database_before)


def test_gemini_v15_reopen_rejects_marker_commit_during_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_batch_compatibility import _durable_v12_bytes

    from judgmentllm.providers.gemini import GeminiAdapter

    store, run_id = tmp_path / "store", "001"
    manifest = _copy_empty_v15_seal(tmp_path, store, run_id)
    marker = canonical_bytes(manifest.batch_context).decode()
    select_marker = "SELECT context_json FROM batch_runs WHERE run_id=?"
    with ReadOnlyRepository(store) as repository:
        assert repository.connection.execute("PRAGMA user_version").fetchone()[0] == 4
        assert (
            repository.connection.execute(select_marker, (run_id,)).fetchone() is None
        )
        database_before = tuple(repository.connection.iterdump())
    files_before = _durable_v12_bytes(store)
    load = preparation._load_manifest
    committed: list[tuple[str, ...]] = []

    def commit_then_load(
        reader: Repository, selected: str, *, unsealed: bool
    ) -> ExecutableRunManifestV15:
        assert isinstance(reader, ReadOnlyRepository)
        assert selected == run_id and not unsealed
        assert not reader.connection.in_transaction and not committed
        assert reader.connection.execute(select_marker, (run_id,)).fetchone() is None
        with closing(sqlite3.connect(store / "registry.sqlite3", timeout=5)) as writer:
            writer.execute("PRAGMA foreign_keys=ON")
            with writer:
                writer.execute("INSERT INTO batch_runs VALUES (?,?)", (run_id, marker))
            assert not writer.in_transaction
            assert writer.execute("PRAGMA foreign_key_check").fetchall() == []
            committed.append(tuple(writer.iterdump()))
        loaded = load(reader, selected, unsealed=unsealed)
        assert isinstance(loaded, ExecutableRunManifestV15) and loaded == manifest
        return loaded

    monkeypatch.setattr(preparation, "_load_manifest", commit_then_load)
    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    monkeypatch.setattr(GeminiAdapter, "__init__", _deny_v15_effect)
    with pytest.raises(
        PreparationError,
        match="^Gemini Batch preparation marker conflicts with its manifest$",
    ):
        preparation.open_prepared_run(run_id, store=store).close()
    (database_after_commit,) = committed
    with ReadOnlyRepository(store) as repository:
        assert tuple(repository.connection.iterdump()) == database_after_commit
        marker_rows = repository.connection.execute(select_marker, (run_id,))
        assert [tuple(row) for row in marker_rows] == [(marker,)]
    assert (
        tuple(
            line
            for line in database_after_commit
            if not line.startswith('INSERT INTO "batch_runs" ')
        )
        == database_before
    )
    files_after = _durable_v12_bytes(store)
    assert files_after == files_before | {
        "registry.sqlite3": files_after["registry.sqlite3"]
    }


def test_gemini_v15_reopen_rejects_replaced_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_preparation_recovery import fixture_spec

    from judgmentllm.providers.gemini import GeminiAdapter

    store = (tmp_path / "store").resolve()
    replacement, preserved = tmp_path / "other", tmp_path / "saved"
    run_id = "001"
    spec = batch_preparation_case(tmp_path / "gemini", empty=True)
    native_batch.prepare_batch(spec, store=store, run_id=run_id)
    mock_inputs = tmp_path / "mock"
    mock_inputs.mkdir()
    with preparation.prepare_run(
        fixture_spec(mock_inputs), store=replacement, run_id=run_id
    ) as ordinary:
        assert ordinary.manifest.schema_version == 1
        assert ordinary.repository.get_run(run_id).manifest_sha256 is not None
    original_snapshot = _v15_store_snapshot(store)
    replacement_snapshot = _v15_store_snapshot(replacement)
    close = ReadOnlyRepository.close
    replaced = False

    def replace_after_close(repository: ReadOnlyRepository) -> None:
        nonlocal replaced
        close(repository)
        if repository.root == store and not replaced:
            store.rename(preserved)
            replacement.rename(store)
            replaced = True

    with monkeypatch.context() as guard:
        guard.setattr(ReadOnlyRepository, "close", replace_after_close)
        guard.setattr(Repository, "__init__", _deny_v15_effect)
        guard.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
        guard.setattr(GeminiAdapter, "__init__", _deny_v15_effect)
        with pytest.raises(
            PreparationError, match="^Gemini Batch seal scope changed during reopen$"
        ):
            preparation.open_prepared_run(run_id, store=store).close()
    assert replaced and not replacement.exists()
    assert _v15_store_snapshot(preserved) == original_snapshot
    assert _v15_store_snapshot(store) == replacement_snapshot


@pytest.mark.parametrize(
    "pairwise",
    [pytest.param(False, id="full-rubric"), pytest.param(True, id="minimal-pair")],
)
def test_gemini_v15_prepare_and_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pairwise: bool
) -> None:
    from test_cli_lifecycle import control

    from judgmentllm.execution.retry import subset_dependency
    from judgmentllm.providers.gemini import GeminiAdapter

    spec = batch_preparation_case(tmp_path, pairwise=pairwise)
    config, store = tmp_path / "run.json", tmp_path / "store"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(lifecycle, "_production_context", _deny_v15_effect)
    monkeypatch.setattr(GeminiAdapter, "__init__", _deny_v15_effect)
    monkeypatch.setattr(native_batch, "MockBatchAdapter", _deny_v15_effect)
    preview = lifecycle.estimate_run(config)
    assert isinstance(preview, ExecutionPlan)
    assert preview.requests == (1 if pairwise else 2)
    assert preview.logical_tasks == (1 if pairwise else 4)
    assert preview.capabilities is preview.estimated_cost is None
    assert preview.pricing == "unknown"
    assert lifecycle.validate_inputs(config).valid
    status = native_batch.prepare_batch(
        spec if pairwise else config, store=store, run_id="001"
    )
    assert status.batch.jobs == 1 and status.batch.accepted_jobs == 0
    assert not status.batch.recovery_required and status.collection is None
    assert not lifecycle.get_run("001", store=store).recovery_required
    assert not (store / "mock-batch-service.sqlite3").exists()
    selection = ["--run", "001", "--store", str(store)]
    for flag in (["--mock-max-members", "1000"], ["--mock-no-retrieval"]):
        rejected, _ = control(["batch", "status", *selection, *flag], 2)
        assert (
            rejected["error"]["message"]
            == "mock controls cannot configure a Gemini Batch run"
        )

    manifest_path = status.artifacts["manifest"]
    assert manifest_path is not None
    fixed = Path(manifest_path)
    raw = fixed.read_bytes()
    manifest = parse_executable_manifest(raw)
    assert isinstance(manifest, ExecutableRunManifestV15)
    assert raw == canonical_bytes(manifest)
    assert manifest.configuration_origin == ("python" if pairwise else "file")
    assert manifest.configuration_location == (
        None if pairwise else str(config.resolve())
    )
    assert (
        manifest.batch_context.google_wire_runtime
        == "google-genai-3.5.0-offline-parity-v1"
    )
    assert manifest.batch_context.httpx2_version == "2.16.0"
    assert manifest.batch_member_count == preview.requests
    for version in (12, 13, 14, "15", 15.0):
        malformed = canonical_bytes(
            manifest.model_dump(mode="json") | {"schema_version": version}
        )
        with pytest.raises(ValueError):
            parse_executable_manifest(malformed)

    original_store = ArtifactStore.__init__

    def check_store(
        self: ArtifactStore,
        root: str | Path,
        *,
        create: bool = True,
        bounded_reads: bool = False,
    ) -> None:
        assert not create
        original_store(self, root, create=create, bounded_reads=bounded_reads)

    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ArtifactStore, "__init__", check_store)
    with pytest.raises(LifecycleError):
        native_batch.prepare_batch(spec, store=store, run_id="001")
    if pairwise:
        with pytest.raises(PreparationError, match="requires the original RunSpec"):
            preparation.open_prepared_run("001", store=store)
    # The file loader resolves the fixture's relative output_path against run.json.
    mismatched = load_run_spec(config) if pairwise else spec
    with pytest.raises(PreparationError, match="configuration or assessment differs"):
        preparation.open_prepared_run("001", store=store, spec=mismatched)
    reopen_spec = spec if pairwise else None
    with pytest.raises(PreparationError, match="unchanged originals"):
        preparation.open_prepared_run(
            "001", store=store, spec=reopen_spec, use_frozen_snapshot=True
        )
    with preparation.open_prepared_run("001", store=store, spec=reopen_spec) as opened:
        assert isinstance(opened.repository, ReadOnlyRepository)
        assert opened.manifest_sha256 == bytes_digest(raw)
        (shard,) = tuple(
            rows(opened.repository, "batch_preparations", "001", GeminiBatchShardV1)
        )
        rebuilt = bytearray()
        for dependency, member in zip(
            opened.iter_request_dependencies(),
            members_for(opened, shard.shard_id),
            strict=True,
        ):
            planned = dependency.request
            attempt = stable_id("attempt", "001", planned.request_uid, 1)
            key = semantic_digest(
                "batch-member-key-v1", ["001", planned.request_uid, attempt]
            )
            assert (member.attempt_id, member.member_key) == (attempt, key)
            prompt = opened.render(dependency).text.encode("utf-8")
            row = compile_row(
                opened.spec,
                planned,
                opened._get,
                member_key=key,
                template=opened.template,
            )
            prefix = b'{"key":"' + key.encode() + b'","request":'
            assert (
                row.startswith(prefix)
                and row.endswith(b"}\n")
                and row.count(b"\n") == 1
            )
            payload = row[len(prefix) : -2]
            assert (bytes_digest(row), len(row)) == (
                member.row_sha256,
                member.row_bytes,
            )
            assert (bytes_digest(prompt), len(prompt)) == (
                member.prompt.sha256,
                member.prompt.byte_length,
            )
            assert (bytes_digest(payload), len(payload)) == (
                member.payload.sha256,
                member.payload.byte_length,
            )
            if pairwise:
                assert planned.pair is not None and planned.pair.presented_order == [
                    "002",
                    "001",
                ]
                assert (
                    member.prompt.relative_path is member.payload.relative_path is None
                )
            else:
                assert planned.trait_ids == ("01", "02")
                assert opened.store.read(member.prompt) == prompt
                assert opened.store.read(member.payload) == payload
            rebuilt.extend(row)
        assert (bytes_digest(bytes(rebuilt)), len(rebuilt)) == (
            shard.input.sha256,
            shard.input.byte_length,
        )
        if pairwise:
            assert shard.input.relative_path is None
        else:
            assert opened.store.read(shard.input) == bytes(rebuilt)
            parent = next(opened.iter_request_dependencies())
            first, second = parent.request.tasks
            assert first.task_id != second.task_id
            subset = subset_dependency(parent, (first.task_id,))
            assert subset.request.tasks == (first,)
            with pytest.raises(
                PreparationError,
                match="^Gemini Batch preparation cannot render subset attempts$",
            ):
                opened.render_attempt(subset)

    child = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys\n"
            "from judgmentllm.config import validate_run_spec_json\n"
            "from judgmentllm.preparation import open_prepared_run\n"
            "wire = sys.stdin.buffer.read()\n"
            "spec = validate_run_spec_json(wire.decode('utf-8')) if wire else None\n"
            "with open_prepared_run('001', store=sys.argv[1], spec=spec) as run:\n"
            "    print(run.manifest_sha256)\n",
            str(store),
        ],
        input=canonical_bytes(reopen_spec) if reopen_spec is not None else b"",
        cwd=tmp_path,
        env={
            **{
                name: os.environ[name]
                for name in ("PATH", "SYSTEMROOT", "LANG", "LC_ALL")
                if name in os.environ
            },
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert (child.returncode, child.stdout.strip()) == (
        0,
        bytes_digest(raw).encode("ascii"),
    ), child.stderr.decode("utf-8", errors="replace")
    assert fixed.read_bytes() == raw
    spec.input.path.write_bytes(spec.input.path.read_bytes() + b"\n")
    with pytest.raises(PreparationError, match="original sources changed"):
        preparation.open_prepared_run("001", store=store, spec=reopen_spec)


@pytest.mark.parametrize("fault", ["inner-version", "serving-profile", "outer-version"])
def test_gemini_v15_manifest_rejects_coercion_and_authority(
    tmp_path: Path, fault: str
) -> None:
    from pydantic import ValidationError

    from judgmentllm.planning import CapabilityProfile

    spec = batch_preparation_case(tmp_path, empty=True)
    status = native_batch.prepare_batch(spec, store=tmp_path / "store", run_id="001")
    manifest_path = status.artifacts["manifest"]
    assert manifest_path is not None
    raw = Path(manifest_path).read_bytes()
    manifest = parse_executable_manifest(raw)
    assert isinstance(manifest, ExecutableRunManifestV15)
    assert canonical_bytes(manifest) == raw
    fields = manifest.model_dump(mode="json")
    parse = parse_executable_manifest
    if fault == "outer-version":
        fields["schema_version"] = 15.0
        location = ("schema_version",)
        message = "schema_version must be the supported integer 15"
        parse = ExecutableRunManifestV15.model_validate_json
    elif fault == "inner-version":
        fields["output_commitment_version"] = "6"
        location = ("output_commitment_version",)
        message = "batch versions must be integers"
    else:
        fields["capabilities"] = CapabilityProfile(modes=("batch_native",)).model_dump(
            mode="json"
        )
        location = ()
        message = "Gemini Batch seal has incompatible preparation scope"
    with pytest.raises(ValidationError) as denied:
        parse(canonical_bytes(fields))
    (issue,) = denied.value.errors()
    assert (issue["loc"], issue["type"], issue["msg"]) == (
        location,
        "value_error",
        f"Value error, {message}",
    )


def test_gemini_v15_empty_scope_checked_before_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = batch_preparation_case(tmp_path, empty=True)
    monkeypatch.setattr(lifecycle, "_production_context", _deny_v15_effect)
    preview = lifecycle.estimate_run(spec)
    assert isinstance(preview, ExecutionPlan) and preview.requests == 0
    store = tmp_path / "empty"
    status = native_batch.prepare_batch(spec, store=store, run_id="001")
    assert status.batch.jobs == status.batch.accepted_jobs == 0
    with preparation.open_prepared_run("001", store=store) as opened:
        assert isinstance(opened.manifest, ExecutableRunManifestV15)
        assert (
            opened.manifest.batch_member_count == opened.manifest.batch_shard_count == 0
        )

    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    invalid = (
        spec.model_copy(
            update={
                "endpoint": "models.embed_content",
                "prompt": spec.prompt.model_copy(
                    update={"structured_output": "text", "native_mechanism": None}
                ),
            }
        ),
        spec.model_copy(update={"strict_capabilities": True}),
        spec.model_copy(update={"account_scope": "synthetic-account"}),
        spec.model_copy(update={"model": "publishers/synthetic/models/sample"}),
        spec.model_copy(update={"generation": GenerationSpec(temperature=3)}),
        spec.model_copy(
            update={
                "prompt": spec.prompt.model_copy(update={"structured_output": "native"})
            }
        ),
    )
    for rejected in invalid:
        assert isinstance(validate_run_spec(rejected), RunSpecV3)
        assert not lifecycle.validate_inputs(rejected).valid
        with pytest.raises(LifecycleError):
            lifecycle.estimate_run(rejected)
        with pytest.raises(LifecycleError):
            native_batch.prepare_batch(
                rejected, store=tmp_path / "absent", run_id="001"
            )
        with pytest.raises(PreparationError):
            preparation.prepare_run(rejected, store=tmp_path / "absent", run_id="001")
    with pytest.raises(LifecycleError):
        native_batch.prepare_batch(
            spec, store=tmp_path / "absent", run_id="001", mock=BatchMockOptions()
        )
    assert not (tmp_path / "absent").exists()


def test_gemini_v15_rejects_supplied_authority_before_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from judgmentllm.planning import CapabilityProfile
    from judgmentllm.providers.gemini import GeminiAdapter

    spec = batch_preparation_case(tmp_path / "inputs", empty=True)
    profile = CapabilityProfile(modes=("batch_native",))
    store = tmp_path / "store"
    monkeypatch.setattr(lifecycle, "_production_context", _deny_v15_effect)
    monkeypatch.setattr(GeminiAdapter, "__init__", _deny_v15_effect)
    accepted = lifecycle.validate_inputs(spec)
    assert accepted.valid and accepted.response_count == 0

    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    report = lifecycle.validate_inputs(spec, capabilities=profile)
    assert (report.valid, report.total_issues, report.truncated) == (False, 1, False)
    (issue,) = report.issues
    assert issue.model_dump() == {
        "code": "invalid_inputs",
        "field": "input",
        "message": "source/configuration validation failed",
        "severity": "error",
    }
    with pytest.raises(LifecycleError) as denied:
        lifecycle.estimate_run(spec, capabilities=profile)
    assert (denied.value.category, denied.value.message, denied.value.retryable) == (
        "validation",
        "configuration, source, or recovery inputs are invalid or incompatible",
        False,
    )
    with pytest.raises(
        PreparationError,
        match="^Gemini Batch preparation cannot acquire execution authority$",
    ):
        preparation.prepare_run(
            spec, store=store, run_id="001", capabilities=profile
        ).close()
    assert not store.exists()


@pytest.mark.parametrize("state", ["marker-only", "sealed"])
def test_gemini_v15_prepare_rejects_existing_identity_across_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    from openai_batch_fixture import specification as openai_spec
    from test_decisions_lifecycle import native_spec
    from test_native_batch import batch_spec
    from test_preparation_recovery import interrupt_at

    from judgmentllm.preparation.decisions import prepare_decisions_run
    from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
    from judgmentllm.providers.openai_batch import OpenAIBatchAdapter
    from scripts.anthropic_batch_fixture import write_case

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    mock = batch_spec(tmp_path / "mock")
    openai = openai_spec(tmp_path / "openai")
    anthropic = write_case(tmp_path / "anthropic", capture="minimal")
    decisions = native_spec(tmp_path / "decisions")
    config = tmp_path / "decisions.json"
    config.write_text(decisions.model_dump_json(), encoding="utf-8")
    if state == "marker-only":
        with monkeypatch.context() as patch:
            interrupt_at(patch, "source_open")
            with pytest.raises(KeyboardInterrupt):
                native_batch.prepare_batch(spec, store=store, run_id="001")
    else:
        native_batch.prepare_batch(spec, store=store, run_id="001")
    with ReadOnlyRepository(store) as inspection:
        existing = inspection.get_run("001")
        assert (existing.manifest_sha256 is None) == (state == "marker-only")

    monkeypatch.setattr(native_batch, "MockBatchAdapter", _deny_v15_effect)
    monkeypatch.setattr(OpenAIBatchAdapter, "__init__", _deny_v15_effect)
    monkeypatch.setattr(AnthropicBatchAdapter, "__init__", _deny_v15_effect)
    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    for incoming in (mock, openai, anthropic):
        with pytest.raises(LifecycleError) as rejected:
            native_batch.prepare_batch(incoming, store=store, run_id="001")
        assert rejected.value.category == "execution"
    for incoming in (mock, openai, anthropic, decisions, config):
        with pytest.raises(PreparationError, match="run already exists"):
            preparation.prepare_run(incoming, store=store, run_id="001")
    with pytest.raises(PreparationError, match="run already exists"):
        prepare_decisions_run(decisions, store=store, run_id="001")
    assert not (store / "mock-batch-service.sqlite3").exists()
    with ReadOnlyRepository(store) as inspection:
        assert inspection.get_run("001") == existing


def test_gemini_v15_renders_and_plans_without_opening_a_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_cli_lifecycle import control, runner

    from judgmentllm import cli, gemini_transport, preview

    spec = batch_preparation_case(tmp_path)
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(lifecycle, "_production_context", _deny_v15_effect)
    monkeypatch.setattr(gemini_transport, "production_context", _deny_v15_effect)
    plan, _ = control(["plan", "--config", str(config)])
    assert plan["data"]["requests"] == 2 and plan["data"]["logical_tasks"] == 4

    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    rendered = preview.preview_prompt(spec, item_id="001")
    assert isinstance(rendered, preview.RenderedGeminiBatchPreviewV1)
    assert rendered.availability == "exact"
    assert "Synthetic response 001" in rendered.text
    args = ["templates", "preview", "--config", str(config), "--item-id", "001"]
    shown, _ = control(args)
    assert shown["data"]["text"] == rendered.text
    assert "payload_text" not in shown["data"]
    human = runner.invoke(cli.app, args, color=False)
    assert human.exit_code == 0 and human.stdout == rendered.text


def test_gemini_v15_run_and_marker_roll_back_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    create_run = Repository.create_run

    def interrupt(self: Repository, record: RunRecord) -> None:
        create_run(self, record)
        assert self.connection.in_transaction
        assert self.get_run("001").state == "created"
        raise KeyboardInterrupt

    monkeypatch.setattr(Repository, "create_run", interrupt)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    with pytest.raises(KeyboardInterrupt):
        native_batch.prepare_batch(spec, store=store, run_id="001")
    with ReadOnlyRepository(store) as inspection:
        for table in ("runs", "batch_runs", "events"):
            assert (
                inspection.connection.execute(
                    f"SELECT count(*) FROM {table} WHERE run_id='001'"
                ).fetchone()[0]
                == 0
            )


def test_gemini_v15_malformed_marker_only_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_batch_compatibility import _durable_v12_bytes, _edit_v12_row
    from test_preparation_recovery import interrupt_at

    from judgmentllm.batch_models import GEMINI_BATCH_PREPARATION

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    with monkeypatch.context() as patch:
        interrupt_at(patch, "source_open")
        with pytest.raises(KeyboardInterrupt):
            native_batch.prepare_batch(spec, store=store, run_id="001")
    with Repository(store) as repository:
        assert repository.get_run("001").manifest_sha256 is None
        assert not (repository.run_directory("001") / "manifest.json").exists()
        connection = repository.connection
        marker = connection.execute(
            "SELECT context_json FROM batch_runs WHERE run_id='001'"
        ).fetchone()
        assert marker is not None
        fields = json.loads(marker[0])
        assert fields["protocol"] == GEMINI_BATCH_PREPARATION
        fields["model"] = []
        _edit_v12_row(
            repository,
            "batch_runs_immutable_update",
            "UPDATE batch_runs SET context_json=? WHERE run_id='001'",
            (canonical_bytes(fields).decode(),),
        )
        database_after_fault = tuple(connection.iterdump())

    files_after_fault = _durable_v12_bytes(store)
    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    with pytest.raises(PreparationError) as reopened:
        preparation.open_prepared_run("001", store=store).close()
    assert str(reopened.value) == "invalid Gemini Batch preparation marker"
    with pytest.raises(LifecycleError) as stopped:
        native_batch.stop_batch("001", store=store)
    assert (stopped.value.category, stopped.value.message, stopped.value.retryable) == (
        "execution",
        "durable run integrity or storage operation failed",
        False,
    )
    with ReadOnlyRepository(store) as inspection:
        assert tuple(inspection.connection.iterdump()) == database_after_fault
    assert _durable_v12_bytes(store) == files_after_fault


@pytest.mark.parametrize(
    "state",
    [
        "marker-only",
        "published-unsealed",
        "sealed",
        "marker-conflict",
        "marker-missing",
    ],
)
def test_gemini_v15_mutations_reject_before_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    from test_batch_compatibility import _edit_v12_row
    from test_cli_lifecycle import control
    from test_preparation_recovery import interrupt_at

    from judgmentllm.decisions.provenance import export_decisions_provenance
    from judgmentllm.execution.bulk_provenance import export_bulk_provenance
    from judgmentllm.execution.cancellation import cancel_run as cancel_idle
    from judgmentllm.execution.core import execute_run, recover_run
    from judgmentllm.execution.retry import authorize_subset_retry
    from judgmentllm.providers.protocol import ProviderAdapter

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"

    def interrupt(*_: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    if state in {"marker-only", "published-unsealed"}:
        with monkeypatch.context() as patch:
            if state == "marker-only":
                patch.setattr(preparation, "ExecutorOwnership", interrupt)
            else:
                interrupt_at(patch, "before_seal")
            with pytest.raises(KeyboardInterrupt):
                native_batch.prepare_batch(spec, store=store, run_id="001")
    else:
        native_batch.prepare_batch(spec, store=store, run_id="001")
    with Repository(store) as repository:
        fixed = repository.run_directory("001") / "manifest.json"
        before = repository.get_run("001")
        assert (before.manifest_sha256 is not None) == (
            state not in {"marker-only", "published-unsealed"}
        )
        assert fixed.exists() == (state != "marker-only")
        marker = repository.connection.execute(
            "SELECT context_json FROM batch_runs WHERE run_id='001'"
        ).fetchone()
        assert marker is not None
        if state == "marker-conflict":
            marker_json = json.loads(marker[0])
            marker_json["model"] = "other-synthetic-model"
            _edit_v12_row(
                repository,
                "batch_runs_immutable_update",
                "UPDATE batch_runs SET context_json=? WHERE run_id='001'",
                (canonical_bytes(marker_json).decode(),),
            )
        elif state == "marker-missing":
            _edit_v12_row(
                repository,
                "batch_runs_immutable_delete",
                "DELETE FROM batch_runs WHERE run_id='001'",
                (),
            )
        manifest_bytes = fixed.read_bytes() if fixed.exists() else None

    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    monkeypatch.setattr(lifecycle, "_execution_adapter", _deny_v15_effect)
    monkeypatch.setattr(native_batch, "MockBatchAdapter", _deny_v15_effect)
    monkeypatch.setattr(lifecycle, "export_bulk_provenance", _deny_v15_effect)
    operations: tuple[Callable[..., object], ...] = (
        native_batch.submit_batch,
        native_batch.poll_batch,
        native_batch.collect_batch,
        native_batch.resume_batch,
        native_batch.cancel_batch,
        native_batch.stop_batch,
        native_batch.export_batch_provenance,
        lifecycle.resume_run,
        lifecycle.cancel_run,
        lifecycle.export_run_results,
        lifecycle.export_run_provenance,
    )
    invalid_marker = state in {"marker-conflict", "marker-missing"}
    category = "execution" if invalid_marker else "unsupported_capability"
    for operation in operations:
        with pytest.raises(LifecycleError) as rejected:
            operation("001", store=store)
        assert rejected.value.category == category
    wait_denied, _ = control(
        ["batch", "collect", "--run", "001", "--store", str(store), "--wait"],
        1 if invalid_marker else 2,
    )
    assert wait_denied["command"] == "batch collect"
    assert wait_denied["status"] == "error"
    assert wait_denied["run_id"] == "001"
    assert wait_denied["error"]["category"] == category
    assert wait_denied["error"]["message"] == (
        "durable run integrity or storage operation failed"
        if invalid_marker
        else "Gemini Batch is limited to offline preparation"
    )
    for operation in (cancel_idle, export_decisions_provenance):
        with pytest.raises((LifecycleError, PreparationError)):
            operation("001", store=store)
    with pytest.raises((LifecycleError, PreparationError)):
        export_bulk_provenance("001", root=store)
    adapter = cast(ProviderAdapter, object())
    with pytest.raises((LifecycleError, PreparationError)):
        authorize_subset_retry(
            "001", store=store, adapter=adapter, task_ids=("01",), operation_id="r1"
        )
    for execution in (execute_run, recover_run):
        with pytest.raises((LifecycleError, PreparationError)):
            asyncio.run(execution("001", store=store, adapter=adapter))
    if state != "sealed":
        with pytest.raises(PreparationError):
            preparation.open_prepared_run("001", store=store)

    with ReadOnlyRepository(store) as inspection:
        assert inspection.get_run("001") == before
        for table in (
            "batch_operations",
            "batch_facts",
            "submissions",
            "retry_operations",
            "exports",
        ):
            assert (
                inspection.connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE run_id='001'"
                ).fetchone()[0]
                == 0
            )
    assert (fixed.read_bytes() if fixed.exists() else None) == manifest_bytes


@pytest.mark.parametrize(
    "table,column,value",
    [
        pytest.param("batch_prepared_members", "member_key", "f" * 64, id="member-key"),
        pytest.param(
            "batch_prepared_members", "attempt_id", "other", id="member-attempt"
        ),
        pytest.param("batch_prepared_members", "position", 99, id="member-position"),
        pytest.param("batch_preparations", "shard_id", "other", id="shard-id"),
        pytest.param("batch_preparations", "ordinal", 99, id="shard-ordinal"),
    ],
)
def test_gemini_v15_reopen_rejects_mismatched_sql_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    column: str,
    value: str | int,
) -> None:
    from test_batch_compatibility import _edit_v12_row

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    native_batch.prepare_batch(spec, store=store, run_id="001")
    kind, order = (
        ("shard", "ordinal")
        if table == "batch_preparations"
        else ("member", "position")
    )
    with Repository(store) as repository:
        # Simulate index-only corruption even for columns backed by foreign keys.
        repository.connection.execute("PRAGMA foreign_keys=OFF")
        try:
            _edit_v12_row(
                repository,
                f"{table}_immutable_update",
                f"UPDATE {table} SET {column}=? WHERE run_id='001' AND {order}=0",
                (value,),
            )
        finally:
            repository.connection.execute("PRAGMA foreign_keys=ON")
    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    with pytest.raises(IntegrityError, match=f"{kind} index differs from its receipt"):
        preparation.open_prepared_run("001", store=store)


def test_gemini_v15_reopen_rejects_batch_members_crosswalk_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_batch_compatibility import _durable_v12_bytes, _edit_v12_row

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    native_batch.prepare_batch(spec, store=store, run_id="001")
    with preparation.open_prepared_run("001", store=store) as opened:
        assert isinstance(opened.repository, ReadOnlyRepository)
        (shard,) = tuple(
            rows(opened.repository, "batch_preparations", "001", GeminiBatchShardV1)
        )
        first, last = tuple(members_for(opened, shard.shard_id))

    original_files = _durable_v12_bytes(store)
    crosswalk = (
        "SELECT position,attempt_id FROM batch_members WHERE run_id='001' "
        "AND batch_uid=? ORDER BY position"
    )
    receipts = (
        "SELECT receipt_sha256,CAST(record_json AS BLOB) FROM batch_preparations "
        "WHERE run_id='001' UNION ALL "
        "SELECT receipt_sha256,CAST(record_json AS BLOB) FROM batch_prepared_members "
        "WHERE run_id='001' ORDER BY receipt_sha256"
    )
    with Repository(store) as repository:
        connection = repository.connection
        original_receipts = [tuple(row) for row in connection.execute(receipts)]
        assert len(original_receipts) == 3
        assert [
            tuple(row) for row in connection.execute(crosswalk, (shard.shard_id,))
        ] == [(0, first.attempt_id), (1, last.attempt_id)]
        _edit_v12_row(
            repository,
            "batch_members_no_update",
            "UPDATE batch_members SET position=2 WHERE run_id='001' "
            "AND batch_uid=? AND position=1",
            (shard.shard_id,),
        )
        assert [
            tuple(row) for row in connection.execute(crosswalk, (shard.shard_id,))
        ] == [(0, first.attempt_id), (2, last.attempt_id)]
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert [tuple(row) for row in connection.execute(receipts)] == original_receipts
        database_after_edit = tuple(connection.iterdump())

    files_after_edit = _durable_v12_bytes(store)
    # The bridge edit changes only the registry file, preserving all sealed bytes.
    assert files_after_edit == original_files | {
        "registry.sqlite3": files_after_edit["registry.sqlite3"]
    }
    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    with pytest.raises(
        IntegrityError, match="^Gemini Batch shard crosswalk differs from its members$"
    ):
        preparation.open_prepared_run("001", store=store).close()
    with ReadOnlyRepository(store) as inspection:
        assert tuple(inspection.connection.iterdump()) == database_after_edit
    assert _durable_v12_bytes(store) == files_after_edit


def _use_gemini_member_limit(
    monkeypatch: pytest.MonkeyPatch, limits: BatchLimitsV1
) -> Callable[[RunSpecV3], GeminiBatchContextV1]:
    from judgmentllm import gemini_batch_transport

    batch_context = gemini_batch_transport.batch_context

    def one_member_context(current: RunSpecV3) -> GeminiBatchContextV1:
        return batch_context(current).model_copy(update={"limits": limits})

    monkeypatch.setattr(gemini_batch_transport, "batch_context", one_member_context)
    return batch_context


def test_gemini_v15_reopen_preserves_shard_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_batch_compatibility import _durable_v12_bytes

    from judgmentllm import gemini_batch_transport
    from judgmentllm.providers.gemini import GeminiAdapter

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    run_id = "001"
    limits = BatchLimitsV1(max_members=1)
    original_context = _use_gemini_member_limit(monkeypatch, limits)
    status = native_batch.prepare_batch(spec, store=store, run_id=run_id)
    assert (status.batch.jobs, status.batch.accepted_jobs) == (2, 0)
    manifest_path = status.artifacts["manifest"]
    assert manifest_path is not None
    fixed = Path(manifest_path)
    seal = fixed.read_bytes()

    with monkeypatch.context() as guard:
        guard.setattr(Repository, "__init__", _deny_v15_effect)
        guard.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
        with preparation.open_prepared_run(run_id, store=store, spec=spec) as opened:
            assert isinstance(opened.repository, ReadOnlyRepository)
            assert opened.manifest_sha256 == bytes_digest(seal)
            assert isinstance(opened.manifest, ExecutableRunManifestV15)
            assert opened.manifest.batch_context.limits == limits
            assert (
                opened.manifest.batch_shard_count,
                opened.manifest.batch_member_count,
            ) == (2, 2)
            shards = tuple(
                rows(
                    opened.repository, "batch_preparations", run_id, GeminiBatchShardV1
                )
            )
            assert len(shards) == 2
            for ordinal, (shard, dependency) in enumerate(
                zip(shards, opened.iter_request_dependencies(), strict=True)
            ):
                shard_id = stable_id("native-batch-shard", run_id, ordinal)
                assert (shard.shard_id, shard.ordinal, shard.member_count) == (
                    shard_id,
                    ordinal,
                    1,
                )
                (member,) = members_for(opened, shard_id)
                request_id = dependency.request.request_uid
                attempt = stable_id("attempt", run_id, request_id, 1)
                key = semantic_digest(
                    "batch-member-key-v1", [run_id, request_id, attempt]
                )
                assert (
                    member.position,
                    member.request_uid,
                    member.attempt_id,
                    member.member_key,
                ) == (ordinal, request_id, attempt, key)
                crosswalk = opened.repository.connection.execute(
                    "SELECT position,attempt_id FROM batch_members "
                    "WHERE run_id=? AND batch_uid=?",
                    (run_id, shard_id),
                )
                assert [tuple(row) for row in crosswalk] == [(0, attempt)]
                payload = opened.store.read(member.payload)
                row = opened.store.read(shard.input)
                prefix = f'{{"key":"{key}","request":'.encode("ascii")
                assert row == prefix + payload + b"}\n"
                assert row.count(b"\n") == 1

        before_context_check = _v15_store_snapshot(store)
        guard.setattr(GeminiAdapter, "__init__", _deny_v15_effect)
        with monkeypatch.context() as stock_limits:
            stock_limits.setattr(
                gemini_batch_transport, "batch_context", original_context
            )
            with pytest.raises(
                IntegrityError, match="^Gemini Batch context differs from its seal$"
            ):
                preparation.open_prepared_run(run_id, store=store, spec=spec).close()
        assert _v15_store_snapshot(store) == before_context_check

    extra = shards[-1].model_copy(
        update={"ordinal": 2, "shard_id": stable_id("native-batch-shard", run_id, 2)}
    )
    with Repository(store) as repository, repository.transaction():
        receipt = put(repository, run_id, extra)
        register(repository, run_id, receipt)
        connection = repository.connection
        connection.execute(
            "INSERT INTO batches(run_id,batch_uid,state,provider,mode,membership_sha256,created_at) "
            "VALUES (?,?,'prepared','gemini','batch_native',?,?)",
            (run_id, extra.shard_id, extra.membership_sha256, utc_now()),
        )
        connection.execute(
            "INSERT INTO batch_preparations VALUES (?,?,?,?,?)",
            (
                run_id,
                extra.shard_id,
                extra.ordinal,
                receipt.sha256,
                canonical_bytes(extra).decode(),
            ),
        )
    with ReadOnlyRepository(store) as inspection:
        connection = inspection.connection
        assert inspection.get_run(run_id).manifest_sha256 == bytes_digest(seal)
        assert tuple(
            rows(inspection, "batch_preparations", run_id, GeminiBatchShardV1)
        ) == (*shards, extra)
        for table, column in (
            ("batch_members", "batch_uid"),
            ("batch_prepared_members", "shard_id"),
        ):
            assert [
                row[0]
                for row in connection.execute(
                    f"SELECT {column} FROM {table} WHERE run_id=? ORDER BY {column}",
                    (run_id,),
                )
            ] == sorted(shard.shard_id for shard in shards)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        database_after_append = tuple(connection.iterdump())
    assert fixed.read_bytes() == seal
    files_after_append = _durable_v12_bytes(store)

    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    with pytest.raises(
        IntegrityError, match="^Gemini Batch preparation contains an unsealed shard$"
    ):
        preparation.open_prepared_run(run_id, store=store, spec=spec).close()
    with ReadOnlyRepository(store) as inspection:
        assert tuple(inspection.connection.iterdump()) == database_after_append
    assert _durable_v12_bytes(store) == files_after_append


def test_gemini_v15_reopen_rejects_overfull_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_batch_compatibility import _durable_v12_bytes, _edit_v12_row

    from judgmentllm.batch_models import BatchMemberV1
    from judgmentllm.providers.gemini import GeminiAdapter

    spec, store, run_id = batch_preparation_case(tmp_path), tmp_path / "store", "001"
    _use_gemini_member_limit(monkeypatch, BatchLimitsV1(max_members=1))
    native_batch.prepare_batch(spec, store=store, run_id=run_id)
    with preparation.open_prepared_run(run_id, store=store, spec=spec) as opened:
        first, second = tuple(
            rows(opened.repository, "batch_preparations", run_id, GeminiBatchShardV1)
        )
        assert (first.member_count, second.member_count) == (1, 1)
        (original_first,) = members_for(opened, first.shard_id)
        (original_second,) = members_for(opened, second.shard_id)
        assert (original_first.position, original_second.position) == (0, 1)
    original_files = _durable_v12_bytes(store)

    moved = BatchMemberV1.model_validate(
        original_second.model_dump() | {"shard_id": first.shard_id}
    )
    with Repository(store) as repository:
        connection = repository.connection
        with repository.transaction():
            # Both sides of the composite member FK move in the same transaction.
            connection.execute("PRAGMA defer_foreign_keys=ON")
            receipt = put(repository, run_id, moved)
            register(repository, run_id, receipt)
            _edit_v12_row(
                repository,
                "batch_members_no_update",
                "UPDATE batch_members SET batch_uid=?,position=? "
                "WHERE run_id=? AND batch_uid=? AND attempt_id=?",
                (first.shard_id, 1, run_id, second.shard_id, moved.attempt_id),
            )
            _edit_v12_row(
                repository,
                "batch_prepared_members_immutable_update",
                "UPDATE batch_prepared_members SET shard_id=?,record_json=?,receipt_sha256=? "
                "WHERE run_id=? AND shard_id=? AND member_key=?",
                (
                    first.shard_id,
                    canonical_bytes(moved).decode(),
                    receipt.sha256,
                    run_id,
                    second.shard_id,
                    moved.member_key,
                ),
            )
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert tuple(
            rows(repository, "batch_preparations", run_id, GeminiBatchShardV1)
        ) == (first, second)
        assert [
            tuple(row)
            for row in connection.execute(
                "SELECT position,attempt_id FROM batch_members "
                "WHERE run_id=? AND batch_uid=? ORDER BY position",
                (run_id, first.shard_id),
            )
        ] == [(0, original_first.attempt_id), (1, moved.attempt_id)]
        assert [
            (row[0], BatchMemberV1.model_validate_json(row[1]))
            for row in connection.execute(
                "SELECT position,record_json FROM batch_prepared_members "
                "WHERE run_id=? AND shard_id=? ORDER BY position",
                (run_id, first.shard_id),
            )
        ] == [(0, original_first), (1, moved)]
        database_after_fault = tuple(connection.iterdump())
    files_after_fault = _durable_v12_bytes(store)
    assert all(
        files_after_fault[path] == raw
        for path, raw in original_files.items()
        if path != "registry.sqlite3"
    )

    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    monkeypatch.setattr(GeminiAdapter, "__init__", _deny_v15_effect)
    with pytest.raises(
        IntegrityError, match="^Gemini Batch shard exceeds the sealed member limit$"
    ):
        preparation.open_prepared_run(run_id, store=store, spec=spec).close()
    with ReadOnlyRepository(store) as repository:
        assert tuple(repository.connection.iterdump()) == database_after_fault
    assert _durable_v12_bytes(store) == files_after_fault


@pytest.mark.parametrize("fault", ["member-row", "retained-shard"])
def test_gemini_v15_reopen_rejects_changed_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from test_batch_compatibility import _edit_v12_row

    from judgmentllm.batch_models import BatchMemberV1

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    native_batch.prepare_batch(spec, store=store, run_id="001")
    with Repository(store) as repository:
        if fault == "member-row":
            original = repository.connection.execute(
                "SELECT record_json FROM batch_prepared_members WHERE run_id='001' AND position=0"
            ).fetchone()[0]
            member = BatchMemberV1.model_validate_json(original)
            forged = member.model_copy(update={"row_bytes": member.row_bytes + 1})
            receipt = put(repository, "001", forged)
            register(repository, "001", receipt)
            _edit_v12_row(
                repository,
                "batch_prepared_members_immutable_update",
                "UPDATE batch_prepared_members SET record_json=?,receipt_sha256=? WHERE run_id='001' AND position=0",
                (canonical_bytes(forged).decode(), receipt.sha256),
            )
        else:
            (shard,) = tuple(
                rows(repository, "batch_preparations", "001", GeminiBatchShardV1)
            )
            assert shard.input.relative_path is not None
            (repository.run_directory("001") / shard.input.relative_path).write_bytes(
                b"unsealed\n"
            )
    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    with pytest.raises(
        IntegrityError,
        match="row differs" if fault == "member-row" else "content verification",
    ):
        preparation.open_prepared_run("001", store=store)


@pytest.mark.parametrize("fault", ["retry-parent", "capture-lost", "shard-run-id"])
def test_gemini_v15_reopen_rejects_incompatible_sealed_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from test_batch_compatibility import _durable_v12_bytes, _edit_v12_row

    from judgmentllm.batch_models import BatchMemberV1
    from judgmentllm.providers.gemini import GeminiAdapter

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    native_batch.prepare_batch(spec, store=store, run_id="001")
    with Repository(store) as repository:
        fixed = repository.run_directory("001") / "manifest.json"
        seal = fixed.read_bytes()
        assert repository.get_run("001").manifest_sha256 == bytes_digest(seal)
        connection = repository.connection
        if fault == "shard-run-id":
            (shard,) = rows(repository, "batch_preparations", "001", GeminiBatchShardV1)
            forged_shard = GeminiBatchShardV1.model_validate(
                shard.model_dump() | {"run_id": "other"}
            )
            receipt = put(repository, "001", forged_shard)
            register(repository, "001", receipt)
            _edit_v12_row(
                repository,
                "batch_preparations_immutable_update",
                "UPDATE batch_preparations SET record_json=?,receipt_sha256=? "
                "WHERE run_id='001' AND shard_id=? AND ordinal=?",
                (
                    canonical_bytes(forged_shard).decode(),
                    receipt.sha256,
                    shard.shard_id,
                    shard.ordinal,
                ),
            )
            assert tuple(
                rows(repository, "batch_preparations", "001", GeminiBatchShardV1)
            ) == (forged_shard,)
            message = "Gemini Batch shard identity differs from the source plan"
        else:
            first, sibling = connection.execute(
                "SELECT record_json,receipt_sha256 FROM batch_prepared_members "
                "WHERE run_id='001' ORDER BY position"
            ).fetchall()
            member = BatchMemberV1.model_validate_json(first[0])
            if fault == "retry-parent":
                assert member.parent_receipt_sha256 is None
                forged = member.model_copy(update={"parent_receipt_sha256": sibling[1]})
                message = "Gemini Batch attempt identity differs from the source plan"
            else:
                assert member.payload.relative_path is not None
                payload = member.payload.model_copy(update={"relative_path": None})
                forged = member.model_copy(update={"payload": payload})
                message = "Gemini Batch bytes or capture differ from the seal"
            receipt = put(repository, "001", forged)
            register(repository, "001", receipt)
            _edit_v12_row(
                repository,
                "batch_prepared_members_immutable_update",
                "UPDATE batch_prepared_members SET record_json=?,receipt_sha256=? "
                "WHERE run_id='001' AND position=0",
                (canonical_bytes(forged).decode(), receipt.sha256),
            )
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        database_after_fault = tuple(connection.iterdump())
    assert fixed.read_bytes() == seal

    files_after_fault = _durable_v12_bytes(store)
    monkeypatch.setattr(Repository, "__init__", _deny_v15_effect)
    monkeypatch.setattr(ExecutorOwnership, "__init__", _deny_v15_effect)
    if fault == "shard-run-id":
        monkeypatch.setattr(GeminiAdapter, "__init__", _deny_v15_effect)
    with pytest.raises(IntegrityError) as denied:
        preparation.open_prepared_run("001", store=store).close()
    assert str(denied.value) == message
    with ReadOnlyRepository(store) as inspection:
        assert tuple(inspection.connection.iterdump()) == database_after_fault
    assert _durable_v12_bytes(store) == files_after_fault


@pytest.mark.parametrize("fault", ["row-bytes", "early-shard"])
def test_gemini_v15_reconstructs_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from judgmentllm import gemini_batch_transport
    from judgmentllm.preparation import batch

    spec, store = batch_preparation_case(tmp_path), tmp_path / "store"
    compile_member = gemini_batch_transport.compile_member
    first = True

    def change_once(
        *args: Any, **kwargs: Any
    ) -> gemini_batch_transport.GeminiCompiledMember:
        nonlocal first
        compiled = compile_member(*args, **kwargs)
        if first:
            first = False
            return replace(compiled, row=b" " + compiled.row)
        return compiled

    def force_early_shard(*args: Any, **kwargs: Any) -> tuple[int, int, str]:
        def split(_limits: object, members: int, _size: int, _row_size: int) -> bool:
            return members > 0

        with monkeypatch.context() as patch:
            patch.setattr(batch, "starts_shard", split)
            return preseal(*args, **kwargs)

    preseal = batch.preseal_batches
    if fault == "row-bytes":
        monkeypatch.setattr(gemini_batch_transport, "compile_member", change_once)
    else:
        monkeypatch.setattr(batch, "preseal_batches", force_early_shard)
    message = "row differs" if fault == "row-bytes" else "shard boundary differs"
    with pytest.raises(IntegrityError, match=message):
        preparation.prepare_run(spec, store=store, run_id="001")
    with ReadOnlyRepository(store) as inspection:
        assert inspection.get_run("001").manifest_sha256 is None
        assert not (inspection.run_directory("001") / "manifest.json").exists()
