"""Offline production byte commitments without synthetic execution authority."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
from base64 import b64encode
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from gemini_batch_sdk_probe import StreamTrace, streamed_fixture
from gemini_fixture import case, wire_for
from transport_contract import (
    assert_frozen_reconstruction_and_subset_lineage,
    assert_probe_selection_does_not_claim_serving_model_support,
    assert_protected_templates_limits_and_mutation_guard,
)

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
from judgmentllm.config import ExecutionSpec, GenerationSpec, PromptSpecV3, RunSpecV3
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
from judgmentllm.models import PairTask, ResponseItem
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.hashing import (
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.planning import PlannedRequest, plan_record
from judgmentllm.preparation import RequestDependency
from judgmentllm.providers import ParsedResponse
from judgmentllm.providers.gemini_response import _generate_content_output, _usage
from judgmentllm.reasoning import ReasoningSpec
from judgmentllm.results import PairwiseResult, RubricResult
from judgmentllm.service_tiers import ServiceQualificationScope
from judgmentllm.transport import TransportIntegrityError, _contract, physical_identity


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
            "cache off",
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
            r"generation\.reasoning",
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
            "private fixture",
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
    rows = _batch_rows(tmp_path)
    probe = Path(__file__).resolve().with_name("gemini_batch_sdk_probe.py")
    # The cold interpreter inherits only system launcher and locale settings.
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "LANG", "LC_ALL")
        if key in os.environ
    }
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(probe)],
        input=rows,
        capture_output=True,
        cwd=tmp_path,
        env=env,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert result.stdout == b""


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
