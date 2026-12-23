"""Complete engine-generated offline plans and independently sealable proposals."""

from __future__ import annotations

# pyright: reportPrivateUsage=false
import importlib.metadata
import json
from pathlib import Path
from typing import Any, Literal, cast

from judgmentllm.config import (
    GenerationSpec,
    InputSpec,
    RunSpecV3,
    validate_run_spec_json,
)
from judgmentllm.google_sdk import GOOGLE_SDK_RUNTIME, GOOGLE_WIRE_RUNTIME
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.planning import stable_id
from judgmentllm.preparation import open_prepared_run, prepare_run
from judgmentllm.qualification import _immutable, _source_commit
from judgmentllm.study.admission import candidate_context, study_generation
from judgmentllm.study.definitions import (
    CONTRASTS,
    EXTENSION_CAPS,
    HOLISTIC,
    MODELS,
    PACKAGE_G_MODELS,
    PACKAGE_G_NATIVE_ADMISSION,
    STUDY_VERSION,
    SUITES,
    TRAIT9,
    configuration,
    library,
    source_inventory,
    study_route,
)
from judgmentllm.study.records import (
    Case,
    Eligibility,
    Price,
    Proposal,
    Selection,
    SuiteName,
)
from judgmentllm.transport import physical_identity


def suite_selections(suite: SuiteName) -> tuple[Selection, ...]:
    if suite == PACKAGE_G_NATIVE_ADMISSION:
        return tuple(
            Selection(
                provider=cast(Any, provider),
                model=model,
                scenario=cast(Literal["grouped_scores", "cj"], scenario),
                tier=tier,
                trait_id=trait,
                package_g=True,
            )
            for provider, model, tier in PACKAGE_G_MODELS
            for scenario, trait in (("grouped_scores", None), ("cj", "support"))
        )
    selections: list[Selection] = []
    for provider, model in MODELS:
        if suite in {"reasoning_comparison", "temperature_acceptance"}:
            if suite == "temperature_acceptance" and provider != "openai":
                continue
            for scenario in ("grouped_scores", "cj"):
                for condition in (
                    ("A", "B") if suite == "reasoning_comparison" else ("T0", "T1")
                ):
                    selections.append(
                        Selection(
                            provider=cast(Any, provider),
                            model=model,
                            scenario=cast(Any, scenario),
                            tier="standard_only" if provider == "anthropic" else "flex",
                            trait_id=HOLISTIC if scenario == "cj" else None,
                            control_condition=cast(Any, condition),
                        )
                    )
            continue
        if suite == "native_pilot":
            tier = "standard_only" if provider == "anthropic" else "flex"
            cases = [
                ("grouped_scores", None, False),
                ("grouped_explanations", None, False),
                ("independent_scores", TRAIT9, False),
                ("independent_explanations", TRAIT9, False),
                ("cj", TRAIT9, False),
                ("cj", HOLISTIC, False),
                ("cj", HOLISTIC, True),
            ]
            tiers = (tier,)
        elif suite == "tier_feasibility":
            if provider == "anthropic":
                continue
            cases = [("grouped_scores", None, False), ("cj", HOLISTIC, False)]
            tiers = (
                ("default", "flex", "fast")
                if provider == "openai"
                else ("standard", "flex", "priority")
            )
        else:
            raise ValueError("Unknown study suite")
        for tier in tiers:
            for scenario, trait, reverse in cases:
                selections.append(
                    Selection(
                        provider=cast(Any, provider),
                        model=model,
                        scenario=cast(Any, scenario),
                        tier=tier,
                        trait_id=trait,
                        reversed=reverse,
                    )
                )
    return tuple(selections)


def selected_configuration(
    package: Path,
    selection: Selection,
    account_scope: str = "study-account-unbound",
    capture: Literal["full", "minimal"] = "full",
) -> tuple[str, RunSpecV3]:
    """Extend a source-verified original without changing its library identity."""
    identity, spec = configuration(
        package,
        selection.provider,
        selection.model,
        selection.scenario,
        selection.tier,
        account_scope,
        capture,
    )
    if selection.package_g:
        root = package.resolve() / "package-g"
        inputs = {
            "responses.jsonl": "1d32cfd42d3d211a043c69fe15a7a05a6c0bfe385a2de10f86b8174cb820bef4",
            "pairs.jsonl": "011dd8c26874fe392229066f825f793bdb662a7c754a4cb358bb2038b0c4fb16",
        }
        if root.is_symlink() or any(
            (root / name).is_symlink()
            or bytes_digest((root / name).read_bytes()) != digest
            for name, digest in inputs.items()
        ):
            raise ValueError("Package G admission source bytes differ")
        spec.input = InputSpec(path=root / "responses.jsonl", format="jsonl")
        spec.execution.tier = None
        if selection.scenario == "cj":
            spec.pairs = InputSpec(path=root / "pairs.jsonl", format="jsonl")
            spec.criteria = [row for row in spec.criteria if row.trait_id == "support"]
        identity = "package-g-native-" + bytes_digest(
            canonical_bytes({"original_configuration_id": identity, "inputs": inputs})
        )
        spec.output_path = Path("study-output") / identity
    if selection.control_condition is not None:
        generation: dict[str, Any] = {
            "max_output_tokens": EXTENSION_CAPS[selection.scenario]
        }
        if selection.control_condition != "A":
            generation["reasoning"] = {"effort": CONTRASTS[selection.model]}
        if selection.control_condition == "T1":
            generation["temperature"] = 0.2
        spec.generation = GenerationSpec.model_validate(generation)
        identity = "study-control-config-" + bytes_digest(
            canonical_bytes(
                {
                    "control_configuration_version": 1,
                    "original_configuration_id": identity,
                    "selection": selection,
                    "generation": generation,
                }
            )
        )
        spec.output_path = Path("study-output") / identity
    if selection.reversed:
        spec.pairs = InputSpec(
            path=package.resolve() / "sources/cj/pairs_reversal_demo.jsonl"
        )
    return identity, spec


def prepare(
    spec: RunSpecV3, source: str, store: Path, run_id: str, *, package_g: bool = False
) -> Any:
    _, _, sdk, version, _ = study_route(spec.provider, package_g=package_g)
    if importlib.metadata.version(sdk) != version:
        raise ValueError("Pinned candidate SDK differs")
    context = candidate_context(spec, source, package_g=package_g)
    from judgmentllm.planning import CapabilityProfile

    profile = CapabilityProfile(
        modes=("live",),
        grouped=True,
        explanations=True,
        ties=False,
        generation=study_generation(spec, context.scope),
    )
    if (store / "registry.sqlite3").exists():
        return open_prepared_run(
            run_id,
            spec=spec,
            store=store,
            transport_context=context,
            capabilities=profile,
        )
    return prepare_run(
        spec,
        store=store,
        run_id=run_id,
        transport_context=context,
        capabilities=profile,
    )


def request_for(prepared: Any, selection: Selection | None = None) -> Any:
    for dep in prepared.iter_request_dependencies():
        request = dep.request
        if selection is not None and (
            (
                selection.trait_id is not None
                and request.trait_ids != (selection.trait_id,)
            )
            or (
                request.response is not None
                and request.response.item_id
                != ("001" if selection.package_g else "essay_demo_001")
            )
        ):
            continue
        identity = physical_identity(
            prepared.manifest.run_id,
            request.request_uid,
            stable_id("attempt", prepared.manifest.run_id, request.request_uid, 1),
        )
        yield prepared.prepare_transport_attempt(dep, identity)


def build_proposal(
    package: Path,
    directory: Path,
    suite: SuiteName,
    *,
    account_scope: str = "study-account-unbound",
    eligibilities: tuple[Eligibility, ...] = (),
    prices: tuple[Price, ...] = (),
    proofs: Path | None = None,
    capture: Literal["full", "minimal"] = "full",
) -> Proposal:
    """No credential access. Unknown account/pricing produces a blocked proposal."""
    source = _source_commit()
    for kind in ("rubric", "cj"):
        source_inventory(package, kind)
    if (eligibilities or prices) and proofs is None:
        raise ValueError("Independent account/price proofs are required before sealing")
    directory = directory.resolve()
    root = Path(__file__).resolve().parents[3]
    if directory.is_relative_to(root):
        raise ValueError("Proposals must be outside the tracked checkout")
    directory.mkdir(parents=True, exist_ok=False)
    calls: list[Case] = []
    for index, selection in enumerate(suite_selections(suite)):
        _, _, _, sdk_version, api_version = study_route(
            selection.provider, package_g=bool(selection.package_g)
        )
        config_id, spec = selected_configuration(
            package,
            selection,
            account_scope,
            capture,
        )
        case_id = f"case-{index + 1:02d}"
        run_id = stable_id(
            "study-run", source, suite, config_id, selection.model_dump(mode="json")
        )
        with prepare(
            spec,
            source,
            directory / "preparation" / case_id,
            run_id,
            package_g=bool(selection.package_g),
        ) as prepared:
            wires = list(request_for(prepared, selection))
            if len(wires) != 1:
                raise ValueError(
                    "Pilot selection must identify exactly one physical request"
                )
            wire = wires[0]
            transport = wire.transport_commitment
            output = wire.output_commitment
            identity = transport.identity
            policy = output.service_policy
            assert policy is not None and spec.generation is not None
            price = next(
                (
                    p
                    for p in prices
                    if p.selection == selection and p.account_scope == account_scope
                ),
                None,
            )
            eligibility = next(
                (
                    e
                    for e in eligibilities
                    if e.selection == selection and e.account_scope == account_scope
                ),
                None,
            )
            raw_spec = canonical_bytes(spec)
            calls.append(
                Case(
                    case_id=case_id,
                    configuration_id=config_id,
                    selection=selection,
                    run_id=run_id,
                    request_uid=wire.request_uid,
                    task_ids=wire.task_ids,
                    attempt_id=identity.attempt_id,
                    submission_id=identity.submission_id,
                    correlation_id=identity.correlation_id,
                    specification_json=raw_spec.decode(),
                    specification_sha256=bytes_digest(raw_spec),
                    request_body_utf8=wire.payload.decode(),
                    payload_sha256=wire.payload_sha256,
                    prompt_sha256=wire.prompt_sha256,
                    schema_sha256=bytes_digest(output.schema_text.encode()),
                    projection_sha256=bytes_digest(canonical_bytes(output.projection)),
                    transport_sha256=transport.commitment_sha256,
                    dependency_sha256=wire.dependency_sha256,
                    features=output.selection.features,
                    sdk_version=sdk_version,
                    api_version=api_version,
                    mechanism=transport.mechanism,
                    account_scope=account_scope,
                    max_output_tokens=cast(int, spec.generation.max_output_tokens),
                    operation_deadline_seconds=policy.operation_deadline_seconds,
                    eligibility=eligibility,
                    price=price,
                    reserved_usd=None
                    if price is None
                    else price.reservation(32768, 8192),
                    blockers=(
                        ()
                        if eligibility
                        else ("account_native_tier_and_token_bounds_unknown",)
                    )
                    + (() if price else ("account_prices_unknown",)),
                )
            )
    count, dollars, seconds = SUITES[suite]
    from decimal import Decimal

    if all(not c.blockers for c in calls):
        from judgmentllm.study.execution import _verify_proofs

        assert proofs is not None
        for case in calls:
            _verify_proofs(case, proofs, credentials=False)
            if case.reserved_usd is None or case.reserved_usd > Decimal(dollars):
                raise ValueError(
                    "Suite ceiling cannot cover a complete per-call reservation"
                )

    proposal = Proposal(
        suite=suite,
        source_commit=source,
        study_version=STUDY_VERSION,
        max_calls=count,
        ceiling_usd=Decimal(dollars),
        elapsed_seconds=seconds,
        calls=tuple(calls),
        status="blocked" if any(c.blockers for c in calls) else "sealed",
        capture=capture,
    )
    _immutable(directory / "proposal.json", canonical_bytes(proposal))
    _immutable(directory / "proposal.sha256", (proposal.digest + "\n").encode())
    return proposal


def load_proposal(directory: Path, digest: str) -> Proposal:
    path = directory / "proposal.json"
    if path.is_symlink():
        raise ValueError("Proposal cannot be a symlink")
    proposal = Proposal.model_validate_json(path.read_bytes())
    if (
        proposal.digest != digest
        or path.read_bytes() != canonical_bytes(proposal)
        or (directory / "proposal.sha256").read_text().strip() != digest
        or proposal.source_commit != _source_commit()
    ):
        raise ValueError("Proposal/source commitment differs")
    if tuple(c.selection for c in proposal.calls) != suite_selections(proposal.suite):
        raise ValueError("Proposal scope/order differs")
    for index, case in enumerate(proposal.calls):
        expected_run = stable_id(
            "study-run",
            proposal.source_commit,
            proposal.suite,
            case.configuration_id,
            case.selection.model_dump(mode="json"),
        )
        if case.case_id != f"case-{index + 1:02d}" or case.run_id != expected_run:
            raise ValueError("Case or physical run identity differs")
        package_g = bool(case.selection.package_g)
        _, _, sdk, version, _ = study_route(
            case.selection.provider, package_g=package_g
        )
        if importlib.metadata.version(sdk) != version:
            raise ValueError("Pinned SDK differs")
        spec = validate_run_spec_json(case.specification_json)
        assert isinstance(spec, RunSpecV3)
        assert spec.prompt.file is not None
        identity, expected = selected_configuration(
            spec.prompt.file.parents[3],
            case.selection,
            case.account_scope,
            proposal.capture,
        )
        if identity != case.configuration_id or canonical_bytes(
            spec
        ) != canonical_bytes(expected):
            raise ValueError("Sealed study source/configuration differs")
        with prepare(
            spec,
            proposal.source_commit,
            directory / "preparation" / case.case_id,
            case.run_id,
            package_g=package_g,
        ) as prepared:
            matching = list(request_for(prepared, case.selection))
            if len(matching) != 1:
                raise ValueError("Sealed selection differs")
            verify_wire(case, matching[0])
    return proposal


def verify_wire(case: Case, wire: Any) -> None:
    output = wire.output_commitment
    identity = wire.transport_commitment.identity
    scope = output.scope
    endpoint, _, sdk, _, api = study_route(
        case.selection.provider, package_g=bool(case.selection.package_g)
    )
    runtime = getattr(wire.transport_commitment, "google_wire_runtime", None)
    modern_google = case.selection.provider == "gemini" and bool(
        case.selection.package_g
    )
    if runtime != (GOOGLE_WIRE_RUNTIME if modern_google else None):
        raise ValueError("Case SDK wire runtime differs")
    if (
        scope.provider,
        scope.model,
        scope.endpoint,
        scope.sdk_package,
        GOOGLE_SDK_RUNTIME if modern_google else scope.sdk_version,
        scope.api_version,
        api,
        output.service_policy.account_scope,
        wire.generation.max_output_tokens,
    ) != (
        case.selection.provider,
        case.selection.model,
        endpoint,
        sdk,
        case.sdk_version,
        None if case.selection.provider == "openai" else case.api_version,
        case.api_version,
        case.account_scope,
        case.max_output_tokens,
    ):
        raise ValueError("Case model/endpoint/SDK/account/output-cap scope differs")
    if (
        identity.run_id,
        identity.attempt_id,
        identity.submission_id,
        identity.correlation_id,
        bytes_digest(output.schema_text.encode()),
        bytes_digest(canonical_bytes(output.projection)),
        output.selection.features,
        wire.transport_commitment.mechanism,
    ) != (
        case.run_id,
        case.attempt_id,
        case.submission_id,
        case.correlation_id,
        case.schema_sha256,
        case.projection_sha256,
        case.features,
        case.mechanism,
    ):
        raise ValueError("Case identity/schema/feature commitment differs")
    if (
        wire.payload,
        wire.payload_sha256,
        wire.prompt_sha256,
        wire.request_uid,
        wire.task_ids,
        wire.dependency_sha256,
        wire.transport_commitment.commitment_sha256,
    ) != (
        case.request_body_utf8.encode(),
        case.payload_sha256,
        case.prompt_sha256,
        case.request_uid,
        case.task_ids,
        case.dependency_sha256,
        case.transport_sha256,
    ):
        raise ValueError("Prepared request differs from the sealed case")


def full_plan(package: Path, output: Path, source: str) -> dict[str, object]:
    """All 50 configurations: original synthetic inputs; reversal is separate."""
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, Any]] = []
    entries = library(package)
    for config_id, scenario, spec, main in entries:
        with prepare(
            spec,
            source,
            output / "preparation" / config_id,
            stable_id("study-preview", source, config_id),
        ) as prepared:
            for wire in request_for(prepared):
                commitment = wire.output_commitment
                rows.append(
                    {
                        "configuration_id": config_id,
                        "scenario": scenario,
                        "main_selection": main,
                        "model": spec.model,
                        "tier": spec.execution.tier,
                        "request_uid": wire.request_uid,
                        "task_ids": list(wire.task_ids),
                        "payload_sha256": wire.payload_sha256,
                        "prompt_sha256": wire.prompt_sha256,
                        "schema_sha256": bytes_digest(commitment.schema_text.encode()),
                        "projection_sha256": bytes_digest(
                            canonical_bytes(commitment.projection)
                        ),
                        "files": {
                            "00.payload.json": wire.payload.decode(),
                            "00.prompt.txt": prepared.render(
                                prepared.dependency_for_request(wire.request_uid)
                            ).text,
                            "00.schema.json": commitment.schema_text,
                            "00.projection.json": canonical_bytes(
                                commitment.projection
                            ).decode(),
                        },
                    }
                )
    _immutable(
        output / "requests.jsonl",
        b"".join(canonical_bytes(row) + b"\n" for row in rows),
    )
    result: dict[str, object] = {
        "configurations": len(entries),
        "main_selections": sum(entry[3] for entry in entries),
        "requests": len(rows),
        "rubric_requests_per_essay_per_model": 26,
        "cj_requests_per_pair_per_model": 13,
        "reversal_audit_included": False,
        "source_commit": source,
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
