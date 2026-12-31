"""Offline command-line tools backed by the public library functions."""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal, cast

import typer
from pydantic import TypeAdapter, ValidationError
from typer._click.types import Tuple as ClickTuple

from judgmentllm import __version__, project_runs, project_storage
from judgmentllm._auth import _select_providers  # pyright: ignore[reportPrivateUsage]
from judgmentllm._lifecycle_store import load_resume_spec
from judgmentllm.auth import credential_status
from judgmentllm.batch_cli import register_commands as _register_batch_commands
from judgmentllm.cache_advisory import CacheAdvisoryReport
from judgmentllm.cli_controls import (
    LifecycleGroup,
    ProjectRunCommand,
    _AuthStatusReport,  # pyright: ignore[reportPrivateUsage]
    decisions_progress,
    diagnostic,
    fail,
    live_progress,
    perform,
    present_auth_status,
    progress,
    select_scoring_receipt,
    terminal_progress_enabled,
)
from judgmentllm.config import (
    ORIGINAL_LIVE_ROUTES,
    RunSpecV2,
    RunSpecV3,
    RunSpecV4,
    load_run_spec,
)
from judgmentllm.decisions.handoff import DecisionsDeliveryKind
from judgmentllm.decisions.records import DecisionsPreparationBindingV1
from judgmentllm.execution.live_retry_selection import LiveResearchID
from judgmentllm.installed_identity import (
    read_installed_identity,
    read_managed_installation,
)
from judgmentllm.lifecycle import (
    LifecycleError,
    MockExecutionOptions,
    RetrySelection,
    RunPage,
    RunStatus,
    RunSummary,
    _get_run_status,  # pyright: ignore[reportPrivateUsage]
    _run_config,  # pyright: ignore[reportPrivateUsage]
    backup_managed_store,
    cancel_run,
    decisions_retry_eligibility,
    estimate_run,
    export_managed_preparation,
    export_run_provenance,
    export_run_results,
    get_managed_storage,
    get_run,
    grouped_decisions_preparation_identity,
    initialize_managed_store,
    list_runs,
    managed_decisions_retry,
    open_decisions_results,
    prepare_grouped_decisions,
    prepare_managed_generative_live,
    prepare_original_live,
    prove_grouped_decisions_preparation,
    publish_decisions_results,
    read_decisions_results,
    resume_run,
    retry_decisions,
    start_grouped_decisions,
    sync_managed_scoring_receipts,
    validate_inputs,
    verify_managed_backup,
)
from judgmentllm.models import StrictModel
from judgmentllm.native_batch import export_batch_provenance
from judgmentllm.native_capabilities import ExecutionCapabilitiesV1
from judgmentllm.planning import validate_run
from judgmentllm.prepared_preview import (
    preview_original_batch_request,
    preview_original_live_request,
    preview_prepared_request,
)
from judgmentllm.preview import preview_prompt
from judgmentllm.prompts import init_template, list_templates
from judgmentllm.providers.openai_cli import (
    register_commands as _register_openai_commands,
)
from judgmentllm.scoring_control import ScoringRunId

app = typer.Typer(
    name="judgmentllm",
    cls=LifecycleGroup,
    help="Assessment preparation and durable local execution lifecycle.",
    add_completion=False,
    no_args_is_help=False,
)
templates_app = typer.Typer(
    help="List, initialize, and preview text templates offline."
)
app.add_typer(templates_app, name="templates")

_register_batch_commands(app)

_SCORING_RECEIPT_PROGRESS = (
    "openai-decisions-grouped-rubric-scoring-receipt-progress-v1"
)
_BOUND_START_PROGRESS = "openai-decisions-grouped-rubric-bound-start-progress-v1"


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool, typer.Option("--version", help="Show the package version.", is_eager=True)
    ] = False,
    capabilities: Annotated[
        bool,
        typer.Option(
            "--capabilities", help="List optional CLI protocol identifiers as JSON."
        ),
    ] = False,
) -> None:
    """Show package information and available options."""
    if version:
        typer.echo(f"judgmentllm {__version__}")
        raise typer.Exit()
    if capabilities:
        protocols = (
            [_SCORING_RECEIPT_PROGRESS, _BOUND_START_PROGRESS, "decisions-progress-v1"]
            if os.name == "posix"
            else []
        )
        protocols.extend(
            (
                "openai-responses-original-wave-wait-v1",
                "openai-responses-study-batch-capacity-v1",
                "openai-responses-wave-retry-v1",
                "openai-responses-wave-retry-wait-v1",
                "anthropic-messages-expiration-retry-v1",
                "anthropic-messages-wave-retry-wait-v1",
                "anthropic-messages-original-wave-wait-v1",
                "anthropic-messages-study-capacity-v1",
                "anthropic-messages-original-only-v1",
                "anthropic-messages-original-audit-v1",
                "batch-retry-request-uid-file-v1",
                "managed-native-batch-retry-v1",
                "managed-execution-controls-v1",
                "managed-native-batch-openai-cancel-v1",
                "managed-native-batch-anthropic-cancel-v1",
                "bound-openai-independent-choice-v1",
                "decisions-saved-run-v1",
                "decisions-verified-delivery-v1",
                "decisions-retry-selection-v1",
                "managed-decisions-retry-v1",
                "generative-original-live-v1",
                "managed-generative-live-retry-v1",
            )
        )
        if project_storage.supported():
            protocols.extend(
                (
                    project_storage.PROJECT_PROTOCOL,
                    project_storage.BATCH_ADMISSION_PROTOCOL,
                    project_storage.ORDINARY_PROJECT_CLAIM_PROTOCOL,
                )
            )
        typer.echo(json.dumps(protocols))
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


@templates_app.command("list")
def templates_list() -> None:
    """List the bundled prompt presets."""
    for template in list_templates():
        typer.echo(f"{template.preset}\t{template.description}")


@templates_app.command("init")
def templates_init(
    preset: Annotated[str, typer.Option(help="Built-in preset name.")],
    output: Annotated[
        Path, typer.Option(help="New template file; existing files are preserved.")
    ],
) -> None:
    """Copy a preset to an editable text file."""
    try:
        init_template(preset, output)
    except (ValueError, OSError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(str(output))


class _CachePreviewReport(CacheAdvisoryReport):
    pricing_guidance: str = (
        "Cached reads use the cached-input rate. New cache writes can be charged "
        "even without a later hit. Cost is unknown without complete, consistent "
        "provider usage and applicable model and tier rates."
    )


@templates_app.command("preview")
def templates_preview(
    config: Annotated[Path, typer.Option(help="YAML/JSON run configuration.")],
    item_id: Annotated[str | None, typer.Option(help="Rubric response ID.")] = None,
    trait_id: Annotated[
        str | None, typer.Option("--trait", help="Trait identifying the request group.")
    ] = None,
    pair_uid: Annotated[
        str | None, typer.Option(help="Scheduled pair occurrence ID.")
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit one version-1 control object with exact prompt metadata.",
        ),
    ] = False,
    prepared: Annotated[
        bool,
        typer.Option("--prepared", help="Inspect exact prepared artifacts offline."),
    ] = False,
    store: Annotated[
        Path | None,
        typer.Option(
            "--store", help="Intended run store for the prepared storage estimate."
        ),
    ] = None,
) -> None:
    """Show a rendered prompt, prepared request, or explicit-cache report offline."""
    if prepared:
        perform(
            lambda: preview_prepared_request(
                config,
                item_id=item_id,
                trait_id=trait_id,
                pair_uid=pair_uid,
                store=store,
            )
        )
        return
    if json_output:

        def operation():
            spec = load_run_spec(config)
            rendered = preview_prompt(
                spec, item_id=item_id, trait_id=trait_id, pair_uid=pair_uid
            )
            for issue in validate_run(spec).issues:
                if issue.severity == "warning":
                    diagnostic(
                        issue.code,
                        "Review the prompt preflight diagnostics; no provider qualification was inferred.",
                    )
            if isinstance(rendered, CacheAdvisoryReport):
                return _CachePreviewReport.model_validate(rendered.model_dump())
            return rendered

        perform(operation)
        return
    spec = None
    try:
        spec = load_run_spec(config)
        rendered = preview_prompt(
            spec, item_id=item_id, trait_id=trait_id, pair_uid=pair_uid
        )
        for issue in validate_run(spec).issues:
            if issue.severity == "warning":
                typer.echo(f"Warning [{issue.code}]: {issue.message}", err=True)
        if isinstance(rendered, CacheAdvisoryReport):
            report = _CachePreviewReport.model_validate(rendered.model_dump())
            typer.echo(report.model_dump_json(indent=2))
        elif isinstance(spec, (RunSpecV2, RunSpecV3)):
            typer.echo(rendered.text.encode("utf-8"), nl=False)
        else:
            typer.echo(rendered.text)
    except LifecycleError as error:
        if spec is None:
            raise
        if spec.cache_policy_version == 3:
            message = "Explicit cache preview could not be prepared."
        elif isinstance(spec, RunSpecV4) or (spec.provider, spec.execution.mode) == (
            "gemini",
            "batch_native",
        ):
            message = error.message
        else:
            raise
        typer.echo(f"Error: {message}", err=True)
        raise typer.Exit(2) from None
    except (ValueError, OSError) as error:
        message = (
            "Invalid configuration or prompt selection."
            if spec is None or isinstance(spec, (RunSpecV2, RunSpecV3))
            else str(error)
        )
        typer.echo(f"Error: {message}", err=True)
        raise typer.Exit(2) from error


runs_app = typer.Typer(help="Inspect durable local runs without contacting providers.")
results_app = typer.Typer(help="Publish and reopen immutable local result exports.")
app.add_typer(runs_app, name="runs")
app.add_typer(results_app, name="results")
auth_app = typer.Typer(help="Inspect credential configuration strictly offline.")
app.add_typer(auth_app, name="auth")

ConfigOption = Annotated[
    Path, typer.Option("--config", help="YAML/JSON run configuration.")
]
StoreOption = Annotated[
    Path | None, typer.Option("--store", help="Local runtime store.")
]
RunOption = Annotated[
    str, typer.Option("--run", help="Original run ID or absolute run directory.")
]
HandoffRunOption = Annotated[str, typer.Option("--run", help="Original run ID.")]
JsonOption = Annotated[
    bool, typer.Option("--json", help="Emit one version-1 JSON control object.")
]
MockLedgerOption = Annotated[
    Path | None, typer.Option("--mock-ledger", help="Original mock acceptance ledger.")
]
MockFixtureOption = Annotated[
    Path | None,
    typer.Option("--mock-fixture", help="Strict synthetic scenario document."),
]
MockNoRetrievalOption = Annotated[
    bool,
    typer.Option(
        "--mock-no-retrieval", help="Disable authoritative mock observation retrieval."
    ),
]
MockNoReconciliationOption = Annotated[
    bool,
    typer.Option(
        "--mock-no-reconciliation",
        help="Disable authoritative mock submission reconciliation.",
    ),
]


@app.command("installed-identity")
def installed_identity(
    managed: Annotated[
        bool,
        typer.Option(help="Verify the installed payload and loaded managed runtime."),
    ] = False,
    json_output: JsonOption = False,
) -> None:
    """Report installed build identity and offline named Batch audit compatibility."""
    if managed:
        perform(read_managed_installation)
    else:
        perform(read_installed_identity)


@app.command("capabilities")
def execution_capabilities(json_output: JsonOption = False) -> None:
    """Report the installed public execution contract without contacting providers."""

    def contract() -> ExecutionCapabilitiesV1:
        value = ExecutionCapabilitiesV1()
        if project_storage.supported():
            value = value.model_copy(
                update={
                    "features": (
                        *value.features,
                        project_storage.PROJECT_PROTOCOL,
                        project_storage.BATCH_ADMISSION_PROTOCOL,
                        project_storage.ORDINARY_PROJECT_CLAIM_PROTOCOL,
                    )
                }
            )
        return value

    perform(contract)


@auth_app.command("status")
def auth_status(
    require: Annotated[
        list[str] | None,
        typer.Option(
            "--require",
            help="Required provider IDs; repeat or use comma-separated lowercase IDs.",
        ),
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Inspect documented credential sources without verifying credentials or model access."""

    def operation() -> _AuthStatusReport:
        required = _select_providers(
            tuple(member for value in (require or ()) for member in value.split(","))
        )
        statuses = credential_status()
        return _AuthStatusReport(
            providers=statuses,
            required_providers=required,
            requirements_met=all(
                row.status in {"configured", "not_required"}
                for row in statuses
                if row.provider in required
            ),
        )

    perform(operation, present=present_auth_status)


def _mock(
    ledger: Path | None,
    fixture: Path | None,
    no_retrieval: bool,
    no_reconciliation: bool,
) -> MockExecutionOptions | None:
    if (
        ledger is None
        and fixture is None
        and not no_retrieval
        and not no_reconciliation
    ):
        return None
    return MockExecutionOptions(
        ledger_path=ledger,
        fixture_path=fixture,
        retrieval_available=not no_retrieval,
        reconciliation_available=not no_reconciliation,
    )


@app.command("validate")
def validate_command(
    config: ConfigOption,
    exhaustive_rendering: Annotated[
        bool, typer.Option(help="Render every actual request during validation.")
    ] = False,
    json_output: JsonOption = False,
) -> None:
    """Validate all local sources without provider submission."""
    perform(
        lambda: validate_inputs(config, exhaustive_rendering=exhaustive_rendering),
        validation=True,
    )


@app.command("plan")
def plan_command(
    config: ConfigOption,
    json_output: JsonOption = False,
    preparation_binding: Annotated[
        bool,
        typer.Option(
            help="Include the resolved V4 route and exact configuration SHA-256."
        ),
    ] = False,
    store: StoreOption = None,
) -> None:
    """Count exact tasks/requests and retain unknown token or price estimates."""
    perform(
        lambda: estimate_run(
            config, include_preparation_binding=preparation_binding, store=store
        )
    )


@app.command("run")
def run_command(
    config: ConfigOption,
    store: StoreOption = None,
    mock_ledger: MockLedgerOption = None,
    mock_fixture: MockFixtureOption = None,
    mock_no_retrieval: MockNoRetrievalOption = False,
    mock_no_reconciliation: MockNoReconciliationOption = False,
    json_output: JsonOption = False,
    scoring_receipt: Annotated[
        bool,
        typer.Option(
            "--scoring-receipt", help="Use the closed scoring receipt view with --json."
        ),
    ] = False,
    progress_jsonl: Annotated[
        bool,
        typer.Option(
            "--progress-jsonl",
            help="Stream OpenAI Decisions rubric live and grouped bulk-live progress "
            "on POSIX stderr with --json. Progress with a scoring receipt requires grouping.",
        ),
    ] = False,
    run_id: Annotated[
        str | None,
        typer.Option("--run", help="Unused caller-selected Decisions run ID."),
    ] = None,
    progress_v2: Annotated[
        bool,
        typer.Option(
            "--decisions-progress",
            help="Stream common Decisions progress to a draining stderr pipe.",
        ),
    ] = False,
) -> None:
    """Run live or managed bulk-live. Production bulk-live supports requests_per_minute only."""
    if scoring_receipt and not json_output:
        fail("usage", "--scoring-receipt requires --json.")
        return
    if progress_jsonl and not json_output:
        fail("usage", "--progress-jsonl requires --json.")
        return
    if progress_v2 and (not json_output or progress_jsonl):
        fail("usage", "--decisions-progress requires --json and its own stream.")
        return
    on_mode = select_scoring_receipt() if scoring_receipt else None
    if scoring_receipt and run_id is not None:
        try:
            TypeAdapter(ScoringRunId).validate_python(run_id, strict=True)
        except ValidationError:
            fail(
                "validation", "--scoring-receipt requires a UUIDv4 hexadecimal run ID."
            )
            return

    def operation() -> RunSummary:
        from judgmentllm._lifecycle_store import discover_store

        spec = load_run_spec(config)
        public = store if store is not None else discover_store(None, spec)
        if (
            not scoring_receipt
            and mock_ledger is None
            and mock_fixture is None
            and not mock_no_retrieval
            and not mock_no_reconciliation
            and isinstance(spec, RunSpecV3)
            and (spec.provider, spec.endpoint) in ORIGINAL_LIVE_ROUTES
            and spec.execution.mode in {"live", "bulk_live"}
            and not spec.execution.original_only
            and project_runs.uses_project_storage(public, ordinary_eligible=True)
        ):
            prepared = project_runs.prepare(
                public,
                run_id,
                config,
                {"automatic_retry": False},
                build=lambda source, catalog, identifier: (
                    prepare_managed_generative_live(
                        source, run_id=identifier, store=catalog
                    )
                ),
                reopen=lambda catalog, identifier: _get_run_status(
                    identifier, store=catalog, control_preflight=True
                ),
            )
            with project_runs.pinned_operation(
                public, prepared.run_id, sends=True
            ) as catalog:
                return resume_run(
                    prepared.run_id,
                    store=catalog,
                    progress=progress,
                    progress_jsonl=live_progress
                    if terminal_progress_enabled() or progress_jsonl
                    else None,
                    expected_manifest_sha256=prepared.generative_run.source_manifest_sha256
                    if prepared.generative_run is not None
                    else None,
                )
        if (
            isinstance(spec, RunSpecV4)
            and spec.provider != "mock"
            and spec.execution.mode in {"live", "bulk_live"}
            and mock_ledger is None
            and mock_fixture is None
            and not mock_no_retrieval
            and not mock_no_reconciliation
            and project_runs.uses_project_storage(public, ordinary_eligible=True)
        ):
            if scoring_receipt and spec.task_kind != "rubric":
                raise LifecycleError(
                    "validation", "Scoring receipts require a rubric specification."
                )
            if on_mode is not None:
                on_mode(spec.execution.mode)
            prepared = project_runs.prepare(
                public,
                run_id,
                config,
                _decisions_project_controls(),
                build=_build_project_decisions,
                reopen=lambda root, identifier: _get_run_status(
                    identifier, store=root, control_preflight=True
                ),
            )
            if prepared.preparation is None:
                raise project_storage.unavailable()
            with project_runs.pinned_operation(
                public, prepared.run_id, sends=True
            ) as catalog:
                return start_grouped_decisions(
                    prepared.run_id,
                    store=catalog,
                    preparation_seal=prepared.preparation.source_manifest_sha256,
                    progress=progress,
                    progress_jsonl=live_progress
                    if progress_jsonl and os.name == "posix"
                    else None,
                    decisions_progress=decisions_progress
                    if progress_v2 or terminal_progress_enabled()
                    else None,
                )
        project_runs.require_public_launch(public, run_id)
        with project_runs.ordinary_preparation_store(public, run_id) as selected:
            return _run_config(
                config,
                store=selected,
                progress=progress,
                mock=_mock(
                    mock_ledger, mock_fixture, mock_no_retrieval, mock_no_reconciliation
                ),
                on_mode=on_mode,
                progress_jsonl=live_progress
                if terminal_progress_enabled()
                or progress_jsonl
                and (not scoring_receipt or os.name == "posix")
                else None,
                grouped_progress_only=scoring_receipt,
                run_id=run_id,
                decisions_progress=decisions_progress if progress_v2 else None,
            )

    perform(operation, processing=True)


@runs_app.command("resume", cls=ProjectRunCommand)
@app.command("resume", cls=ProjectRunCommand)
def resume_command(
    run: RunOption,
    store: StoreOption = None,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config", help="Original compatible specification, when required."
        ),
    ] = None,
    use_frozen_snapshot: Annotated[
        bool,
        typer.Option(
            help="Explicitly authorize original verified full-capture snapshots."
        ),
    ] = False,
    retry_task: Annotated[
        list[str] | None,
        typer.Option(
            "--retry-task",
            help="Explicit member task ID; repeat within one original request.",
        ),
    ] = None,
    retry_id: Annotated[
        str | None,
        typer.Option(
            "--retry-id",
            help="Stable retry-operation ID; required with task selection.",
        ),
    ] = None,
    allow_completed: Annotated[
        bool, typer.Option(help="Authorize selected previously completed tasks.")
    ] = False,
    mock_ledger: MockLedgerOption = None,
    mock_fixture: MockFixtureOption = None,
    mock_no_retrieval: MockNoRetrievalOption = False,
    mock_no_reconciliation: MockNoReconciliationOption = False,
    json_output: JsonOption = False,
    expected_manifest_sha256: Annotated[
        str | None,
        typer.Option("--expected-seal", help="Seal from the saved run reference."),
    ] = None,
    max_new_requests: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Pause an original-only live run after at most this many new admissions.",
        ),
    ] = None,
    progress_jsonl: Annotated[
        bool,
        typer.Option(
            "--progress-jsonl",
            help="Stream generative live progress to a draining stderr pipe.",
        ),
    ] = False,
    progress_v2: Annotated[
        bool,
        typer.Option(
            "--decisions-progress",
            help="Stream common Decisions progress to a draining stderr pipe.",
        ),
    ] = False,
) -> None:
    """Recover original work or execute a durably authorized exact subset retry."""
    if progress_jsonl and (not json_output or progress_v2):
        fail("usage", "--progress-jsonl requires --json and its own stream.")
        return
    if progress_v2 and not json_output:
        fail("usage", "--decisions-progress requires --json.")
        return

    def operation() -> RunSummary:
        if retry_task and retry_id is None:
            raise LifecycleError("usage", "--retry-task requires --retry-id.")
        if not retry_task and (retry_id is not None or allow_completed):
            raise LifecycleError(
                "usage", "--retry-id and --allow-completed require --retry-task."
            )
        retry = (
            RetrySelection(
                task_ids=tuple(retry_task),
                operation_id=retry_id,
                allow_completed=allow_completed,
            )
            if retry_task and retry_id is not None
            else None
        )
        return resume_run(
            run,
            store=store,
            spec=load_resume_spec(config, run, store) if config is not None else None,
            use_frozen_snapshot=use_frozen_snapshot,
            retry=retry,
            progress=progress,
            expected_manifest_sha256=expected_manifest_sha256,
            max_new_requests=max_new_requests,
            progress_jsonl=live_progress
            if progress_jsonl or terminal_progress_enabled()
            else None,
            decisions_progress=decisions_progress if progress_v2 else None,
            mock=_mock(
                mock_ledger, mock_fixture, mock_no_retrieval, mock_no_reconciliation
            ),
        )

    perform(operation, processing=True)


def _decisions_project_controls(
    identity: str | None = None,
    binding: DecisionsPreparationBindingV1 | None = None,
) -> dict[str, object]:
    return {
        "preparation_identity": identity,
        "binding": binding.model_dump(mode="json") if binding is not None else None,
    }


def _build_project_decisions(
    config: Path,
    catalog: Path,
    identifier: str,
    *,
    identity: str | None = None,
    expected: DecisionsPreparationBindingV1 | None = None,
) -> RunStatus:
    from judgmentllm.persistence.authority import directory_uses_authority
    from judgmentllm.persistence.hashing import bytes_digest

    if not directory_uses_authority(catalog):
        initialize_managed_store(store=catalog)
    staged = (
        expected.model_copy(update={"config_sha256": bytes_digest(config.read_bytes())})
        if expected is not None
        else None
    )
    return prepare_grouped_decisions(
        config,
        run_id=identifier,
        store=catalog,
        preparation_identity=identity,
        expected_binding=staged,
    )


@runs_app.command("prepare")
def runs_prepare(
    config: ConfigOption,
    run: Annotated[str, typer.Option("--run", help="Caller-selected new run ID.")],
    store: Annotated[Path, typer.Option("--store", help="Local runtime store.")],
    preparation_identity: Annotated[
        str | None,
        typer.Option(help="Saved public identity from runs prepare-identity."),
    ] = None,
    json_output: JsonOption = False,
    expect_provider: Annotated[
        str | None, typer.Option(help="Expected provider from the preparation binding.")
    ] = None,
    expect_endpoint: Annotated[
        str | None, typer.Option(help="Expected endpoint from the preparation binding.")
    ] = None,
    expect_config_sha256: Annotated[
        str | None,
        typer.Option(
            help="Expected configuration SHA-256. Supply all three expectations together."
        ),
    ] = None,
    automatic_retry: Annotated[
        bool,
        typer.Option(help="Opt in to supported managed generative automatic retries."),
    ] = False,
) -> None:
    """Prepare eligible Decisions or generative scoring offline."""
    guarded = any(
        value is not None
        for value in (expect_provider, expect_endpoint, expect_config_sha256)
    )

    def prepare_at(source: Path, root: Path, identifier: str) -> RunStatus:
        if not guarded and preparation_identity is None:
            spec = load_run_spec(source)
            if isinstance(spec, RunSpecV3) and spec.execution.original_only:
                if automatic_retry:
                    raise LifecycleError(
                        "usage",
                        "Original-only preparations do not support automatic retry.",
                    )
                return prepare_original_live(source, run_id=identifier, store=root)
            if isinstance(spec, RunSpecV3) and spec.execution.mode in {
                "live",
                "bulk_live",
            }:
                return prepare_managed_generative_live(
                    source,
                    run_id=identifier,
                    store=root,
                    automatic_retry=automatic_retry,
                )
        if automatic_retry:
            raise LifecycleError(
                "usage",
                "Automatic retry requires a managed generative live preparation.",
            )
        binding = (
            DecisionsPreparationBindingV1.model_validate(
                dict(
                    provider=expect_provider,
                    endpoint=expect_endpoint,
                    config_sha256=expect_config_sha256,
                )
            )
            if guarded
            else None
        )
        return prepare_grouped_decisions(
            source,
            run_id=identifier,
            store=root,
            preparation_identity=preparation_identity,
            expected_binding=binding,
        )

    def operation() -> RunStatus:
        if (
            not guarded
            and preparation_identity is None
            and project_runs.uses_project_storage(store)
        ):
            spec = load_run_spec(config)
            if (
                isinstance(spec, RunSpecV3)
                and (spec.provider, spec.endpoint) in ORIGINAL_LIVE_ROUTES
                and spec.execution.mode in {"live", "bulk_live"}
                and not spec.execution.original_only
            ):
                return project_runs.prepare(
                    store,
                    run,
                    config,
                    {"automatic_retry": automatic_retry},
                    build=prepare_at,
                    reopen=lambda root, identifier: _get_run_status(
                        identifier, store=root, control_preflight=True
                    ),
                )
        spec = load_run_spec(config)
        if (
            isinstance(spec, RunSpecV4)
            and spec.provider != "mock"
            and project_runs.uses_project_storage(store, ordinary_eligible=True)
        ):
            binding = (
                DecisionsPreparationBindingV1.model_validate(
                    dict(
                        provider=expect_provider,
                        endpoint=expect_endpoint,
                        config_sha256=expect_config_sha256,
                    )
                )
                if guarded
                else None
            )
            if automatic_retry:
                raise LifecycleError(
                    "usage", "Automatic retry requires generative live preparation."
                )
            if binding is not None and (
                binding.provider != spec.provider or binding.endpoint != spec.endpoint
            ):
                raise LifecycleError(
                    "validation",
                    "The supplied configuration does not match its preparation binding.",
                )
            return project_runs.prepare(
                store,
                run,
                config,
                _decisions_project_controls(preparation_identity, binding),
                expected_config_sha256=binding.config_sha256 if binding else None,
                build=lambda source, root, identifier: _build_project_decisions(
                    source,
                    root,
                    identifier,
                    identity=preparation_identity,
                    expected=binding,
                ),
                reopen=lambda root, identifier: _get_run_status(
                    identifier, store=root, control_preflight=True
                ),
            )
        with project_runs.ordinary_preparation_store(store, run) as catalog:
            return prepare_at(config, catalog, run)

    perform(operation, inspect_on_error=not guarded)


class ProjectFind(StrictModel):
    location: project_storage.ProjectLocation | None


class BatchProjectSelection(StrictModel):
    original: str | None
    selection: str | None


class ProjectList(StrictModel):
    runs: tuple[project_storage.ProjectLocation, ...]
    next_cursor: str | None = None


class OrdinaryProjectClaim(StrictModel):
    store: str


@runs_app.command("project-claim-ordinary")
def claim_ordinary_project(
    store: Annotated[Path, typer.Option("--store", help="New ordinary run location.")],
    run: HandoffRunOption,
    existing_store: Annotated[
        bool, typer.Option("--existing-store", hidden=True)
    ] = False,
    json_output: JsonOption = False,
) -> None:
    """Claim an ordinary destination before a compatible client stages inputs."""

    perform(
        lambda: OrdinaryProjectClaim(
            store=str(
                project_storage.claim_ordinary_store(
                    store, run, fresh=not existing_store
                )
            )
        ),
        inspect_on_error=False,
    )


class ProjectRunPage(RunPage):
    project_runs: tuple[project_storage.ProjectLocation, ...]
    project_inventory_unavailable: bool = False


@runs_app.command("project-reserve")
def reserve_project(
    store: Annotated[Path, typer.Option("--store")],
    run: HandoffRunOption,
    reference: Annotated[Path | None, typer.Option("--reference")] = None,
    existing_only: Annotated[
        bool, typer.Option("--existing-only", hidden=True)
    ] = False,
    expected_original: Annotated[
        str | None, typer.Option("--expected-original", hidden=True)
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Reserve private staging for a selected local project run."""
    perform(
        lambda: project_runs.reserve_preparation(
            store,
            run,
            reference=reference,
            existing_only=existing_only,
            expected_original=expected_original,
            owner="rubric"
            if run == "rubric"
            else "pairwise"
            if run == "pairwise"
            else "cli",
        ),
        inspect_on_error=False,
    )


@runs_app.command("project-find")
def find_project(
    store: Annotated[Path, typer.Option("--store")],
    run: HandoffRunOption,
    for_batch_preparation: Annotated[
        bool, typer.Option("--for-batch-preparation", hidden=True)
    ] = False,
    json_output: JsonOption = False,
) -> None:
    """Find local original preparation state without executing it."""

    def resolve() -> ProjectFind | BatchProjectSelection:
        if for_batch_preparation:
            selected = project_storage.preparation_selection(store, run)
            return BatchProjectSelection(
                original=selected.original,
                selection=selected.token() if selected.original is None else None,
            )
        return ProjectFind(location=project_storage.lookup(store, run, verified=True))

    perform(resolve, inspect_on_error=False)


@runs_app.command("project-reference")
def find_project_reference(
    reference: Annotated[Path, typer.Option("--reference")],
    preparing: Annotated[bool, typer.Option("--preparing")] = False,
    json_output: JsonOption = False,
) -> None:
    """Resolve an explicitly saved project reference through the local registry."""
    perform(
        lambda: ProjectFind(
            location=project_storage.lookup_reference(reference, preparing=preparing)
        ),
        inspect_on_error=False,
    )


@runs_app.command("project-publish")
def publish_project(
    store: Annotated[Path, typer.Option("--store")],
    run: HandoffRunOption,
    catalog: Annotated[Path, typer.Option("--catalog")],
    original_run: Annotated[str, typer.Option("--original-run")],
    json_output: JsonOption = False,
) -> None:
    """Verify the original seal and finish the project reference."""
    perform(
        lambda: project_runs.publish_sealed(store, run, catalog, original_run),
        inspect_on_error=False,
    )


@runs_app.command("project-attach")
def attach_project(
    store: Annotated[Path, typer.Option("--store")],
    run: HandoffRunOption,
    original: Annotated[str, typer.Option("--original")],
    reference: Annotated[Path | None, typer.Option("--reference")] = None,
    json_output: JsonOption = False,
) -> None:
    """Attach a new reference to an explicitly selected verified local original."""
    perform(
        lambda: project_runs.attach_original(original, store, run, reference),
        inspect_on_error=False,
    )


@runs_app.command("project-delete")
def delete_project(
    original: Annotated[str, typer.Option("--original")],
    expected_seal: Annotated[str, typer.Option("--expected-seal")],
    json_output: JsonOption = False,
) -> None:
    """Explicitly delete captured private run data and keep a retirement record."""
    perform(
        lambda: project_runs.delete_original(original, expected_seal),
        inspect_on_error=False,
    )


@runs_app.command("project-renew")
def renew_project(
    original: Annotated[str, typer.Option("--original")],
    expected_seal: Annotated[str, typer.Option("--expected-seal")],
    json_output: JsonOption = False,
) -> None:
    """Authorize a fresh project slot after deliberately retiring its saved original."""
    perform(
        lambda: project_storage.renew_retired_slot(original, expected_seal),
        inspect_on_error=False,
    )


@runs_app.command("project-list")
def list_project(
    store: StoreOption = None,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 1000,
    cursor: Annotated[str | None, typer.Option()] = None,
    json_output: JsonOption = False,
) -> None:
    """List local project run bindings, including pending preparations."""

    def operation() -> ProjectList:
        rows, next_cursor = project_storage.page(
            project_storage.inventory(store), store, limit, cursor
        )
        return ProjectList(runs=rows, next_cursor=next_cursor)

    perform(operation, inspect_on_error=False)


@runs_app.command("prepare-identity")
def runs_prepare_identity(
    run: Annotated[str, typer.Option("--run", help="Caller-selected new run ID.")],
    store: Annotated[Path, typer.Option("--store", help="Local runtime store.")],
    json_output: JsonOption = False,
) -> None:
    """Issue a public identity before prepare, initializing the local store if needed."""

    def operation() -> StrictModel:
        from judgmentllm.persistence.authority import directory_uses_authority

        with project_runs.preparation_identity_store(store, run) as (catalog, fresh):
            if fresh and not directory_uses_authority(catalog):
                catalog.parent.mkdir(mode=0o700, exist_ok=True)
                initialize_managed_store(store=catalog)
            return grouped_decisions_preparation_identity(run, store=catalog)

    perform(operation)


@runs_app.command("preparation-proof", cls=ProjectRunCommand)
def runs_preparation_proof(
    run: Annotated[str, typer.Option("--run", help="Original prepared run ID.")],
    store: Annotated[
        Path, typer.Option("--store", help="Original local runtime store.")
    ],
    preparation_identity: Annotated[
        str,
        typer.Option(help="Public identity saved before the original prepare call."),
    ],
    json_output: JsonOption = False,
) -> None:
    """Verify the original accepted local preparation without writing or dispatching."""
    perform(
        lambda: prove_grouped_decisions_preparation(
            run, store=store, preparation_identity=preparation_identity
        )
    )


@runs_app.command("start", cls=ProjectRunCommand)
def runs_start(
    run: Annotated[str, typer.Option("--run", help="Original prepared run ID.")],
    store: Annotated[
        Path, typer.Option("--store", help="Original local runtime store.")
    ],
    preparation_seal: Annotated[
        str | None,
        typer.Option(
            help="Check the original source_manifest_sha256. Optional for OpenAI rubric runs."
        ),
    ] = None,
    max_new_requests: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Pause an original-only live run after at most this many new admissions.",
        ),
    ] = None,
    json_output: JsonOption = False,
    progress_jsonl: Annotated[
        bool,
        typer.Option(
            "--progress-jsonl",
            help="Stream grouped OpenAI Decisions rubric live and bulk-live progress "
            "on POSIX stderr with --json.",
        ),
    ] = False,
    progress_v2: Annotated[
        bool,
        typer.Option(
            "--decisions-progress",
            help="Stream common Decisions progress to a draining stderr pipe.",
        ),
    ] = False,
) -> None:
    """Start or recover an eligible preparation in its original store."""
    if progress_jsonl and not json_output:
        fail("usage", "--progress-jsonl requires --json.")
        return
    if progress_v2 and (not json_output or progress_jsonl):
        fail("usage", "--decisions-progress requires --json and its own stream.")
        return

    def operation() -> RunSummary:
        status = _get_run_status(run, store=store, control_preflight=True)
        if status.generative_run is not None:
            if progress_v2:
                raise LifecycleError(
                    "usage", "Use --progress-jsonl for a generative run."
                )
            return resume_run(
                run,
                store=store,
                expected_manifest_sha256=(
                    preparation_seal or status.generative_run.source_manifest_sha256
                ),
                max_new_requests=max_new_requests,
                progress=progress,
                progress_jsonl=live_progress
                if progress_jsonl or terminal_progress_enabled()
                else None,
            )
        if max_new_requests is not None:
            raise LifecycleError(
                "usage", "The new-request limit requires an original-only live run."
            )
        return start_grouped_decisions(
            run,
            store=store,
            preparation_seal=preparation_seal,
            progress=progress,
            progress_jsonl=live_progress
            if progress_jsonl and os.name == "posix"
            else None,
            decisions_progress=decisions_progress
            if progress_v2 or terminal_progress_enabled()
            else None,
        )

    perform(operation, processing=True)


@runs_app.command("live-retry", cls=ProjectRunCommand)
def runs_live_retry(
    run: RunOption,
    store: Annotated[Path, typer.Option(help="Original managed run store.")],
    inspect: Annotated[
        bool, typer.Option(help="Inspect verified eligibility offline.")
    ] = False,
    action: Annotated[
        Literal["retry", "new", "resume", "outcome"], typer.Option()
    ] = "retry",
    assessment: Annotated[
        list[str] | None,
        typer.Option(
            click_type=ClickTuple([str, str]),
            metavar="ITEM TRAIT",
            help="Direct assessment item and trait IDs. Repeat for a complete group.",
        ),
    ] = None,
    item_id: Annotated[
        list[str] | None,
        typer.Option(help="Direct assessment item ID. Pair each with a trait."),
    ] = None,
    trait: Annotated[
        list[str] | None,
        typer.Option(help="Direct assessment trait, in the same order as item IDs."),
    ] = None,
    pair_uid: Annotated[
        list[str] | None, typer.Option(help="Comparative occurrence ID.")
    ] = None,
    selection_file: Annotated[
        Path | None, typer.Option(help="Bounded-read UTF-8 JSONL research IDs.")
    ] = None,
    deadline_seconds: Annotated[float | None, typer.Option(min=0.001)] = None,
    page_size: Annotated[int, typer.Option(min=1, max=4096)] = 256,
    cursor: Annotated[str | None, typer.Option()] = None,
    operation_id: Annotated[
        str | None, typer.Option(help="Saved live retry operation ID for outcome.")
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Inspect, retry, resume, or read a saved generative live retry operation."""
    import asyncio
    from collections.abc import Iterator

    from pydantic import RootModel

    from judgmentllm._lifecycle_store import status_repository
    from judgmentllm.execution.live_retry_selection import (
        LiveResearchID,
        inspect_live_retry,
        saved_live_retry_outcome,
    )
    from judgmentllm.execution.managed_live import advance_managed_live_retry
    from judgmentllm.lifecycle import (  # pyright: ignore[reportPrivateUsage]
        _close_adapter,  # pyright: ignore[reportPrivateUsage]
        _managed_live_adapter,  # pyright: ignore[reportPrivateUsage]
        _managed_live_spec,  # pyright: ignore[reportPrivateUsage]
    )
    from judgmentllm.persistence.authority_repository import AuthorityRepository

    root = store.resolve()
    selectors = bool(
        assessment or item_id or trait or pair_uid or selection_file is not None
    )
    if (
        (inspect and action != "retry")
        or (not inspect and cursor is not None)
        or (operation_id is not None and (inspect or action != "outcome"))
        or (action in {"resume", "outcome"} and selectors)
        or (selection_file is not None and (assessment or item_id or trait or pair_uid))
        or (pair_uid and (assessment or item_id or trait))
        or (assessment and (item_id or trait))
        or len(item_id or []) != len(trait or [])
    ):
        fail("usage", "Use one research selector and the appropriate retry action.")
        return

    def identities() -> Iterator[LiveResearchID]:
        if selection_file is not None:
            with selection_file.open("rb") as source:
                while raw := source.readline(65537):
                    if len(raw) > 65536:
                        raise LifecycleError(
                            "validation", "A live retry selector row exceeds 64 KiB."
                        )
                    yield LiveResearchID.model_validate_json(raw)
        elif pair_uid is not None:
            for uid in pair_uid:
                yield LiveResearchID(pair_uid=uid)
        else:
            # ClickTuple yields one pair per occurrence. Typer's list annotation
            # sets multiple=True and delegates value conversion to ClickTuple.
            pairs = (
                cast(list[tuple[str, str]], assessment)
                if assessment is not None
                else zip(item_id or [], trait or [], strict=True)
            )
            for item, criterion in pairs:
                yield LiveResearchID(item_id=item, trait=criterion)

    def operation() -> RootModel[dict[str, object]]:
        with status_repository(root) as repository:
            if not isinstance(repository, AuthorityRepository):
                raise LifecycleError(
                    "unsupported_capability",
                    "This saved run supports original continuation only.",
                )
            if inspect:
                return RootModel(
                    inspect_live_retry(
                        repository,
                        run,
                        identities() if selectors else None,
                        page_size=page_size,
                        cursor=cursor,
                    )
                )
            if action == "outcome":
                return RootModel(
                    saved_live_retry_outcome(repository, run, operation_id=operation_id)
                )

        async def advance():
            async with asyncio.timeout(deadline_seconds):
                spec, seal, _ = _managed_live_spec(root, run)
                adapter = _managed_live_adapter(spec)
                try:
                    if action == "outcome":
                        raise AssertionError
                    return await advance_managed_live_retry(
                        root,
                        run,
                        adapter,
                        seal=seal,
                        action=action,
                        selection=identities() if selectors else None,
                    )
                finally:
                    await _close_adapter(adapter)

        try:
            finished = asyncio.run(advance())
        except TimeoutError:
            raise LifecycleError(
                "execution",
                "The live retry deadline elapsed. Inspect the saved operation before continuing.",
            ) from None
        with status_repository(root) as repository:
            if not isinstance(repository, AuthorityRepository):
                raise LifecycleError("validation", "The managed live store changed.")
            return RootModel(saved_live_retry_outcome(repository, run, finished))

    perform(operation)


@runs_app.command("preview", cls=ProjectRunCommand)
def runs_preview(
    run: Annotated[str, typer.Option("--run", help="Original prepared run ID.")],
    store: Annotated[Path, typer.Option("--store", help="Original V3 store.")],
    expected_seal: Annotated[
        str | None,
        typer.Option(help="Optionally check the saved generative preparation seal."),
    ] = None,
    item_id: Annotated[str | None, typer.Option(help="Rubric response ID.")] = None,
    trait_id: Annotated[
        str | None, typer.Option("--trait", help="Trait identifying the request group.")
    ] = None,
    pair_uid: Annotated[
        str | None, typer.Option(help="Scheduled pair occurrence ID.")
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Inspect the exact screened payload of a sealed generative preparation."""

    def operation():
        status = _get_run_status(run, store=store, control_preflight=True)
        if status.generative_run is None and expected_seal is not None:
            return preview_original_batch_request(
                run,
                store=store,
                seal=expected_seal,
                item_id=item_id,
                trait_id=trait_id,
                pair_uid=pair_uid,
            )
        if status.generative_run is None:
            raise LifecycleError(
                "validation",
                "Select a prepared live run or provide the original Batch seal.",
            )
        return preview_original_live_request(
            run,
            store=store,
            seal=expected_seal or status.generative_run.source_manifest_sha256,
            item_id=item_id,
            trait_id=trait_id,
            pair_uid=pair_uid,
        )

    perform(operation)


@runs_app.command("list")
def runs_list(
    store: StoreOption = None,
    limit: Annotated[
        int,
        typer.Option(help="Maximum number of runs (1 through 1000).", min=1, max=1000),
    ] = 100,
    cursor: Annotated[
        str | None, typer.Option(help="Opaque cursor from the preceding page.")
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """List a bounded page of local runs."""

    def operation() -> StrictModel:
        from judgmentllm._lifecycle_store import discover_store

        root = discover_store(store)
        project_cursor = (
            cursor if cursor is not None and cursor.startswith("projects:") else None
        )
        legacy_cursor = cursor if project_cursor is None else None
        inventory_unavailable = False
        projects: tuple[project_storage.ProjectLocation, ...] = ()
        continuation = None
        if legacy_cursor is None:
            try:
                projects, continuation = project_storage.page(
                    project_storage.inventory(store), store, limit, project_cursor
                )
            except project_storage.ProjectStorageError:
                if project_cursor is not None or not project_storage.legacy_location(
                    root
                ):
                    raise
                inventory_unavailable = True
        if continuation is not None or (
            os.path.lexists(root / project_storage.PROJECT_MARKER)
            or not project_storage.legacy_location(root)
            and not (root / "registry.sqlite3").is_file()
        ):
            return ProjectRunPage(
                runs=(),
                next_cursor=continuation,
                project_runs=projects,
                project_inventory_unavailable=inventory_unavailable,
            )
        if projects and len(projects) == limit:
            # Continue at the end of the project sequence before starting the
            # unchanged legacy keyset traversal.
            return ProjectRunPage(
                runs=(),
                next_cursor=project_storage.cursor_after(store, projects[-1]),
                project_runs=projects,
            )
        legacy = list_runs(
            store=store, limit=limit - len(projects), cursor=legacy_cursor
        )
        if not projects and not inventory_unavailable and cursor is None:
            return legacy
        return ProjectRunPage(
            runs=legacy.runs,
            next_cursor=legacy.next_cursor,
            project_runs=projects,
            project_inventory_unavailable=inventory_unavailable,
        )

    perform(operation)


@runs_app.command("status", cls=ProjectRunCommand)
def runs_status(
    run: RunOption, store: StoreOption = None, json_output: JsonOption = False
) -> None:
    """Inspect durable state; an incomplete or failed run is a successful query."""
    perform(lambda: get_run(run, store=store))


@runs_app.command("cancel", cls=ProjectRunCommand)
def runs_cancel(
    run: RunOption,
    store: StoreOption = None,
    expected_seal: Annotated[
        str | None,
        typer.Option(
            "--expected-seal", help="Original managed run seal for active stop."
        ),
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Stop local scheduling for the saved run."""
    perform(lambda: cancel_run(run, store=store, expected_seal=expected_seal))


@runs_app.command("init")
def runs_init(
    store: Annotated[Path, typer.Option(help="New private managed run directory.")],
    json_output: JsonOption = False,
) -> None:
    """Initialize an empty local directory with the qualified managed runtime."""

    def operation() -> StrictModel:
        with project_runs.initialization_store(store) as catalog:
            return initialize_managed_store(store=catalog)

    perform(operation, inspect_on_error=False)


@runs_app.command("preparation-manifest", cls=ProjectRunCommand)
def runs_preparation_manifest(
    run: HandoffRunOption,
    store: Annotated[Path, typer.Option(help="Original managed run store.")],
    json_output: JsonOption = False,
) -> None:
    """Regenerate the sealed managed preparation manifest offline."""
    perform(
        lambda: export_managed_preparation(run, store=store), inspect_on_error=False
    )


@runs_app.command("sync-scoring-receipts")
def runs_sync_scoring_receipts(
    store: Annotated[Path, typer.Option(help="Original managed run store.")],
    file: Annotated[
        list[str],
        typer.Option(help="Known R scoring receipt name. Repeat for each file."),
    ],
    json_output: JsonOption = False,
) -> None:
    """Synchronize scoring references in the original managed directory."""
    perform(
        lambda: sync_managed_scoring_receipts(store=store, files=tuple(file)),
        inspect_on_error=False,
    )


@runs_app.command("storage")
def runs_storage(
    store: Annotated[
        Path, typer.Option(help="Original managed run store or project folder.")
    ],
    run: Annotated[
        str | None, typer.Option("--run", help="Saved run ID in a multi-run project.")
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Inspect managed storage, retained content and outstanding reservations."""

    def inspect():
        with project_runs.store_operation(store, run) as catalog:
            return get_managed_storage(store=catalog)

    perform(inspect, inspect_on_error=False)


@runs_app.command("backup")
def runs_backup(
    store: Annotated[Path, typer.Option(help="Original managed run store.")],
    destination: Annotated[
        Path, typer.Option(help="Private detached backup directory.")
    ],
    json_output: JsonOption = False,
) -> None:
    """Verify and publish a detached copy of a managed store."""

    def backup():
        with project_runs.store_operation(store) as catalog:
            return backup_managed_store(store=catalog, destination=destination)

    perform(backup, inspect_on_error=False)


@runs_app.command("verify-backup")
def runs_verify_backup(
    destination: Annotated[Path, typer.Option(help="Directory holding the backup.")],
    receipt_sha256: Annotated[
        str, typer.Option(help="Exact saved backup receipt digest.")
    ],
    json_output: JsonOption = False,
) -> None:
    """Verify a pinned backup independently of the active catalog."""
    perform(
        lambda: verify_managed_backup(
            destination=destination, receipt_sha256=receipt_sha256
        ),
        inspect_on_error=False,
    )


@runs_app.command("decisions-eligibility", cls=ProjectRunCommand)
def runs_decisions_eligibility(
    run: HandoffRunOption,
    store: Annotated[Path, typer.Option(help="Original local run store.")],
    handoff_sha256: Annotated[
        str, typer.Option(help="Verified Decisions snapshot digest.")
    ],
    after: Annotated[
        str, typer.Option(help="Last task ID from the preceding page.")
    ] = "",
    limit: Annotated[int, typer.Option(min=1, max=1024)] = 100,
    json_output: JsonOption = False,
) -> None:
    """Inspect retry dispositions for an immutable Decisions cut without dispatch."""
    perform(
        lambda: decisions_retry_eligibility(
            run,
            store=store,
            handoff_sha256=handoff_sha256,
            after=after,
            limit=limit,
        ),
        inspect_on_error=False,
    )


@runs_app.command("retry-decisions", cls=ProjectRunCommand)
def runs_retry_decisions(
    run: HandoffRunOption,
    store: Annotated[Path, typer.Option(help="Original local run store.")],
    operation_id: Annotated[
        str | None,
        typer.Option(help="Saved outcome ID or legacy synthetic selection ID."),
    ] = None,
    handoff_sha256: Annotated[
        str | None, typer.Option(help="Original verified cut digest.")
    ] = None,
    all_eligible: Annotated[
        bool, typer.Option(help="Select all verified eligible members of the cut.")
    ] = False,
    task: Annotated[
        list[str] | None, typer.Option(help="Explicit task ID. Repeat for a subset.")
    ] = None,
    register_only: Annotated[
        bool, typer.Option(help="Persist the selection without dispatch.")
    ] = False,
    config: Annotated[
        Path | None,
        typer.Option(help="Original compatible configuration where required."),
    ] = None,
    mock_fixture: MockFixtureOption = None,
    json_output: JsonOption = False,
    progress_v2: Annotated[
        bool,
        typer.Option(
            "--decisions-progress",
            help="Stream common Decisions progress to a draining stderr pipe.",
        ),
    ] = False,
    inspect: Annotated[
        bool, typer.Option(help="Inspect exact native eligibility offline.")
    ] = False,
    action: Annotated[
        Literal["retry", "new", "resume", "outcome"] | None, typer.Option()
    ] = None,
    assessment: Annotated[
        list[str] | None,
        typer.Option(
            click_type=ClickTuple([str, str]),
            metavar="ITEM TRAIT",
            help="Exact item and trait. Repeat for all members of a group.",
        ),
    ] = None,
    occurrence_id: Annotated[
        list[str] | None, typer.Option(help="Exact saved comparison occurrence.")
    ] = None,
    selection_file: Annotated[
        Path | None, typer.Option(help="Bounded-read UTF-8 JSONL research IDs.")
    ] = None,
    page_size: Annotated[int, typer.Option(min=1, max=4096)] = 256,
    cursor: Annotated[str | None, typer.Option()] = None,
    deadline_seconds: Annotated[float | None, typer.Option(min=0.0)] = None,
) -> None:
    """Inspect native eligibility or advance a saved synthetic Decisions retry."""
    if operation_id is None or action is not None or inspect:
        from pydantic import RootModel

        selectors = sum(
            (bool(assessment), bool(occurrence_id), selection_file is not None)
        )
        if (
            (inspect and action not in (None, "retry"))
            or (not inspect and cursor is not None)
            or (operation_id is not None and action != "outcome")
            or (action in {"resume", "outcome"} and (selectors or all_eligible))
            or selectors > 1
            or (all_eligible and selectors)
            or (progress_v2 and (not json_output or inspect or action == "outcome"))
            or (mock_fixture is not None and (inspect or action == "outcome"))
            or handoff_sha256 is not None
            or task
            or register_only
            or config is not None
        ):
            fail(
                "usage",
                "Use one scientific selector with the appropriate Decisions retry action.",
            )
            return
        perform(
            lambda: RootModel(
                managed_decisions_retry(
                    run,
                    store=store,
                    action=action or "retry",
                    inspect=inspect,
                    selection=_research_selection(
                        assessment, occurrence_id, selection_file
                    )
                    if selectors
                    else None,
                    page_size=page_size,
                    cursor=cursor,
                    operation_id=operation_id,
                    deadline_seconds=deadline_seconds,
                    mock=_mock(None, mock_fixture, False, False),
                    decisions_progress=decisions_progress if progress_v2 else None,
                )
            ),
            inspect_on_error=False,
            command="runs retry-decisions",
        )
        return
    if (
        assessment
        or occurrence_id
        or selection_file is not None
        or cursor is not None
        or deadline_seconds is not None
    ):
        fail(
            "usage",
            "Use the saved-run Decisions retry action for scientific selectors.",
        )
        return
    if progress_v2 and (not json_output or register_only):
        fail("usage", "--decisions-progress requires JSON retry execution.")
        return
    perform(
        lambda: retry_decisions(
            run,
            store=store,
            operation_id=operation_id,
            handoff_sha256=handoff_sha256,
            all_eligible=all_eligible,
            task_ids=tuple(task or ()),
            register_only=register_only,
            spec=load_resume_spec(config, run, store) if config is not None else None,
            mock=_mock(None, mock_fixture, False, False),
            decisions_progress=decisions_progress if progress_v2 else None,
        ),
        processing=not register_only,
    )


def _research_selection(
    assessment: list[str] | None,
    occurrence_id: list[str] | None,
    selection_file: Path | None,
) -> Iterator[LiveResearchID]:
    if selection_file is not None:
        with selection_file.open("rb") as source:
            while raw := source.readline(65537):
                if len(raw) > 65536:
                    raise LifecycleError(
                        "validation", "A retry selector row exceeds 64 KiB."
                    )
                yield LiveResearchID.model_validate_json(raw)
    elif occurrence_id is not None:
        for uid in occurrence_id:
            yield LiveResearchID(pair_uid=uid)
    else:
        for item, trait in cast(list[tuple[str, str]], assessment):
            yield LiveResearchID(item_id=item, trait=trait)


@results_app.command("export", cls=ProjectRunCommand)
def results_export(
    run: RunOption,
    store: StoreOption = None,
    format: Annotated[
        Literal["jsonl", "csv"], typer.Option(help="jsonl or csv.")
    ] = "jsonl",
    view: Annotated[
        Literal["canonical", "r"],
        typer.Option(help="canonical or r; R view requires CSV."),
    ] = "canonical",
    na_string: Annotated[
        str, typer.Option(help="Missing marker for R-compatible CSV only.")
    ] = "NA",
    high_water_mark: Annotated[
        int | None, typer.Option(help="Explicit immutable result snapshot.", min=0)
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Publish recorded attempts, including unsuccessful outcomes, without provider calls."""
    perform(
        lambda: export_run_results(
            run,
            store=store,
            format=format,
            view=view,
            na_string=na_string,
            high_water_mark=high_water_mark,
        )
    )


@results_app.command("provenance", cls=ProjectRunCommand)
def results_provenance(
    run: RunOption,
    store: StoreOption = None,
    bundle_id: Annotated[
        str | None,
        typer.Option(
            help="Verify a saved native Batch or managed live cut in its original store."
        ),
    ] = None,
    settled_audit_sha256: Annotated[
        str | None,
        typer.Option(help="Verify this exact registered settled audit manifest."),
    ] = None,
    include_occurrences: Annotated[
        bool,
        typer.Option(
            help="Include the original sealed V4 Decisions pair presentation schedule."
        ),
    ] = False,
    view: Annotated[
        Literal["original", "cumulative"] | None,
        typer.Option(help="Verified generative live cut."),
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Publish run provenance or reopen a named result cut offline."""
    if bundle_id is None and settled_audit_sha256 is None:
        perform(
            lambda: export_run_provenance(
                run,
                store=store,
                include_occurrences=include_occurrences,
                live_view=view,
            )
        )
    else:

        def reopen():
            if view is not None:
                raise LifecycleError("usage", "--view selects a generative live cut.")
            if include_occurrences:
                raise LifecycleError(
                    "validation",
                    "--include-occurrences cannot be used with --bundle-id",
                )
            if settled_audit_sha256 is None:
                return export_run_provenance(run, store=store, bundle_id=bundle_id)
            return export_batch_provenance(
                run,
                store=store,
                bundle_id=bundle_id,
                settled_audit_sha256=settled_audit_sha256,
            )

        perform(reopen, inspect_on_error=False)


@results_app.command("publish-decisions", cls=ProjectRunCommand)
def results_publish_decisions(
    run: HandoffRunOption,
    store: Annotated[Path, typer.Option(help="Original local run store.")],
    destination: Annotated[
        Path | None,
        typer.Option(
            help="Publish a research cut to a directory outside the active run store."
        ),
    ] = None,
    source_quiescent: Annotated[
        bool,
        typer.Option(
            help="Confirm the selected run and its retained source files will stay quiescent."
        ),
    ] = False,
    json_output: JsonOption = False,
    snapshot: Annotated[
        bool,
        typer.Option(
            "--snapshot",
            help="Publish the current immutable Decisions cut, including partial work.",
        ),
    ] = False,
    cut_id: Annotated[
        str | None, typer.Option(help="Regenerate an exact saved managed cut.")
    ] = None,
    scope: Annotated[
        Literal["original", "cumulative"] | None,
        typer.Option(
            help="Publish the saved original cut or the current cumulative cut.",
        ),
    ] = None,
    recover: Annotated[
        bool, typer.Option(help="Recover the cut bound to the original destination.")
    ] = False,
) -> None:
    """Publish a comparative V5 or settled Decisions rubric cut offline."""
    perform(
        lambda: publish_decisions_results(
            run,
            store=store,
            destination=destination,
            source_quiescent=source_quiescent,
            snapshot=snapshot,
            cut_id=cut_id,
            scope=scope,
            recover=recover,
        )
    )


@results_app.command("open-decisions", cls=ProjectRunCommand)
def results_open_decisions(
    run: HandoffRunOption,
    handoff_sha256: Annotated[
        str, typer.Option(help="Exact digest saved from results publish-decisions.")
    ],
    store: Annotated[
        Path | None, typer.Option(help="Original store for a historical publication.")
    ] = None,
    destination: Annotated[
        Path | None,
        typer.Option(help="Directory holding the separate research export."),
    ] = None,
    json_output: JsonOption = False,
) -> None:
    """Verify a pinned Decisions publication without opening the run registry."""
    perform(
        lambda: open_decisions_results(
            run, store=store, handoff_sha256=handoff_sha256, destination=destination
        )
    )


@results_app.command("read-decisions", cls=ProjectRunCommand)
def results_read_decisions(
    run: HandoffRunOption,
    handoff_sha256: Annotated[
        str, typer.Option(help="Pinned verified Decisions handoff digest.")
    ],
    store: Annotated[
        Path | None, typer.Option(help="Original store for a historical publication.")
    ] = None,
    destination: Annotated[
        Path | None,
        typer.Option(help="Directory holding the portable Decisions export."),
    ] = None,
    kind: Annotated[DecisionsDeliveryKind, typer.Option()] = "results",
    max_response_bytes: Annotated[int, typer.Option(min=1024, max=16 * 1024 * 1024)] = 4
    * 1024
    * 1024,
    json_output: JsonOption = False,
) -> None:
    """Return one bounded JSON envelope with independently verified JSONL bytes."""
    if not json_output:
        fail("usage", "Verified Decisions delivery requires --json.")
        return
    perform(
        lambda: read_decisions_results(
            run,
            store=store,
            handoff_sha256=handoff_sha256,
            kind=kind,
            max_bytes=max_response_bytes,
            destination=destination,
        ),
        inspect_on_error=False,
        max_response_bytes=max_response_bytes,
    )


# Register explicit online diagnostics; ordinary auth status remains offline.

_register_openai_commands(app, auth_app)
