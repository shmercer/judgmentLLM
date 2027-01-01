"""Versioned lifecycle control output and a safe command parsing boundary."""

from __future__ import annotations

import json
import os
import select
import stat
import sys
import warnings
from collections.abc import Callable, Sequence
from contextlib import ExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from io import UnsupportedOperation
from pathlib import Path
from threading import Lock, Thread
from typing import Any, TextIO, TypeVar, cast

import typer
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from typer import _click  # pyright: ignore[reportPrivateUsage]
from typer.core import TyperCommand, TyperGroup

from judgmentllm._auth import (
    _BY_PROVIDER,  # pyright: ignore[reportPrivateUsage]
    ProviderId,
)
from judgmentllm._batch_progress import synchronous_heartbeat
from judgmentllm._lifecycle_store import accepted_batch_remote_jobs
from judgmentllm.auth import CredentialStatus, CredentialStatusV2
from judgmentllm.cli_envelope import CommandOutcome, ControlError
from judgmentllm.cli_envelope import ControlEnvelope as ControlEnvelope
from judgmentllm.cli_envelope import Diagnostic as Diagnostic
from judgmentllm.lifecycle import LifecycleError, ProgressEvent, _get_run_status  # pyright: ignore[reportPrivateUsage]
from judgmentllm.lifecycle_errors import (
    BATCH_COLLECTION_REASONS,
    STORAGE_IDENTITY_MESSAGES,
    storage_identity_message,
)
from judgmentllm.lifecycle_models import (
    BatchProgressEventV1,
    DecisionsProgressEventV1,
    ErrorCategory,
    ErrorReason,
    LiveProgressEventV1,
    RunStatus,
    RunSummary,
)
from judgmentllm.models import StrictModel
from judgmentllm.persistence.authority import AuthorityIdentityError
from judgmentllm.persistence.models import RunState
from judgmentllm.scoring_control import (
    ScoringControlEnvelopeV1,
    ScoringControlError,
    ScoringCounts,
    ScoringMode,
    ScoringReceiptV1,
    ScoringRunId,
)
from judgmentllm.storage import StorageEstimateV1, StorageWriteError

_Model = TypeVar("_Model", bound=BaseModel)
_TERMINAL_PHASES = {
    "validate": "Validating inputs",
    "plan": "Planning execution",
    "templates preview": "Preparing preview",
    "runs prepare": "Preparing the saved run",
    "runs preview": "Verifying the prepared request",
    "batch submit": "Submitting prepared Batch jobs",
    "batch resume": "Continuing the saved Batch run",
    "batch cancel": "Requesting Batch cancellation",
    "results export": "Verifying and exporting results",
    "results provenance": "Verifying result provenance",
    "results publish-decisions": "Verifying and publishing results",
    "results open-decisions": "Opening the verified results",
}


class _AuthStatusReport(StrictModel):
    """Private CLI presentation record; credential material is never accepted."""

    model_config = ConfigDict(frozen=True)

    providers: tuple[CredentialStatus | CredentialStatusV2, ...]
    required_providers: tuple[ProviderId, ...]
    requirements_met: bool


@dataclass
class Invocation:
    command: str
    machine: bool
    store: str | None = None
    run_id: str | None = None
    scoring_receipt: bool = False
    scoring_mode: ScoringMode | None = None
    inspect_on_error: bool = True


_invocation: ContextVar[Invocation | None] = ContextVar("lifecycle_cli", default=None)
_stderr_pipe_lock = Lock()
_LIFECYCLE = {
    "batch",
    "validate",
    "plan",
    "run",
    "resume",
    "runs",
    "results",
    "auth",
    "providers",
    "installed-identity",
    "inspection-identity",
    "capabilities",
}
_USAGE = {
    "usage",
    "validation",
    "unsupported_capability",
    "retry_account_unverified",
    "not_found",
}
_PROCESSING_EXITS = {"ok": 0, "partial": 3, "error": 1}
_SCORING_RUN_ID = TypeAdapter(ScoringRunId)
_SCORING_MODE = TypeAdapter(ScoringMode)
_SCORING_ERROR_MESSAGE = "Scoring command did not complete. Inspect the original store."


def _command_name(args: Sequence[str]) -> str:
    if (
        len(args) > 1
        and args[0] == "batch"
        and args[1]
        in {
            "prepare",
            "crosswalk",
            "result-cut",
            "rubric-schedule",
            "retry",
            "create-proof",
            "verify-gemini-preparation",
            "approve-anthropic-submit",
            "approve-gemini-submit",
            "approve-openai-submit",
            "submit",
            "status",
            "collect",
            "resume",
            "cancel",
            "stop",
        }
    ):
        return " ".join(args[:2])
    if list(args[:2]) == ["templates", "preview"]:
        return "templates preview"
    if not args or args[0] not in _LIFECYCLE:
        return "unknown"
    if args[0] in {"runs", "results", "auth", "providers"}:
        if len(args) > 1 and (args[0], args[1]) in {
            ("auth", "status"),
            ("auth", "verify"),
            ("providers", "models"),
            ("runs", "list"),
            ("runs", "prepare"),
            ("runs", "project-claim-ordinary"),
            ("runs", "project-reserve"),
            ("runs", "project-renew"),
            ("runs", "project-find"),
            ("runs", "project-reference"),
            ("runs", "project-publish"),
            ("runs", "project-attach"),
            ("runs", "project-delete"),
            ("runs", "project-list"),
            ("runs", "preview"),
            ("runs", "prepare-identity"),
            ("runs", "preparation-proof"),
            ("runs", "start"),
            ("runs", "live-retry"),
            ("runs", "status"),
            ("runs", "storage"),
            ("runs", "resume"),
            ("runs", "cancel"),
            ("results", "export"),
            ("results", "provenance"),
            ("results", "publish-decisions"),
            ("results", "open-decisions"),
        }:
            return " ".join(args[:2])
        return args[0]
    return args[0]


def _current() -> Invocation:
    invocation = _invocation.get()
    if invocation is None:
        raise RuntimeError("lifecycle command requires an invocation context")
    return invocation


def select_scoring_receipt() -> Callable[[ScoringMode], None]:
    """Use the closed scoring view and capture the mode selected by execution."""
    invocation = _current()
    invocation.scoring_receipt = True

    def selected(mode: ScoringMode) -> None:
        invocation.scoring_mode = _SCORING_MODE.validate_python(mode, strict=True)

    return selected


def diagnostic(category: str, message: str, *, progress: bool = False) -> None:
    """Write safe diagnostics separately from the stdout control response."""
    _write_diagnostic(_current(), category, message, progress=progress)


def _write_diagnostic(
    invocation: Invocation, category: str, message: str, *, progress: bool = False
) -> None:
    if invocation.scoring_receipt and category != "storage_write_failed":
        return
    if invocation.machine:
        _write_machine_stderr(
            Diagnostic(
                event="progress" if progress else "diagnostic",
                category=category,
                message=message,
                run_id=invocation.run_id,
            )
        )
    else:
        typer.echo(message, err=True)


def progress(event: ProgressEvent) -> None:
    invocation = _current()
    if invocation.scoring_receipt:
        if event.stage == "started" and invocation.run_id is None:
            try:
                invocation.run_id = _SCORING_RUN_ID.validate_python(
                    event.run_id, strict=True
                )
            except ValidationError:
                raise RuntimeError("Invalid original scoring identity.") from None
        if event.run_id != invocation.run_id:
            raise RuntimeError("Inconsistent original scoring identity.")
        return
    invocation.run_id = event.run_id
    invocation.store = event.store
    messages = {
        "started": "Run preparation started.",
        "prepared": "Run preparation is durable.",
        "finished": "Run processing finished.",
    }
    diagnostic(event.stage, messages[event.stage], progress=True)


def batch_progress(event: BatchProgressEventV1) -> None:
    """Best-effort Batch progress on stderr, even under pipe backpressure."""
    invocation = _invocation.get()
    if invocation is None or invocation.machine:
        _write_machine_stderr(event)
        return
    phase = event.stage.replace("_", " ")
    counts = event.collection
    detail = (
        ""
        if counts is None
        else f", {counts.saved + counts.new}/{counts.expected} results saved"
    )
    diagnostic(
        event.stage,
        f"Batch {phase}{detail} ({event.elapsed_seconds}s elapsed).",
        progress=True,
    )


def live_progress(event: LiveProgressEventV1) -> None:
    """Best-effort live progress on the same bounded stderr channel as Batch."""
    invocation = _invocation.get()
    if invocation is None or invocation.machine:
        _write_machine_stderr(event)
        return
    counts = event.local
    detail = (
        f", {counts.completed_tasks}/{counts.planned_tasks} assessments completed"
        if counts is not None
        and counts.completed_tasks is not None
        and counts.planned_tasks is not None
        else ""
    )
    diagnostic(
        event.stage,
        f"Run {event.stage}{detail} ({event.elapsed_seconds}s elapsed).",
        progress=True,
    )


def decisions_progress(event: DecisionsProgressEventV1) -> None:
    """Best-effort common Decisions progress on the existing stderr transport."""
    invocation = _invocation.get()
    if invocation is None or invocation.machine:
        _write_machine_stderr(event)
        return
    diagnostic(
        event.stage,
        f"Decisions {event.stage} ({event.elapsed_seconds}s elapsed).",
        progress=True,
    )


def terminal_progress_enabled() -> bool:
    return not _current().machine and typer.get_text_stream("stderr").isatty()


_StderrRecord = (
    Diagnostic | BatchProgressEventV1 | LiveProgressEventV1 | DecisionsProgressEventV1
)


def _stderr_frame(
    record: _StderrRecord,
) -> bytes:
    if isinstance(record, Diagnostic):
        line = json.dumps(
            record.model_dump(mode="json"), ensure_ascii=True, separators=(",", ":")
        )
    else:
        line = record.model_dump_json()
    return (line + "\n").encode("ascii")


def _write_machine_stderr(
    record: _StderrRecord,
) -> None:
    """Keep stderr pressure and write errors out of the machine control result."""
    stream = sys.stderr
    if stream is None or stream.closed:
        return
    progress = not isinstance(record, Diagnostic)
    frame = _stderr_frame(record)
    limit = 1024 if isinstance(record, DecisionsProgressEventV1) else 512
    if progress and len(frame) > limit:
        return
    try:
        try:
            fd = stream.fileno()
        except (AttributeError, UnsupportedOperation):
            # In-process CLI runners capture a text stream in memory.
            typer.echo(frame.decode("ascii"), nl=False, err=True)
            return
        pipe = stat.S_ISFIFO(os.fstat(fd).st_mode)
        if progress and (not pipe or os.name not in ("posix", "nt")):
            return
        if pipe and os.name == "posix":
            if (
                len(frame) > select.PIPE_BUF
                and isinstance(record, Diagnostic)
                and record.run_id is not None
            ):
                frame = _stderr_frame(record.model_copy(update={"run_id": None}))
            _write_posix_stderr_pipe(fd, frame, progress=progress)
        elif pipe:
            _write_windows_diagnostic(fd, frame)
        else:
            # Bypass the text buffer so a failed write cannot retry at shutdown.
            os.write(fd, frame)
    except OSError:
        pass


def _write_posix_stderr_pipe(fd: int, frame: bytes, *, progress: bool) -> None:
    # Nonblocking pipe writes within PIPE_BUF either write the whole frame or fail.
    if len(frame) > select.PIPE_BUF:
        return
    with _stderr_pipe_lock:
        # Leave space for ordinary diagnostics when a pipe backs up.
        if progress and not select.select([], [fd], [], 0)[1]:
            return
        blocking = os.get_blocking(fd)
        if blocking:
            os.set_blocking(fd, False)
        try:
            os.write(fd, frame)
        finally:
            if blocking:
                os.set_blocking(fd, True)


def _write_windows_diagnostic(fd: int, frame: bytes) -> None:
    # Windows Python 3.11 has no nonblocking pipe writes. Allow one in-flight
    # diagnostic and give it a bounded chance to reach a draining reader.
    if not _stderr_pipe_lock.acquire(blocking=False):
        return

    def write() -> None:
        try:
            os.write(fd, frame)
        except OSError:
            pass
        finally:
            _stderr_pipe_lock.release()

    writer = Thread(target=write, daemon=True)
    try:
        writer.start()
    except RuntimeError:
        _stderr_pipe_lock.release()
        return
    writer.join(timeout=0.1)


def _emit(
    envelope: ControlEnvelope | ScoringControlEnvelopeV1,
    code: int,
    *,
    human: Callable[[], None] | None = None,
    max_response_bytes: int | None = None,
) -> None:
    invocation = _current()
    if invocation.machine:
        line = json.dumps(
            envelope.model_dump(mode="json", exclude_none=False),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        # The budget is for the protocol frame, after escaping and with its newline.
        if max_response_bytes is not None and len(line) + 1 > max_response_bytes:
            invocation.run_id = None
            invocation.store = None
            fail(
                "validation",
                "Encoded Decisions delivery exceeds the response byte limit.",
            )
            return
        typer.echo(line)
    elif human is not None:
        human()
    else:
        typer.echo(f"{envelope.command}: {envelope.status}")
        if envelope.run_id is not None:
            typer.echo(f"Run {envelope.run_id}: {envelope.run_status or 'unavailable'}")
        if envelope.data:
            typer.echo(json.dumps(envelope.data, ensure_ascii=False, indent=2))
        for name, path in envelope.artifacts.items():
            if path is not None:
                typer.echo(f"{name}: {path}")
    raise typer.Exit(code)


def _parts(
    model: BaseModel,
) -> tuple[str | None, RunState | None, dict[str, str | None], dict[str, JsonValue]]:
    data = cast(dict[str, JsonValue], model.model_dump(mode="json"))
    data.pop("schema_version", None)
    run_id = cast(str | None, data.pop("run_id", None))
    state = cast(RunState | None, data.pop("run_status", None))
    artifacts = cast(dict[str, str | None], data.pop("artifacts", {}))
    if (
        isinstance(model, RunStatus)
        and model.generative_run is not None
        and state == "submitted"
        and model.executor_active is False
        and model.requests > 0
        and model.untouched_original_requests == model.attempts == model.requests
        and model.submission_certainty.unknown
        == model.submission_certainty.accepted
        == model.submission_certainty.not_started
        == model.submission_certainty.not_submitted
        == model.unresolved_submissions
        == model.retry_operations
        == model.results
        == 0
        and model.gemini_cache_usage is None
    ):
        data["local_preparation_state"] = "prepared_without_submissions"
    return run_id, state, artifacts, data


def fail(
    category: ErrorCategory,
    message: str,
    *,
    retryable: bool = False,
    code: int | None = None,
    storage_failure: StorageWriteError | None = None,
    project_code: str | None = None,
    reason: ErrorReason | None = None,
) -> None:
    invocation = _current()
    exit_code = code if code is not None else (2 if category in _USAGE else 1)
    if invocation.scoring_receipt:
        if storage_failure is not None:
            diagnostic("storage_write_failed", message)
        _emit(
            ScoringControlEnvelopeV1(
                schema_version=1,
                command="run",
                status="error",
                run_id=invocation.run_id,
                run_status=None,
                artifacts={},
                data=ScoringReceiptV1(
                    schema_version=1,
                    mode=invocation.scoring_mode,
                    task_kind=None,
                    counts=None,
                ),
                error=ScoringControlError(
                    category=category,
                    message=_SCORING_ERROR_MESSAGE,
                    retryable=retryable,
                ),
            ),
            exit_code,
        )
        return
    run_id, state, artifacts, data = invocation.run_id, None, {}, {}
    if (
        run_id is not None
        and invocation.inspect_on_error
        and reason not in STORAGE_IDENTITY_MESSAGES
        and invocation.command
        not in {
            # Generic run status cannot prove a Batch preparation.
            "batch prepare",
            "batch verify-gemini-preparation",
            "runs preparation-proof",
            "results publish-decisions",
            "results open-decisions",
        }
    ):
        try:
            run_id, state, artifacts, data = _parts(
                _get_run_status(run_id, store=invocation.store, control_preflight=True)
            )
        except Exception:
            # Failure to inspect an interrupted/unsealed store cannot conceal the
            # original command error or cause a second control object.
            pass
    if project_code is not None:
        data["project_storage"] = {"code": project_code, "version": 1}
    if reason in BATCH_COLLECTION_REASONS:
        data["batch_collection_diagnostic"] = {"schema_version": 1, "code": reason}
    if reason in STORAGE_IDENTITY_MESSAGES:
        data["storage_identity"] = {"schema_version": 1, "code": reason}
    if reason == "saved_request_reconstruction_failed":
        count = data.get("unresolved_submissions")
        certainty = data.get("submission_certainty")
        unknown = certainty.get("unknown") if isinstance(certainty, dict) else None
        cache = data.get("gemini_cache_usage")
        cache_uncertain = (
            cache.get("unresolved_creates") if isinstance(cache, dict) else 0
        )
        uncertain = (
            count > 0 or unknown > 0 or cache_uncertain > 0
            if type(count) is int
            and type(unknown) is int
            and type(cache_uncertain) is int
            else None
        )
        data["request_reconstruction"] = {
            "version": 1,
            "reason": reason,
            "submission_boundary_reached": False,
            "submission_uncertain": uncertain,
            "original_held": True,
            "next_action": "reopen_after_correction"
            if uncertain is False
            else "inspect_saved_submission_status",
        }
    if storage_failure is not None:
        jobs: list[str] | None = None
        truncated = False
        store = artifacts.get("store") or invocation.store
        if invocation.command.startswith("batch ") and run_id and store is not None:
            try:
                jobs, truncated = accepted_batch_remote_jobs(run_id, Path(store))
            except Exception:
                # The failing volume may also prevent checked recovery inspection.
                pass
        data["storage_failure"] = {
            "phase": storage_failure.phase,
            "location": storage_failure.location,
            "available_bytes": storage_failure.available_bytes,
            "required_bytes": storage_failure.required_bytes,
            **(
                {"cut_id": storage_failure.cut_id}
                if storage_failure.cut_id is not None
                else {}
            ),
            "accepted_remote_jobs": list(jobs) if jobs is not None else None,
            "accepted_remote_jobs_truncated": truncated,
            "recovery": "Free space on the affected volume and use the original saved run.",
        }
    diagnostic(category, message)
    _emit(
        ControlEnvelope(
            command=invocation.command,
            status="error",
            run_id=run_id,
            run_status=state,
            artifacts=artifacts,
            data=data,
            error=ControlError(category=category, message=message, retryable=retryable),
        ),
        exit_code,
    )


def _interruption_message() -> str:
    if _current().command.startswith("auth"):
        return "Offline authentication status inspection was interrupted."
    return "Operation interrupted; inspect the durable run before resuming."


def _unexpected_message() -> str:
    if _current().command.startswith("auth"):
        return "Offline authentication status inspection failed unexpectedly."
    return "The operation failed unexpectedly; durable run evidence was retained."


def _present_provider_diagnostic(  # pyright: ignore[reportUnusedFunction]
    provider: str, command: str, status: str, data: dict[str, JsonValue]
) -> None:
    """Present a typed provider report's non-generative verification outcome."""
    success = status in {"authentication_accepted", "not_required"}
    partial = status == "inconclusive"
    unsupported = status == "unsupported"
    error = (
        None
        if success
        else ControlError(
            category="partial_completion"
            if partial
            else "unsupported_capability"
            if unsupported
            else "execution",
            message=f"{provider} non-generative verification was inconclusive"
            if partial
            else f"{provider} non-generative verification failed; inspect the safe diagnostic code",
            retryable=False,
        )
    )
    if error is not None:
        diagnostic(error.category, error.message)
    _emit(
        ControlEnvelope(
            command=command,
            status="ok" if success else "partial" if partial else "error",
            artifacts={},
            data=data,
            error=error,
        ),
        0 if success else 3 if partial else 2 if unsupported else 1,
    )


def present_auth_status(report: _AuthStatusReport) -> None:
    """Render one offline report through the established control envelope."""
    error = None
    if not report.requirements_met:
        error = ControlError(
            category="validation",
            message="One or more required providers lack an offline credential configuration.",
            retryable=False,
        )
        diagnostic(error.category, error.message)

    def human() -> None:
        typer.echo(f"{'Provider':<12} {'Credential source':<24} Status")
        for row in report.providers:
            source = row.source or "/".join(_BY_PROVIDER[row.provider].sources)
            typer.echo(f"{row.provider:<12} {source:<24} {row.status}")

    _emit(
        ControlEnvelope(
            command="auth status",
            status="ok" if report.requirements_met else "error",
            artifacts={},
            data=cast(dict[str, JsonValue], report.model_dump(mode="json")),
            error=error,
        ),
        0 if report.requirements_met else 2,
        human=human,
    )


def _present_scoring_receipt(result: BaseModel) -> None:
    invocation = _current()
    if (
        not isinstance(result, RunSummary)
        or result.batch is not None
        or result.retry_operation_id is not None
        or invocation.run_id is None
        or result.run_id != invocation.run_id
    ):
        raise ValueError("Invalid original scoring summary.")
    outcome = result.outcome
    _emit(
        ScoringControlEnvelopeV1(
            schema_version=1,
            command="run",
            status=outcome,
            run_id=invocation.run_id,
            run_status=result.run_status,
            artifacts={},
            data=ScoringReceiptV1(
                schema_version=1,
                mode=invocation.scoring_mode,
                task_kind=result.task_kind,
                counts=ScoringCounts(
                    planned_tasks=result.planned_tasks,
                    completed_tasks=result.completed_tasks,
                    failed_tasks=result.failed_tasks,
                    cancelled_tasks=result.cancelled_tasks,
                    blocked_tasks=result.blocked_tasks,
                    pending_tasks=result.pending_tasks,
                    attempts=result.attempts,
                    successful_results=result.successful_results,
                    unsuccessful_results=result.unsuccessful_results,
                    unresolved_submissions=result.unresolved_submissions,
                ),
            ),
            error=None
            if outcome == "ok"
            else ScoringControlError(
                category="partial_completion" if outcome == "partial" else "execution",
                message=_SCORING_ERROR_MESSAGE,
                retryable=False,
            ),
        ),
        _PROCESSING_EXITS[outcome],
    )


def perform(
    operation: Callable[[], _Model],
    *,
    processing: bool = False,
    validation: bool = False,
    present: Callable[[_Model], None] | None = None,
    human_summary: Callable[[_Model], tuple[str, ...]] | None = None,
    inspect_on_error: bool = True,
    max_response_bytes: int | None = None,
    command: str | None = None,
) -> None:
    """Call one public service and present its typed outcome without interpretation of judgments."""
    invocation = _current()
    if command is not None:
        invocation.command = command
    invocation.inspect_on_error = inspect_on_error
    seen_warnings: set[str] = set()

    def safe_warning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        # Library warnings can contain assessment identifiers or arbitrary raw
        # exception material. Preserve warning-as-error filters, but translate
        # emitted warnings to bounded safe stderr records, including I/O threads.
        kind = (
            "validation_warning"
            if issubclass(category, UserWarning)
            else "runtime_warning"
        )
        if kind not in seen_warnings:
            seen_warnings.add(kind)
            _write_diagnostic(
                invocation,
                kind,
                "A library warning occurred; review validation issues and documented configuration constraints.",
            )

    phase = _TERMINAL_PHASES.get(invocation.command)
    observer = nullcontext()
    if phase and terminal_progress_enabled():
        diagnostic("started", f"{phase}.", progress=True)
        observer = synchronous_heartbeat(
            lambda elapsed: diagnostic(
                "heartbeat", f"{phase} ({int(elapsed)}s elapsed).", progress=True
            )
        )

    try:
        with warnings.catch_warnings(), observer:
            warnings.showwarning = safe_warning
            result = operation()
    except LifecycleError as error:
        if not invocation.scoring_receipt:
            invocation.run_id = error.run_id or invocation.run_id
            invocation.store = error.store or invocation.store
        fail(
            error.category,
            error.message,
            retryable=error.retryable,
            storage_failure=error.storage_failure,
            project_code=getattr(error, "project_code", None),
            reason=error.reason,
        )
        return
    except StorageWriteError as error:
        fail("execution", str(error), storage_failure=error)
        return
    except AuthorityIdentityError as error:
        fail("execution", storage_identity_message(error.reason), reason=error.reason)
        return
    except KeyboardInterrupt:
        fail(
            "interrupted",
            _interruption_message(),
            code=130,
        )
        return
    except typer.Abort:
        if invocation.command == "auth status":
            fail("interrupted", _interruption_message(), code=130)
        else:
            fail("internal", _unexpected_message())
        return
    except ValueError:
        fail("validation", "Invalid configuration, selection, or local resource.")
        return
    except OSError:
        fail(
            "execution",
            "Offline authentication status inspection failed."
            if invocation.command == "auth status"
            else "The local execution storage operation failed.",
        )
        return
    except Exception:
        fail(
            "internal",
            _unexpected_message(),
        )
        return
    if invocation.scoring_receipt:
        _present_scoring_receipt(result)
        return
    if present is not None:
        present(result)
        return
    estimate = getattr(result, "storage_estimate", None)
    if (
        isinstance(estimate, StorageEstimateV1)
        and estimate.forecast_shortage
        and estimate.available_bytes is not None
        and invocation.command
        in {
            "plan",
            "templates preview",
            "runs preview",
            "runs prepare",
            "batch prepare",
        }
    ):
        diagnostic(
            "storage_forecast_shortage",
            f"Estimated peak additional storage is {estimate.estimated_peak_additional_bytes:,} bytes "
            f"with {estimate.available_bytes:,} bytes available. Free space on the run volume "
            "before collection or publication if needed.",
        )
    run_id, state, artifacts, data = _parts(result)
    invocation = _current()
    invocation.run_id = run_id
    if validation and data.get("valid") is False:
        diagnostic("validation", "Input validation failed; review the reported issues.")
        _emit(
            ControlEnvelope(
                command=invocation.command,
                status="error",
                artifacts=artifacts,
                data=data,
                error=ControlError(
                    category="validation",
                    message="Input validation failed.",
                    retryable=False,
                ),
            ),
            2,
        )
    outcome: CommandOutcome = "ok"
    code = 0
    error = None
    if processing:
        outcome = cast(CommandOutcome, data.pop("outcome"))
        code = _PROCESSING_EXITS[outcome]
        if outcome != "ok":
            category = "partial_completion" if outcome == "partial" else "execution"
            message = (
                "Processing retained unsuccessful or unresolved work."
                if outcome == "partial"
                else "Execution did not complete."
            )
            error = ControlError(category=category, message=message, retryable=False)
            diagnostic(category, message)
    lines = (
        human_summary(result)
        if human_summary is not None and not invocation.machine
        else ()
    )
    _emit(
        ControlEnvelope(
            command=invocation.command,
            status=outcome,
            run_id=run_id,
            run_status=state,
            artifacts=artifacts,
            data=data,
            error=error,
        ),
        code,
        human=(lambda: typer.echo("\n".join(lines))) if lines else None,
        max_response_bytes=max_response_bytes,
    )


class ProjectRunCommand(TyperCommand):
    """Resolve and pin the original before entering an existing run command."""

    def invoke(self, ctx: _click.Context) -> Any:
        from judgmentllm._lifecycle_store import discover_store
        from judgmentllm.project_runs import pinned_operation, saved_directory_run

        run_parameter = "run" if "run" in ctx.params else "run_id"
        run_id = ctx.params.get(run_parameter)
        if not isinstance(run_id, str) or "store" not in ctx.params:
            return super().invoke(ctx)
        store = ctx.params["store"]
        if (
            store is None
            and ctx.info_name in {"open-decisions", "read-decisions"}
            and ctx.params.get("destination") is not None
        ):
            return super().invoke(ctx)
        project = Path(store) if store is not None else discover_store(None)
        try:
            reference = Path(run_id)
            if reference.is_absolute():
                saved = saved_directory_run(
                    reference, Path(store) if store is not None else None
                )
                if saved is None:
                    return super().invoke(ctx)
                project, identifier = saved
            else:
                identifier = run_id
            with pinned_operation(
                project,
                identifier,
                sends=ctx.info_name
                in {
                    "start",
                    "run",
                    "resume",
                    "retry",
                    "retry-decisions",
                    "live-retry",
                    "submit",
                }
                or (
                    ctx.info_name == "collect" and bool(ctx.params.get("advance_waves"))
                ),
            ) as target:
                if target != project or reference.is_absolute():
                    ctx.params["store"] = target
                ctx.params[run_parameter] = identifier
                return super().invoke(ctx)
        except LifecycleError as error:
            fail(
                error.category,
                error.message,
                retryable=error.retryable,
                project_code=getattr(error, "project_code", None),
                reason=error.reason,
            )
            return None
        except AuthorityIdentityError as error:
            fail(
                "execution", storage_identity_message(error.reason), reason=error.reason
            )
            return None


class LifecycleGroup(TyperGroup):
    """Intercept handled lifecycle parsing failures before Click writes text."""

    def _json_help(self, command: str, prog_name: str) -> None:
        with ExitStack() as contexts:
            context = contexts.enter_context(
                self.make_context(prog_name, [], resilient_parsing=True)
            )
            target: _click.Command = self
            for part in command.split():
                if not isinstance(target, TyperGroup):
                    fail(
                        "usage",
                        "Unknown lifecycle command. Use --help for available commands.",
                    )
                    return
                child = target.get_command(context, part)
                if child is None:
                    fail(
                        "usage",
                        "Unknown lifecycle command. Use --help for available commands.",
                    )
                    return
                target = child
                context = contexts.enter_context(
                    target.make_context(
                        part, [], parent=context, resilient_parsing=True
                    )
                )
            # Typer rich formatting prints directly instead of returning text.
            # Use its plain formatter for JSON help, then restore this command.
            if isinstance(target, (TyperCommand, TyperGroup)):
                markup = target.rich_markup_mode
                target.rich_markup_mode = None
                try:
                    help_text = context.get_help()
                finally:
                    target.rich_markup_mode = markup
            else:
                help_text = context.get_help()
            _emit(
                ControlEnvelope(
                    command=command, status="ok", artifacts={}, data={"help": help_text}
                ),
                0,
            )

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: Any,
    ) -> Any:
        arguments = list(sys.argv[1:] if args is None else args)
        machine = "--json" in arguments
        lifecycle = bool(arguments and arguments[0] in _LIFECYCLE) or (
            (machine or "--prepared" in arguments)
            and arguments[:2] == ["templates", "preview"]
        )
        if not lifecycle and not (
            machine and (not arguments or arguments[0] != "templates")
        ):
            return super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=standalone_mode,
                windows_expand_args=windows_expand_args,
                **extra,
            )
        invocation = Invocation(_command_name(arguments), machine)
        token = _invocation.set(invocation)
        code = 1
        try:
            try:
                if (
                    machine
                    and "--help" in arguments
                    and invocation.command != "unknown"
                ):
                    self._json_help(invocation.command, prog_name or "judgmentllm")
                # Invoke under our own boundary: Typer's standard main writes
                # an unstructured newline/abort message for KeyboardInterrupt.
                # Explicit arguments also avoid Windows glob/env expansion.
                with self.make_context(
                    prog_name or "judgmentllm", arguments, **extra
                ) as context:
                    value = self.invoke(context)
                code = value if isinstance(value, int) else 0
            except _click.ClickException:
                try:
                    fail(
                        "usage",
                        "Invalid command arguments. Use the command's --help for usage.",
                    )
                except typer.Exit as error:
                    code = error.exit_code
            except (KeyboardInterrupt, typer.Abort):
                try:
                    fail(
                        "interrupted",
                        _interruption_message(),
                        code=130,
                    )
                except typer.Exit as error:
                    code = error.exit_code
            except typer.Exit as error:
                code = error.exit_code
            except Exception:
                try:
                    fail(
                        "internal",
                        _unexpected_message(),
                    )
                except typer.Exit as error:
                    code = error.exit_code
            if standalone_mode:
                raise SystemExit(code)
            return code
        finally:
            _invocation.reset(token)
