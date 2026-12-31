"""Thin native-batch commands; all orchestration lives in public Python services."""

import os
import re
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import TypeAdapter, ValidationError

from judgmentllm._batch_progress import synchronous_heartbeat
from judgmentllm.batch_job_plan import BatchJobSizeV1
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchLimitsV1,
    BatchMockOptions,
    BatchRunStatusV1,
    BatchSubmitLimitsV1,
    OpenAIJobOptionsV1,
)
from judgmentllm.cli_controls import (
    LifecycleGroup,
    ProjectRunCommand,
    batch_progress,
    diagnostic,
    fail,
    perform,
    terminal_progress_enabled,
)
from judgmentllm.config import load_run_spec
from judgmentllm.execution.native_retry_inspection import inspect_managed_retry_page
from judgmentllm.gemini_batch_models import GEMINI_BATCH_CREDENTIAL_SELECTOR
from judgmentllm.gemini_batch_preflight import verify_gemini_batch_preparation
from judgmentllm.lifecycle_models import LifecycleError, RetrySelection
from judgmentllm.models import ID, StrictModel
from judgmentllm.native_batch import (
    MAX_COLLECT_WAIT_SECONDS,
    BatchContinuationV1,
    _approve_anthropic_study_submit,  # pyright: ignore[reportPrivateUsage]
    _approve_gemini_keyring_submit,  # pyright: ignore[reportPrivateUsage]
    _approve_openai_study_submit,  # pyright: ignore[reportPrivateUsage]
    _gemini_study_retry_backend,  # pyright: ignore[reportPrivateUsage]
    _is_anthropic_retry,  # pyright: ignore[reportPrivateUsage]
    _prepare_batch,  # pyright: ignore[reportPrivateUsage]
    _study_retry_selection_limit,  # pyright: ignore[reportPrivateUsage]
    cancel_batch,
    collect_batch,
    export_batch_crosswalk,
    export_batch_rubric_schedule,
    export_batch_terminal_outcomes,
    get_batch_create_proof,
    get_batch_crosswalk,
    get_batch_result_cut,
    get_batch_status,
    get_managed_batch_result_cut,
    inspect_anthropic_batch_retry,
    inspect_gemini_batch_retry,
    inspect_openai_batch_retry,
    managed_batch_retry,
    poll_batch,
    prepare_batch,
    resume_batch,
    retry_anthropic_batch,
    retry_gemini_batch,
    retry_openai_batch,
    stop_batch,
    submit_batch,
)
from judgmentllm.persistence.artifacts import open_regular_file
from judgmentllm.persistence.models import ArtifactIntegrityError

# Historical selectors keep the 32-by-512 ceiling.
_RETRY_SELECTION_MAX_UIDS = 16_384
_RETRY_UID_LINE_BYTES = len(b"request-") + 64 + 2
_REQUEST_UID = re.compile(rb"request-[0-9a-f]{64}")


def _read_retry_request_uids(path: Path, study_limit: Callable[[], int]) -> list[str]:
    requested: list[str] = []
    seen: set[str] = set()
    count_limit = _RETRY_SELECTION_MAX_UIDS
    checked_study_limit = False
    try:
        with open_regular_file(path) as stream:
            size = os.fstat(stream.fileno()).st_size
            if size > count_limit * _RETRY_UID_LINE_BYTES:
                count_limit = max(count_limit, study_limit())
                checked_study_limit = True
            byte_limit = count_limit * _RETRY_UID_LINE_BYTES
            if size > byte_limit:
                raise LifecycleError(
                    "validation", f"--request-uid-file exceeds {byte_limit} bytes"
                )
            remaining = size
            while remaining:
                line = stream.readline(min(remaining, _RETRY_UID_LINE_BYTES + 1))
                if not line:
                    raise LifecycleError(
                        "validation", "--request-uid-file changed while reading"
                    )
                remaining -= len(line)
                if len(requested) == count_limit:
                    if not checked_study_limit:
                        count_limit = max(count_limit, study_limit())
                        checked_study_limit = True
                    if len(requested) == count_limit:
                        raise LifecycleError(
                            "validation",
                            f"--request-uid-file accepts at most {count_limit} request UIDs",
                        )
                uid = (
                    line.removesuffix(b"\r\n")
                    if line.endswith(b"\r\n")
                    else line.removesuffix(b"\n")
                )
                if (remaining and not line.endswith(b"\n")) or _REQUEST_UID.fullmatch(
                    uid
                ) is None:
                    raise LifecycleError(
                        "validation",
                        "--request-uid-file requires one original request UID per line",
                    )
                value = uid.decode("ascii")
                if value in seen:
                    raise LifecycleError(
                        "validation",
                        "--request-uid-file contains duplicate request UIDs",
                    )
                seen.add(value)
                requested.append(value)
            if stream.read(1):
                raise LifecycleError(
                    "validation", "--request-uid-file changed while reading"
                )
    except (OSError, ArtifactIntegrityError):
        raise LifecycleError(
            "validation", "--request-uid-file requires a readable regular file"
        ) from None
    if not requested:
        raise LifecycleError(
            "validation",
            "--request-uid-file requires one original request UID per line",
        )
    return requested


def _read_research_ids(path: Path) -> list[str]:
    """Read a portable, bounded selector without passing its IDs as arguments."""
    validate = TypeAdapter(ID)
    identifiers: list[str] = []
    try:
        with open_regular_file(path) as stream:
            size = os.fstat(stream.fileno()).st_size
            if not 0 < size <= 32 * 1024**2:
                raise ValueError
            remaining = size
            while remaining:
                line = stream.readline(min(remaining, 65537))
                if not line or len(line) > 65536 or len(identifiers) == 250_000:
                    raise ValueError
                remaining -= len(line)
                if remaining and not line.endswith(b"\n"):
                    raise ValueError
                identifiers.append(
                    validate.validate_python(
                        line.removesuffix(b"\n").removesuffix(b"\r").decode()
                    )
                )
            if stream.read(1):
                raise ValueError
    except (OSError, ArtifactIntegrityError, UnicodeError, ValidationError, ValueError):
        raise LifecycleError(
            "validation", "Use a readable file with one research ID per line."
        ) from None
    return identifiers


class _SubmitApproval(StrictModel):
    run_id: str
    approved: Literal[True] = True


def register_commands(app: typer.Typer) -> None:
    group = typer.Typer(
        cls=LifecycleGroup, help="Offline native batch preparation and durable control."
    )
    app.add_typer(group, name="batch")

    @group.command("verify-gemini-preparation", cls=ProjectRunCommand)
    def verify_gemini_preparation(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option("--store")],
        config: Annotated[Path, typer.Option("--config")],
        manifest_sha256: Annotated[
            str, typer.Option(help="Exact V16 or V18 preparation seal.")
        ],
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        """Verify the original configured Gemini Batch preparation offline."""
        perform(
            lambda: verify_gemini_batch_preparation(
                run, store=store, config=config, manifest_sha256=manifest_sha256
            ),
            inspect_on_error=False,
        )

    @group.command("create-proof", cls=ProjectRunCommand)
    def create_proof(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option("--store")],
        manifest_sha256: Annotated[str, typer.Option(help="Exact preparation seal.")],
        expected_create_proof_sha256: Annotated[
            str | None, typer.Option(help="Verify this saved create proof commitment.")
        ] = None,
        shard_id: Annotated[
            str | None, typer.Option(help="Original shard ID for Anthropic wave runs.")
        ] = None,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        """Verify the original ordinary Batch create receipt offline."""
        perform(
            lambda: get_batch_create_proof(
                run,
                store=store,
                manifest_sha256=manifest_sha256,
                expected_create_proof_sha256=expected_create_proof_sha256,
                shard_id=shard_id,
            ),
            inspect_on_error=False,
        )

    @group.command("retry", cls=ProjectRunCommand)
    def retry_batch(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option("--store")],
        bundle_id: Annotated[
            str | None,
            typer.Option(
                help="ID of a verified original Batch audit for a historical selector."
            ),
        ] = None,
        expected_create_proof_sha256: Annotated[
            str | None,
            typer.Option(
                help="Verify the original Anthropic create proof or wave commitment from retry inspection."
            ),
        ] = None,
        retry_id: Annotated[
            str | None,
            typer.Option(help="Stable identity to reuse after interruption."),
        ] = None,
        request_uid: Annotated[list[str] | None, typer.Option("--request-uid")] = None,
        request_uid_file: Annotated[
            list[Path] | None,
            typer.Option(
                "--request-uid-file", help="Read one original request UID per line."
            ),
        ] = None,
        action: Annotated[
            Literal["retry", "new", "resume", "outcome"], typer.Option("--action")
        ] = "retry",
        item_id: Annotated[list[str] | None, typer.Option("--item-id")] = None,
        pair_uid: Annotated[list[str] | None, typer.Option("--pair-uid")] = None,
        item_id_file: Annotated[Path | None, typer.Option("--item-id-file")] = None,
        pair_uid_file: Annotated[Path | None, typer.Option("--pair-uid-file")] = None,
        page_size: Annotated[int, typer.Option("--page-size", min=1, max=256)] = 128,
        cursor: Annotated[str | None, typer.Option("--cursor")] = None,
        config: Annotated[Path | None, typer.Option("--config")] = None,
        inspect: Annotated[
            bool, typer.Option("--inspect", help="Read eligibility offline.")
        ] = False,
        wait_seconds: Annotated[
            float | None,
            typer.Option(
                help=(
                    "Register, wait and advance a study Messages retry, or wait on an eligible registered "
                    "Responses or historical Messages retry, including a one-job Messages selection with explicit request "
                    "UIDs on an original wave seal above 4 MiB per job. Maximum 86400 seconds."
                )
            ),
        ] = None,
        progress_jsonl: Annotated[bool, typer.Option("--progress-jsonl")] = False,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        """Inspect or retry verified failures in ordinary managed native Batch."""

        def selected_request_uids() -> list[str] | None:
            if not request_uid_file:
                return request_uid or None
            if request_uid or len(request_uid_file) != 1:
                raise LifecycleError(
                    "validation",
                    "Provide --request-uid-file once and without --request-uid",
                )
            return _read_retry_request_uids(
                request_uid_file[0],
                lambda: _study_retry_selection_limit(run, store),
            )

        if bundle_id is None:
            if (
                retry_id is not None
                or expected_create_proof_sha256 is not None
                or config is not None
            ):
                fail(
                    "validation",
                    "Omit historical retry inputs for a saved managed run.",
                )
                return
            if progress_jsonl and not json_output:
                fail("validation", "--progress-jsonl requires --json")
                return
            if (item_id and item_id_file) or (pair_uid and pair_uid_file):
                fail(
                    "validation",
                    "Provide the research IDs either directly or in one file.",
                )
                return
            if inspect:
                if (
                    any(
                        value is not None
                        for value in (
                            item_id,
                            item_id_file,
                            pair_uid,
                            pair_uid_file,
                            request_uid,
                            request_uid_file,
                            wait_seconds,
                        )
                    )
                    or action != "retry"
                    or progress_jsonl
                ):
                    fail(
                        "validation",
                        "Inspect using the saved run and optional page controls.",
                    )
                    return
                perform(
                    lambda: inspect_managed_retry_page(
                        run, store.resolve(), page_size=page_size, cursor=cursor
                    ),
                    inspect_on_error=False,
                )
                return
            if page_size != 128 or cursor is not None:
                fail("validation", "Use page controls with retry inspection.")
                return

            def dispatch_managed():
                show_progress = progress_jsonl or terminal_progress_enabled()
                if show_progress:
                    diagnostic(
                        "checking", "Checking the saved Batch retry.", progress=True
                    )
                heartbeat = (
                    synchronous_heartbeat(
                        lambda elapsed: diagnostic(
                            "heartbeat",
                            f"Checking Batch retry evidence ({int(elapsed)}s elapsed).",
                            progress=True,
                        )
                    )
                    if show_progress
                    else nullcontext()
                )
                with heartbeat:
                    reply = managed_batch_retry(
                        run,
                        store=store,
                        action=action,
                        item_ids=_read_research_ids(item_id_file)
                        if item_id_file
                        else item_id,
                        pair_uids=_read_research_ids(pair_uid_file)
                        if pair_uid_file
                        else pair_uid,
                        request_uids=selected_request_uids(),
                        wait_seconds=wait_seconds,
                    )
                if show_progress and isinstance(reply, BatchRunStatusV1):
                    diagnostic(
                        "saved",
                        "Batch retry evidence checked. "
                        f"{reply.batch.accepted_jobs} accepted jobs, "
                        f"{reply.batch.unresolved_operations} unresolved operations.",
                        progress=True,
                    )
                return reply

            perform(dispatch_managed, processing=True, inspect_on_error=False)
            return
        if (
            any(
                value is not None
                for value in (item_id, pair_uid, item_id_file, pair_uid_file, cursor)
            )
            or page_size != 128
            or action != "retry"
        ):
            fail("validation", "Omit the named audit for a managed research selector.")
            return

        if inspect:
            if (
                retry_id is not None
                or config is not None
                or progress_jsonl
                or wait_seconds is not None
            ):
                fail(
                    "validation",
                    "Batch retry inspection takes only the saved run, audit and request UIDs",
                )

            def inspect_retry():
                request_uids = selected_request_uids()
                if _gemini_study_retry_backend(run, store) is not None:
                    if expected_create_proof_sha256 is not None:
                        raise LifecycleError(
                            "validation",
                            "Gemini retry inspection uses the original named audit",
                        )
                    return inspect_gemini_batch_retry(
                        run, store=store, bundle_id=bundle_id, request_uids=request_uids
                    )
                if _is_anthropic_retry(run, store, bundle_id):
                    return inspect_anthropic_batch_retry(
                        run,
                        store=store,
                        bundle_id=bundle_id,
                        request_uids=request_uids,
                        expected_create_proof_sha256=expected_create_proof_sha256,
                    )
                if expected_create_proof_sha256 is not None:
                    raise LifecycleError(
                        "validation",
                        "This retry create proof option requires Anthropic Messages Batch",
                    )
                return inspect_openai_batch_retry(
                    run,
                    store=store,
                    bundle_id=bundle_id,
                    request_uids=request_uids,
                )

            perform(inspect_retry, inspect_on_error=False)
            return
        if retry_id is None:
            fail("validation", "Batch retry dispatch requires --retry-id")
            return
        if progress_jsonl and not json_output:
            fail("validation", "--progress-jsonl requires --json")
            return

        def dispatch():
            request_uids = selected_request_uids()
            gemini_backend = _gemini_study_retry_backend(run, store)
            if gemini_backend is not None:
                if expected_create_proof_sha256 is not None:
                    raise LifecycleError(
                        "validation", "Gemini retry uses the original named audit"
                    )
                return retry_gemini_batch(
                    run,
                    store=store,
                    bundle_id=bundle_id,
                    retry_id=retry_id,
                    request_uids=request_uids,
                    spec=load_run_spec(config) if config else None,
                    wait_seconds=wait_seconds,
                )
            if progress_jsonl:
                diagnostic("checking", "Checking the saved Batch retry.", progress=True)
            spec = load_run_spec(config) if config else None
            if _is_anthropic_retry(run, store, bundle_id):
                result = retry_anthropic_batch(
                    run,
                    store=store,
                    bundle_id=bundle_id,
                    retry_id=retry_id,
                    request_uids=request_uids,
                    spec=spec,
                    expected_create_proof_sha256=expected_create_proof_sha256,
                    wait_seconds=wait_seconds,
                )
            else:
                if expected_create_proof_sha256 is not None:
                    raise LifecycleError(
                        "validation",
                        "This retry create proof option requires Anthropic Messages Batch",
                    )
                result = retry_openai_batch(
                    run,
                    store=store,
                    bundle_id=bundle_id,
                    retry_id=retry_id,
                    request_uids=request_uids,
                    spec=spec,
                    wait_seconds=wait_seconds,
                )
            if progress_jsonl:
                diagnostic(
                    "accepted" if result.create_receipt is not None else "pending",
                    "Batch retry has an accepted receipt."
                    if result.create_receipt is not None
                    else "Batch retry acceptance is pending.",
                    progress=True,
                )
            return result

        perform(dispatch, processing=True, inspect_on_error=False)

    @group.command("crosswalk", cls=ProjectRunCommand)
    def crosswalk(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path | None, typer.Option()] = None,
        file: Annotated[
            bool, typer.Option("--file", help="Publish JSONL and print its descriptor.")
        ] = False,
        bundle_id: Annotated[
            str | None,
            typer.Option(help="Use the membership of this saved Batch audit."),
        ] = None,
        destination: Annotated[
            Path | None,
            typer.Option(
                help="Write JSONL to an existing directory outside the store."
            ),
        ] = None,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        """Read sealed comparative occurrence and Batch member identities offline."""
        if file:
            perform(
                lambda: export_batch_crosswalk(
                    run, store=store, bundle_id=bundle_id, destination=destination
                ),
                inspect_on_error=destination is None,
            )
        elif bundle_id is not None:
            fail("validation", "--bundle-id requires --file")
        elif destination is not None:
            fail("validation", "--destination requires --file")
        else:
            perform(lambda: get_batch_crosswalk(run, store=store))

    @group.command("result-cut", cls=ProjectRunCommand)
    def result_cut(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option("--store")],
        bundle_id: Annotated[
            str | None, typer.Option(help="ID of the published Batch audit.")
        ] = None,
        reader_sha256: Annotated[
            str | None, typer.Option(help="Pinned installed wheel payload SHA-256.")
        ] = None,
        scope: Annotated[
            Literal["original", "cumulative"] | None,
            typer.Option(help="Reopen a verified cut using the saved managed run."),
        ] = None,
        audit_manifest_sha256: Annotated[
            str | None,
            typer.Option(help="Exact audit manifest SHA-256 for a saved cut."),
        ] = None,
        crosswalk_store: Annotated[
            Path | None,
            typer.Option(help="Read the crosswalk from this separate directory."),
        ] = None,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        """Reopen a saved Batch cut or verify an exact named comparative cut."""
        if scope is not None:
            if any(
                value is not None
                for value in (
                    bundle_id,
                    reader_sha256,
                    audit_manifest_sha256,
                    crosswalk_store,
                )
            ):
                fail(
                    "validation",
                    "Choose either the saved scope or the exact named cut.",
                )
                return
            perform(
                lambda: get_managed_batch_result_cut(run, store=store, scope=scope),
                inspect_on_error=False,
            )
            return
        if bundle_id is None or reader_sha256 is None:
            fail("validation", "Supply a saved scope or both named-cut identities.")
            return
        perform(
            lambda: get_batch_result_cut(
                run,
                store=store,
                bundle_id=bundle_id,
                reader_sha256=reader_sha256,
                audit_manifest_sha256=audit_manifest_sha256,
                crosswalk_store=crosswalk_store,
            ),
            inspect_on_error=False,
        )

    @group.command("terminal-outcomes", cls=ProjectRunCommand)
    def terminal_outcomes(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option("--store")],
        bundle_id: Annotated[
            str, typer.Option(help="ID of the published Batch audit.")
        ],
        source_manifest_sha256: Annotated[
            str, typer.Option(help="Exact original preparation seal.")
        ],
        audit_manifest_sha256: Annotated[
            str, typer.Option(help="Exact audit manifest SHA-256.")
        ],
        destination: Annotated[
            Path,
            typer.Option(
                help="Write verified JSONL to an existing directory outside the store."
            ),
        ],
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        """Export screened original-member terminal diagnostics from a pinned Batch cut."""
        perform(
            lambda: export_batch_terminal_outcomes(
                run,
                store=store,
                bundle_id=bundle_id,
                source_manifest_sha256=source_manifest_sha256,
                audit_manifest_sha256=audit_manifest_sha256,
                destination=destination,
            ),
            inspect_on_error=False,
        )

    @group.command("rubric-schedule", cls=ProjectRunCommand)
    def rubric_schedule(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option("--store")],
        destination: Annotated[
            Path,
            typer.Option(
                help="Write JSONL to an existing directory outside the store."
            ),
        ],
        source_manifest_sha256: Annotated[
            str, typer.Option(help="Exact preparation seal.")
        ],
        bundle_id: Annotated[
            str, typer.Option(help="ID of the published Batch audit.")
        ],
        audit_manifest_sha256: Annotated[
            str, typer.Option(help="Exact audit manifest SHA-256.")
        ],
        include_retries: Annotated[
            bool,
            typer.Option(
                "--include-retries",
                help="Select a cumulative ordinary OpenAI or Anthropic wave audit.",
            ),
        ] = False,
        require_settled: Annotated[
            bool,
            typer.Option(
                "--require-settled",
                help="Require settlement evidence for the selected audit.",
            ),
        ] = False,
        create_receipt_sha256: Annotated[
            str | None,
            typer.Option(
                help="Optional original configured Gemini create receipt SHA-256."
            ),
        ] = None,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        """Export the original rubric tasks for a verified native Batch cut."""
        perform(
            lambda: export_batch_rubric_schedule(
                run,
                store=store,
                destination=destination,
                source_manifest_sha256=source_manifest_sha256,
                bundle_id=bundle_id,
                audit_manifest_sha256=audit_manifest_sha256,
                include_retries=include_retries,
                require_settled=require_settled,
                create_receipt_sha256=create_receipt_sha256,
            ),
            inspect_on_error=False,
        )

    @group.command("prepare")
    def prepare(
        ctx: typer.Context,
        config: Annotated[Path, typer.Option("--config")],
        store: Annotated[Path | None, typer.Option()] = None,
        run: Annotated[str | None, typer.Option("--run")] = None,
        mock_ledger: Annotated[Path | None, typer.Option()] = None,
        mock_fixture: Annotated[Path | None, typer.Option()] = None,
        mock_max_members: Annotated[int, typer.Option(min=1)] = 1000,
        max_job_requests: Annotated[
            int | None,
            typer.Option(
                min=1, max=100_000, help="Physical requests per provider job target."
            ),
        ] = None,
        max_job_input_bytes: Annotated[
            int | None,
            typer.Option(
                min=1, max=256_000_000, help="Encoded bytes per provider job target."
            ),
        ] = None,
        queue_input_tokens: Annotated[
            int | None,
            typer.Option(
                min=1,
                max=2**63 - 1,
                help="OpenAI model Batch queue limit in input tokens.",
            ),
        ] = None,
        queue_utilization_percent: Annotated[
            int | None,
            typer.Option(
                min=1, max=100, help="Share of the OpenAI queue used for planning."
            ),
        ] = None,
        enable_remote: Annotated[
            bool,
            typer.Option(
                "--enable-remote", help="Seal Gemini execution intent offline."
            ),
        ] = False,
        gemini_expanded_result_file: Annotated[
            bool,
            typer.Option(
                "--gemini-expanded-result-file",
                help="Seal a 128 KiB result File for one configured Gemini Developer job.",
            ),
        ] = False,
        gemini_stream_result_file: Annotated[
            bool,
            typer.Option(
                "--gemini-stream-result-file",
                help="Seal an 8 MiB streamed result File for one configured Gemini Developer job.",
            ),
        ] = False,
        progress_jsonl: Annotated[
            bool,
            typer.Option(
                "--progress-jsonl",
                help="Stream bounded Batch preparation progress on stderr (requires --json).",
            ),
        ] = False,
        automatic_retry: Annotated[bool, typer.Option("--automatic-retry")] = False,
        project_slot: Annotated[
            Literal["rubric", "pairwise"] | None,
            typer.Option("--reserve-project-slot", hidden=True),
        ] = None,
        project_selection: Annotated[
            str | None, typer.Option("--project-selection", hidden=True)
        ] = None,
        project_pairs_sha256: Annotated[
            str | None, typer.Option("--project-pairs-sha256", hidden=True)
        ] = None,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        if progress_jsonl and not json_output:
            fail("validation", "--progress-jsonl requires batch prepare --json")
        job_values = {
            name: value
            for name, value in (
                ("max_requests", max_job_requests),
                ("max_input_bytes", max_job_input_bytes),
                ("queue_input_tokens", queue_input_tokens),
                ("utilization_percent", queue_utilization_percent),
            )
            if value is not None
        }
        job_size = (
            BatchJobSizeV1(
                max_requests=max_job_requests or 5_000,
                max_input_bytes=max_job_input_bytes or 32 * 1024**2,
            )
            if job_values
            and queue_input_tokens is None
            and queue_utilization_percent is None
            else None
        )

        def prepare_at(
            source: Path,
            catalog: Path | None,
            identifier: str | None,
            *,
            report_progress: bool = True,
            before_seal: Callable[[], None] | None = None,
        ) -> BatchRunStatusV1:
            compile_batch = (
                prepare_batch
                if before_seal is None
                else partial(_prepare_batch, _before_seal=before_seal)
            )
            return compile_batch(
                source,
                store=catalog,
                run_id=identifier,
                enable_remote=enable_remote,
                gemini_expanded_result_file=gemini_expanded_result_file,
                gemini_stream_result_file=gemini_stream_result_file,
                job_size=job_size,
                automatic_retry=automatic_retry,
                openai_job_options=OpenAIJobOptionsV1.model_validate(job_values)
                if job_values and job_size is None
                else None,
                progress=batch_progress
                if report_progress and (progress_jsonl or terminal_progress_enabled())
                else None,
                mock=BatchMockOptions(
                    ledger_path=mock_ledger,
                    fixture_path=mock_fixture,
                    limits=BatchLimitsV1(max_members=mock_max_members),
                )
                if _mock_supplied(ctx)
                else None,
            )

        def operation() -> StrictModel:
            from judgmentllm import project_runs
            from judgmentllm._lifecycle_store import discover_store
            from judgmentllm.config import (
                ConfigurationError,
                RunSpecV3,
                _load_run_spec,  # pyright: ignore[reportPrivateUsage]
                parse_document,
                read_document,
            )
            from judgmentllm.lifecycle import initialize_managed_store
            from judgmentllm.persistence.authority import (
                ManagedCatalog,
                directory_uses_authority,
            )
            from judgmentllm.persistence.hashing import bytes_digest

            controls = {
                "job": job_values,
                "remote": enable_remote,
                "expanded": gemini_expanded_result_file,
                "stream": gemini_stream_result_file,
                "retry": automatic_retry,
            }
            origin = config.resolve()
            try:
                selection_bytes = origin.read_bytes()
            except OSError as exc:
                raise ConfigurationError(
                    "The selected configuration is unreadable."
                ) from exc

            def validate_fresh(source: Path, catalog: Path, identifier: str) -> None:
                ManagedCatalog(catalog).bootstrap()
                prepare_at(source, catalog, identifier, report_progress=False)

            digest = bytes_digest(selection_bytes)
            if (
                project_slot is not None
                or project_selection is not None
                or project_pairs_sha256 is not None
            ):
                if (
                    project_slot is None
                    or project_selection is None
                    or store is None
                    or run is None
                    or _mock_supplied(ctx)
                    or (project_slot == "pairwise")
                    != (project_pairs_sha256 is not None)
                ):
                    raise LifecycleError(
                        "validation",
                        "Project Batch reservation requires a store, run and fresh selection.",
                    )
                return project_runs.reserve_validated_batch(
                    store,
                    project_slot,
                    project_selection,
                    run,
                    config,
                    controls,
                    digest,
                    origin,
                    validate_fresh,
                    project_pairs_sha256,
                )

            def selection_document(path: Path) -> object:
                if path == origin:
                    return parse_document(selection_bytes.decode("utf-8"), origin)
                return read_document(path)

            spec = _load_run_spec(origin, document_reader=selection_document)
            project = store if store is not None else discover_store(None, spec)
            if (
                not _mock_supplied(ctx)
                and isinstance(spec, RunSpecV3)
                and spec.prompt.structured_output == "native"
                and (spec.provider, spec.endpoint)
                in {
                    ("openai", "responses"),
                    ("anthropic", "messages"),
                    ("gemini", "models.generate_content"),
                }
                and project_runs.uses_project_storage(
                    project, ordinary_eligible=not automatic_retry
                )
            ):

                def build(
                    source: Path, catalog: Path, identifier: str
                ) -> BatchRunStatusV1:
                    if not directory_uses_authority(catalog):
                        initialize_managed_store(store=catalog)
                    return prepare_at(source, catalog, identifier)

                return project_runs.prepare(
                    project,
                    run,
                    config,
                    controls,
                    build=build,
                    reopen=lambda catalog, identifier: get_batch_status(
                        identifier, store=catalog
                    ),
                    expected_config_origin=origin,
                    expected_config_sha256=digest,
                    validate_fresh=validate_fresh,
                )
            with project_runs.ordinary_preparation_store(
                project, run, batch=True
            ) as selected:
                with project_runs.verified_client_batch(
                    selected,
                    run,
                    config,
                    controls,
                    digest,
                    origin,
                ) as before_seal:
                    return prepare_at(config, selected, run, before_seal=before_seal)

        perform(operation)

    @group.command(
        "approve-gemini-submit",
        cls=ProjectRunCommand,
        help="Record owner approval for one sealed Gemini V16 submit using Linux GNOME Keyring.",
    )
    def approve_gemini_submit(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option()],
        manifest_sha256: Annotated[str, typer.Option()],
        credential_selector: Annotated[
            str, typer.Option(metavar=GEMINI_BATCH_CREDENTIAL_SELECTOR)
        ],
        config: Annotated[Path | None, typer.Option("--config")] = None,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        perform(
            lambda: _SubmitApproval(
                run_id=_approve_gemini_keyring_submit(
                    run,
                    store=store,
                    seal=manifest_sha256,
                    selector=credential_selector,
                    config=config,
                )
            )
        )

    @group.command(
        "approve-anthropic-submit",
        cls=ProjectRunCommand,
        help="Approve one sealed Anthropic study job under local policy (synthetic qualification only).",
    )
    def approve_anthropic_submit(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option()],
        manifest_sha256: Annotated[str, typer.Option()],
        credential_selector: Annotated[str, typer.Option(metavar="provider=anthropic")],
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        perform(
            lambda: _SubmitApproval(
                run_id=_approve_anthropic_study_submit(
                    run, store=store, seal=manifest_sha256, selector=credential_selector
                )
            )
        )

    @group.command(
        "approve-openai-submit",
        cls=ProjectRunCommand,
        help="Record owner approval for one sealed OpenAI Responses study job.",
    )
    def approve_openai_submit(
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path, typer.Option()],
        manifest_sha256: Annotated[str, typer.Option()],
        credential_selector: Annotated[
            str, typer.Option(metavar="OPENAI_API_KEY|provider=openai")
        ],
        expires_at: Annotated[
            str, typer.Option(help="ISO 8601 deadline with UTC offset.")
        ],
        max_members: Annotated[int, typer.Option(min=1)],
        max_input_bytes: Annotated[int, typer.Option(min=1)],
        max_output_tokens: Annotated[int, typer.Option(min=1)],
        max_spend_microusd: Annotated[
            int | None,
            typer.Option(
                min=1, help="Owner's comparative job limit in millionths of USD."
            ),
        ] = None,
        accept_charges: Annotated[
            bool,
            typer.Option(
                "--accept-charges", help="Accept charges for this comparative job."
            ),
        ] = False,
        accept_provider_retention: Annotated[
            bool,
            typer.Option(
                "--accept-provider-retention",
                help="Accept provider retention for this comparative job, including 30-day Batch Files expiry.",
            ),
        ] = False,
        config: Annotated[Path | None, typer.Option("--config")] = None,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        from judgmentllm.execution._openai_batch_admission import StudyLimits

        def approve() -> _SubmitApproval:
            if accept_charges != accept_provider_retention:
                raise LifecycleError(
                    "validation",
                    "Use both --accept-charges and --accept-provider-retention for comparative Batch consent",
                )
            try:
                limits = StudyLimits(
                    expires_at=datetime.fromisoformat(expires_at),
                    max_members=max_members,
                    max_input_bytes=max_input_bytes,
                    max_output_tokens=max_output_tokens,
                    max_spend_microusd=max_spend_microusd,
                    comparative_consent="charges-and-30-day-files-v1"
                    if accept_charges
                    else None,
                )
            except ValueError:
                raise LifecycleError(
                    "validation",
                    "OpenAI study Batch approval bounds or expiry are invalid",
                ) from None
            return _SubmitApproval(
                run_id=_approve_openai_study_submit(
                    run,
                    store=store,
                    seal=manifest_sha256,
                    selector=credential_selector,
                    limits=limits,
                    config=config,
                )
            )

        perform(approve)

    def control(
        ctx: typer.Context,
        run: Annotated[str, typer.Option("--run")],
        store: Annotated[Path | None, typer.Option()] = None,
        config: Annotated[Path | None, typer.Option("--config")] = None,
        use_frozen_snapshot: Annotated[bool, typer.Option()] = False,
        refresh: Annotated[bool, typer.Option()] = False,
        original_job_offset: Annotated[
            int | None,
            typer.Option(min=0, help="Page local study Batch original jobs."),
        ] = None,
        mock_ledger: Annotated[Path | None, typer.Option()] = None,
        mock_fixture: Annotated[Path | None, typer.Option()] = None,
        mock_no_reconciliation: Annotated[bool, typer.Option()] = False,
        mock_no_retrieval: Annotated[bool, typer.Option()] = False,
        mock_max_members: Annotated[int, typer.Option(min=1)] = 1000,
        wait: Annotated[
            bool,
            typer.Option(
                "--wait", help="Wait for accepted jobs and collect one source per pass."
            ),
        ] = False,
        wait_seconds: Annotated[
            float | None,
            typer.Option(
                help=f"Positive overall wait in seconds (up to {MAX_COLLECT_WAIT_SECONDS}; "
                "requires collect --wait).",
            ),
        ] = None,
        deadline_seconds: Annotated[
            float,
            typer.Option(
                min=0, help="Timeout in seconds per invocation or collection pass."
            ),
        ] = 30,
        poll_interval_seconds: Annotated[
            float,
            typer.Option(
                min=0,
                help="Positive interval between wait polls. Extended wait uses at least 30 seconds.",
            ),
        ] = 1,
        max_polls: Annotated[
            int | None,
            typer.Option(min=1, help="Polling rounds (up to 30 with --wait)."),
        ] = None,
        max_io_steps: Annotated[
            int,
            typer.Option(
                min=1,
                help="I/O step limit. Expanded original Batch routes can size it automatically when omitted.",
            ),
        ] = 1024,
        max_result_rows: Annotated[int, typer.Option(min=1)] = 128,
        retry_task: Annotated[list[str] | None, typer.Option("--retry-task")] = None,
        retry_id: Annotated[str | None, typer.Option("--retry-id")] = None,
        allow_completed: Annotated[bool, typer.Option()] = False,
        gemini_keyring_seal: Annotated[
            str | None,
            typer.Option(
                help="Match the Gemini V16 manifest SHA-256 to the local keyring approval."
            ),
        ] = None,
        gemini_developer_seal: Annotated[
            str | None,
            typer.Option(
                help="Use the configured Gemini credential with this exact V16, V18 or V19 manifest SHA-256."
            ),
        ] = None,
        gemini_vertex_seal: Annotated[
            str | None,
            typer.Option(
                help="Use regional Vertex ADC with this exact Batch manifest SHA-256."
            ),
        ] = None,
        gemini_retry_download: Annotated[
            bool,
            typer.Option(
                "--gemini-retry-download",
                help="Allow one result download for the original V19 Job after automatic collection pauses.",
            ),
        ] = False,
        anthropic_study_seal: Annotated[
            str | None,
            typer.Option(
                help="Match the Anthropic V14 study approval's manifest SHA-256."
            ),
        ] = None,
        openai_study_seal: Annotated[
            str | None,
            typer.Option(
                help="Match the OpenAI V13 study approval's manifest SHA-256."
            ),
        ] = None,
        openai_keyring_seal: Annotated[
            str | None,
            typer.Option(
                help="Match the OpenAI V13 manifest SHA-256 to the local keyring approval."
            ),
        ] = None,
        max_members: Annotated[
            int | None,
            typer.Option(
                min=1,
                help="Limit prepared members for ordinary OpenAI Responses submit.",
            ),
        ] = None,
        max_input_bytes: Annotated[
            int | None,
            typer.Option(
                min=1,
                help="Limit prepared upload bytes for ordinary OpenAI Responses submit.",
            ),
        ] = None,
        max_output_tokens: Annotated[
            int | None,
            typer.Option(
                min=1,
                help="Require a prepared output cap at or below this per-member limit.",
            ),
        ] = None,
        advance_waves: Annotated[
            bool,
            typer.Option(
                "--advance-waves",
                help="Submit eligible original wave jobs during collect --wait.",
            ),
        ] = False,
        original_only: Annotated[
            bool,
            typer.Option(
                "--original-only",
                help="Require an ordinary Anthropic wave run without a registered retry.",
            ),
        ] = False,
        progress_jsonl: Annotated[
            bool,
            typer.Option(
                "--progress-jsonl",
                help="Stream Batch progress on stderr (collect --json only). Managed collection also supports Windows.",
            ),
        ] = False,
        expected_create_proof_sha256: Annotated[
            str | None,
            typer.Option(help="Bind collection to the saved original create proof."),
        ] = None,
        expected_cancel_seal: Annotated[
            str | None,
            typer.Option(
                "--expected-seal",
                help="Original managed Batch seal for local stop or provider cancellation.",
            ),
        ] = None,
        publish_settled_cut: Annotated[
            bool,
            typer.Option(
                help="Register an audit cut when ordinary rubric collection settles."
            ),
        ] = False,
        json_output: Annotated[bool, typer.Option("--json")] = False,
    ) -> None:
        name = ctx.command.name

        def retry_selection() -> RetrySelection | None:
            if expected_cancel_seal is not None and name not in ("cancel", "stop"):
                raise LifecycleError(
                    "validation", "--expected-seal requires batch stop or cancel"
                )
            if name == "stop" and (
                expected_cancel_seal is None
                or any(
                    (source := ctx.get_parameter_source(parameter)) is not None
                    and source.name == "COMMANDLINE"
                    for parameter in ctx.params
                    if parameter
                    not in {"run", "store", "expected_cancel_seal", "json_output"}
                )
            ):
                raise LifecycleError(
                    "validation",
                    "Batch stop accepts only the saved run, store, expected seal and JSON output option",
                )
            if original_job_offset is not None and (name != "status" or refresh):
                raise LifecycleError(
                    "validation", "--original-job-offset requires local batch status"
                )
            if original_only and name not in ("collect", "resume"):
                raise LifecycleError(
                    "validation", "--original-only requires batch collect or resume"
                )
            if original_only and advance_waves:
                raise LifecycleError(
                    "validation",
                    "--original-only cannot be combined with --advance-waves",
                )
            if gemini_retry_download and (name != "collect" or wait):
                raise LifecycleError(
                    "validation",
                    "--gemini-retry-download requires batch collect without --wait",
                )
            if publish_settled_cut and name != "collect":
                raise LifecycleError(
                    "validation", "--publish-settled-cut requires batch collect"
                )
            if expected_create_proof_sha256 is not None and name not in (
                "collect",
                "resume",
            ):
                raise LifecycleError(
                    "validation", "Create proof requires batch collect or resume"
                )
            if name != "submit" and any(
                value is not None
                for value in (max_members, max_input_bytes, max_output_tokens)
            ):
                raise LifecycleError(
                    "validation", "Submission limits require batch submit"
                )
            if progress_jsonl and (name != "collect" or not json_output):
                raise LifecycleError(
                    "validation", "--progress-jsonl requires batch collect --json"
                )
            if wait and name != "collect":
                raise LifecycleError("validation", "--wait requires batch collect")
            if wait_seconds is not None and (name != "collect" or not wait):
                raise LifecycleError(
                    "validation", "--wait-seconds requires batch collect --wait"
                )
            if advance_waves and (name != "collect" or not wait):
                raise LifecycleError(
                    "validation", "--advance-waves requires batch collect --wait"
                )
            interval_source = ctx.get_parameter_source("poll_interval_seconds")
            if (
                not wait
                and interval_source is not None
                and interval_source.name == "COMMANDLINE"
            ):
                raise LifecycleError(
                    "validation", "--poll-interval-seconds requires --wait"
                )
            if wait and any(
                source is not None and source.name == "COMMANDLINE"
                for field in ("retry_task", "retry_id", "allow_completed")
                for source in (ctx.get_parameter_source(field),)
            ):
                raise LifecycleError(
                    "validation", "batch wait cannot accept retry options"
                )
            if retry_task:
                if name != "resume" or retry_id is None:
                    raise LifecycleError(
                        "validation",
                        "batch retry requires resume, selected tasks and --retry-id",
                    )
                return RetrySelection(
                    task_ids=tuple(retry_task),
                    operation_id=retry_id,
                    allow_completed=allow_completed,
                )
            if retry_id is not None or allow_completed:
                raise LifecycleError(
                    "validation", "batch retry controls require selected tasks"
                )
            return None

        if name == "status" and not refresh:

            def local_status():
                retry_selection()
                if openai_study_seal is not None or openai_keyring_seal is not None:
                    raise LifecycleError(
                        "validation",
                        "OpenAI study Batch status requires --refresh when given a seal",
                    )
                if anthropic_study_seal is not None:
                    raise LifecycleError(
                        "validation",
                        "Local Batch status does not accept an Anthropic study approval",
                    )
                if gemini_keyring_seal is not None:
                    raise LifecycleError(
                        "validation", "Gemini keyring Batch status requires --refresh"
                    )
                if gemini_developer_seal is not None or gemini_vertex_seal is not None:
                    raise LifecycleError(
                        "validation",
                        "Gemini Batch status requires --refresh when given a seal",
                    )
                result = get_batch_status(
                    run, store=store, original_job_offset=original_job_offset or 0
                )
                if _mock_supplied(ctx):
                    from judgmentllm.lifecycle import get_run

                    provider = get_run(run, store=store).provider
                    label = {"openai": "an OpenAI", "gemini": "a Gemini"}.get(provider)
                    if label is not None:
                        raise LifecycleError(
                            "validation",
                            f"mock controls cannot configure {label} Batch run",
                        )
                return result

            perform(local_status, human_summary=_batch_status_summary)
            return

        def run_control() -> BatchRunStatusV1:
            retry = retry_selection()
            if name == "stop":
                return stop_batch(run, store=store, expected_seal=expected_cancel_seal)
            controls: dict[str, int | float] = {
                "poll_interval_seconds": poll_interval_seconds,
            }
            deadline_source = ctx.get_parameter_source("deadline_seconds")
            if deadline_source is not None and deadline_source.name != "DEFAULT":
                controls["deadline_seconds"] = deadline_seconds
            row_source = ctx.get_parameter_source("max_result_rows")
            if row_source is not None and row_source.name != "DEFAULT":
                controls["max_result_rows"] = max_result_rows
            io_source = ctx.get_parameter_source("max_io_steps")
            if io_source is not None and io_source.name != "DEFAULT":
                controls["max_io_steps"] = max_io_steps
            if max_polls is not None:
                controls["max_polls"] = max_polls
            options = BatchControlOptionsV1.model_validate(controls)
            arguments = BatchContinuationV1(
                store=store,
                spec=load_run_spec(config) if config else None,
                use_frozen_snapshot=use_frozen_snapshot,
                mock=BatchMockOptions(
                    ledger_path=mock_ledger,
                    fixture_path=mock_fixture,
                    reconciliation_available=not mock_no_reconciliation,
                    retrieval_available=not mock_no_retrieval,
                    limits=BatchLimitsV1(max_members=mock_max_members),
                )
                if _mock_supplied(ctx)
                else None,
                options=options,
                expected_create_proof_sha256=expected_create_proof_sha256,
                publish_settled_cut=publish_settled_cut,
                original_only=original_only,
                retry=retry,
                gemini_keyring_seal=gemini_keyring_seal,
                gemini_developer_seal=gemini_developer_seal,
                gemini_vertex_seal=gemini_vertex_seal,
                gemini_retry_download=gemini_retry_download,
                anthropic_study_seal=anthropic_study_seal,
                openai_study_seal=openai_study_seal,
                openai_keyring_seal=openai_keyring_seal,
                submit_limits=BatchSubmitLimitsV1(
                    max_members=max_members,
                    max_input_bytes=max_input_bytes,
                    max_output_tokens=max_output_tokens,
                )
                if any(
                    value is not None
                    for value in (max_members, max_input_bytes, max_output_tokens)
                )
                else None,
            )
            if name == "collect":
                return collect_batch(
                    run,
                    wait=wait,
                    wait_seconds=wait_seconds,
                    advance_waves=advance_waves,
                    progress=batch_progress
                    if progress_jsonl or terminal_progress_enabled()
                    else None,
                    **arguments,
                )
            if name == "cancel":
                return cancel_batch(
                    run, expected_cancel_seal=expected_cancel_seal, **arguments
                )
            function = {
                "submit": submit_batch,
                "status": poll_batch,
                "resume": resume_batch,
            }[str(name)]
            return function(run, **arguments)

        perform(
            run_control,
            processing=True,
            human_summary=_batch_status_summary if name in ("cancel", "stop") else None,
            inspect_on_error=expected_create_proof_sha256 is None
            and not publish_settled_cut
            and not original_only,
        )

    for name in ("submit", "status", "collect", "resume", "cancel", "stop"):
        group.command(name, cls=ProjectRunCommand)(control)


def _batch_status_summary(status: BatchRunStatusV1) -> tuple[str, ...]:
    jobs = status.original_progress
    lines = [f"Run {status.run_id}: {status.run_status}"]
    if jobs is not None:
        lines.extend(
            (
                f"Original jobs: {jobs.prepared} prepared, {jobs.accepted} accepted, "
                f"{jobs.unsubmitted} unsubmitted, {jobs.uncertain} uncertain.",
                f"Accepted jobs: {jobs.observed_processing} observed processing, "
                f"{jobs.observed_terminal} observed terminal, "
                f"{jobs.accepted_without_status} awaiting provider status.",
                f"Physical attempts without a local result: {status.batch.missing_members}.",
            )
        )
    capacity = status.processing_capacity
    if capacity is not None:
        lines.append(
            f"Configured {capacity.basis} allowance: {capacity.amount} {capacity.unit.replace('_', ' ')}."
        )
        lines.append(
            f"Known local reservations: {capacity.known_reserved}. Known local remaining: {capacity.known_remaining}."
            if capacity.known_reserved is not None
            else "The local credential scope has no verified reservation yet."
        )
    if jobs is not None and jobs.previously_capacity_deferred:
        lines.append(
            f"Still unsubmitted after a recorded local capacity deferral: {jobs.previously_capacity_deferred}."
        )
    if status.batch.accepted_collection_pending:
        lines.append("Accepted jobs still have results to collect locally.")
    if status.provider_pressure:
        lines.append(
            "A rate-limit response was recorded for an unresolved provider operation. Acceptance remains uncertain."
        )
    if status.batch.local_stop:
        lines.append(
            "Local scheduling stopped. Collect the original jobs to recover available results."
        )
        if status.executor_active:
            lines.append(
                "The active executor may still settle work admitted before local stop."
            )
    cancellation = status.batch.managed_cancellation
    if cancellation is not None:
        lines.append(
            f"Provider cancel acknowledged for {cancellation.acknowledged} job(s). "
            f"{cancellation.unresolved} request(s) remain unresolved."
        )
    if (report := status.cancel_pass) is not None:
        lines.append(
            f"Selected {report.selected} job(s). Acknowledged {report.acknowledged}, "
            f"unknown {report.unknown}, terminal {report.skipped_terminal}, "
            f"already cancelling {report.skipped_cancel_pending}, "
            f"status read failed {report.read_failed}, refused before sending "
            f"{report.refused_before_forward}, unattempted {report.unattempted}."
        )
        if report.additional_eligible:
            lines.append(
                "Additional jobs were outside this snapshot. Request cancellation explicitly again."
            )
        if report.budget_exhausted:
            lines.append(
                "Cancellation reached the invocation limit. Inspect the original saved run."
            )
    if jobs is not None and jobs.uncertain:
        lines.append(
            "Keep this original. Collect accepted jobs and reconcile the uncertain operation before submitting replacement work."
        )
    elif jobs is not None and jobs.unsubmitted and not status.batch.local_stop:
        lines.append(
            "Use batch collect --wait --advance-waves on this run when capacity is available. Collect-only leaves unsubmitted jobs queued."
        )
    return tuple(lines)


def _mock_supplied(ctx: typer.Context) -> bool:
    return any(
        source is not None and source.name == "COMMANDLINE"
        for name in ctx.params
        if name.startswith("mock_")
        for source in (ctx.get_parameter_source(name),)
    )
