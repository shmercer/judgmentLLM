"""Fresh-process regeneration after a checked Decisions cut is selected."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from time import sleep
from typing import Any

import pytest
from fixture_artifacts import windows_fixture_home
from test_decisions_lifecycle import native_spec
from typer.testing import CliRunner

from judgmentllm import storage
from judgmentllm.cli import app
from judgmentllm.cli_controls import ControlEnvelope
from judgmentllm.decisions import handoff, managed_cuts
from judgmentllm.decisions.handoff import DecisionsHandoffReportV5
from judgmentllm.decisions.interpretation import interpret_decisions, outcome_vector
from judgmentllm.decisions.managed_cuts import (
    freeze_decisions_cut,
    materialize_decisions_cut,
    open_portable_decisions_handoff,
)
from judgmentllm.execution.managed_decisions import (
    claim_managed_decisions_work,
    forward_managed_decisions,
    recover_managed_decisions_response,
    retain_decisions_response,
)
from judgmentllm.execution.retry import authorize_subset_retry
from judgmentllm.execution.session import (
    ExecutionWork,
    result_provenance,
)
from judgmentllm.io import write_results_jsonl
from judgmentllm.lifecycle import (
    cancel_run,
    get_run,
    list_runs,
    publish_decisions_results,
    read_decisions_results,
    resume_run,
)
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence._authority_io import qualify_volume
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_backup import (
    create_verified_backup,
    verify_detached_backup,
)
from judgmentllm.persistence.authority_capacity import AuthorityStorageReport
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.evidence import (
    UsageRevision,
    publish_usage_revision,
)
from judgmentllm.persistence.hashing import bytes_digest, semantic_digest
from judgmentllm.persistence.models import (
    ArtifactIdentity,
    AttemptRecord,
    IntegrityError,
    RetryAuthorizationError,
)
from judgmentllm.persistence.transport_receipts import read_transport_commitment
from judgmentllm.preparation import freezing
from judgmentllm.preparation.decisions import (
    DecisionsPreparedRun,
    prepare_managed_decisions_run,
)
from judgmentllm.providers.decisions_mock import (
    DecisionsScenarioV1,
    MockDecisionsAdapter,
)
from judgmentllm.providers.protocol import TransportNotSubmitted
from judgmentllm.transport import physical_identity


class _StatWithCreationTime:
    def __init__(self, info: os.stat_result) -> None:
        self._info = info
        self.st_ctime_ns = info.st_ctime_ns - 100

    def __getattr__(self, name: str) -> Any:
        # Forward native platform fields, including Windows reparse attributes.
        return getattr(self._info, name)


def _model_windows_cut_timestamps(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    change_time_offset: Callable[[], int] = lambda: 0,
) -> None:
    lstat = Path.lstat

    def named(value: Path) -> os.stat_result | _StatWithCreationTime:
        info = lstat(value)
        return _StatWithCreationTime(info) if value == path else info

    monkeypatch.setattr(Path, "lstat", named)
    monkeypatch.setattr(managed_cuts, "_WINDOWS", True, raising=False)
    monkeypatch.setattr(freezing, "_WINDOWS", True)

    def change_time(fd: int) -> int:
        return os.fstat(fd).st_ctime_ns + change_time_offset()

    monkeypatch.setattr(freezing, "_windows_change_time_reader", lambda: change_time)


@pytest.fixture
def portable_artifact(tmp_path: Path) -> tuple[ArtifactStore, ArtifactIdentity, Path]:
    payload = b"original\n"
    root = tmp_path / "portable"
    objects = root / "objects"
    for directory in (root, objects, objects / bytes_digest(payload)[:2]):
        directory.mkdir(mode=0o700)
    store = ArtifactStore(root, bounded_reads=True)
    artifact = store.put(payload)
    path = store.verify(artifact)
    assert path is not None
    return store, artifact, path


def test_portable_stream_accepts_distinct_windows_timestamp_meanings(
    portable_artifact: tuple[ArtifactStore, ArtifactIdentity, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, artifact, path = portable_artifact
    _model_windows_cut_timestamps(path, monkeypatch)

    checked = managed_cuts._checked_portable_stream  # pyright: ignore[reportPrivateUsage]
    with checked(store.root, artifact) as (stream, digest):
        actual = stream.read()
        digest(actual)
        assert actual == b"original\n"


def test_portable_stream_rejects_modeled_windows_change_time_only(
    portable_artifact: tuple[ArtifactStore, ArtifactIdentity, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, artifact, path = portable_artifact
    before = path.stat()
    change_time_offset = 0
    _model_windows_cut_timestamps(
        path, monkeypatch, change_time_offset=lambda: change_time_offset
    )

    checked = managed_cuts._checked_portable_stream  # pyright: ignore[reportPrivateUsage]
    with (
        pytest.raises(
            IntegrityError, match="snapshot differs from its byte commitment"
        ),
        checked(store.root, artifact) as (stream, digest),
    ):
        digest(stream.read())
        change_time_offset = 100

    after = path.stat()
    assert after.st_mtime_ns == before.st_mtime_ns
    assert after.st_ctime_ns == before.st_ctime_ns
    assert path.read_bytes() == b"original\n"


@pytest.mark.skipif(os.name != "posix", reason="Uses POSIX directory permissions")
def test_portable_stream_rejects_group_writable_ancestry(
    portable_artifact: tuple[ArtifactStore, ArtifactIdentity, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, artifact, path = portable_artifact
    path.parent.chmod(0o770)
    _model_windows_cut_timestamps(path, monkeypatch)

    checked = managed_cuts._checked_portable_stream  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(IntegrityError, match="trusted directory permissions"):
        with checked(store.root, artifact):
            pytest.fail("Opened a snapshot through a group-writable directory")


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows NTFS metadata")
def test_portable_stream_checks_native_windows_metadata(
    private_directory: Path,
) -> None:
    qualify_volume(private_directory)
    store = ArtifactStore(private_directory / "portable", bounded_reads=True)
    payload = b"original\n"
    artifact = store.put(payload)
    path = store.verify(artifact)
    assert path is not None

    checked = managed_cuts._checked_portable_stream  # pyright: ignore[reportPrivateUsage]
    with checked(store.root, artifact) as (stream, digest):
        actual = stream.read()
        assert actual == payload
        digest(actual)
        original = freezing.signature(path, stream)
        assert original.inode != 0
        assert os.path.samestat(path.lstat(), os.fstat(stream.fileno()))

    try:
        with (
            pytest.raises(
                IntegrityError, match="snapshot differs from its byte commitment"
            ),
            checked(store.root, artifact) as (stream, digest),
        ):
            digest(stream.read())
            before = freezing.signature(path, stream)
            # Let the native clock advance, then change only the read-only flag.
            sleep(0.025)
            path.chmod(stat.S_IREAD)
            after = freezing.signature(path, stream)
            assert after.ctime_ns != before.ctime_ns
            assert after == before.model_copy(update={"ctime_ns": after.ctime_ns})
            assert path.read_bytes() == payload
    finally:
        path.chmod(stat.S_IREAD | stat.S_IWRITE)


@pytest.mark.skipif(os.name == "nt", reason="Uses POSIX mutation and link fixtures")
@pytest.mark.parametrize("windows", [False, True])
@pytest.mark.parametrize("change", ["metadata", "leaf", "ancestor", "root"])
def test_portable_stream_rejects_changed_original(
    portable_artifact: tuple[ArtifactStore, ArtifactIdentity, Path],
    monkeypatch: pytest.MonkeyPatch,
    windows: bool,
    change: str,
) -> None:
    store, artifact, path = portable_artifact
    if windows:
        _model_windows_cut_timestamps(path, monkeypatch)

    with (
        pytest.raises(
            IntegrityError,
            match="snapshot|artifact|reference|source path and open descriptor differ",
        ),
        managed_cuts._checked_portable_stream(store.root, artifact) as (stream, digest),  # pyright: ignore[reportPrivateUsage]
    ):
        retained = stream.read()
        digest(retained)
        if change == "metadata":
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns - 1_000_000_000))
        elif change == "leaf":
            replacement = path.with_name("replacement")
            replacement.write_bytes(retained)
            replacement.replace(path)
        elif change == "ancestor":
            ancestor = path.parent
            moved = ancestor.rename(ancestor.with_name("relocated"))
            ancestor.symlink_to(moved, target_is_directory=True)
        else:
            moved = store.root.rename(store.root.with_name("relocated"))
            path.parent.mkdir(parents=True)
            path.hardlink_to(moved / path.relative_to(store.root))


@pytest.fixture
def private_directory() -> Iterator[Path]:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError:
        pytest.skip("Managed storage requires the exact qualified native runtime")
    if sys.platform == "win32":
        with windows_fixture_home() as root:
            yield root
    else:
        with tempfile.TemporaryDirectory(
            prefix=".managed-cut-", dir=Path.home()
        ) as path:
            yield Path(path)


@pytest.mark.r_interop
@pytest.mark.serial
def test_installed_cut_error_stays_private_at_rscript_exit(tmp_path: Path) -> None:
    # Exercise the real diagnostic without an outer R handler that could hide
    # Rscript's default uncaught-condition printer.
    driver = (
        Path(__file__).resolve().parents[1] / "scripts/r-release/verify-installed.R"
    )
    source = driver.read_text(encoding="utf-8")
    start = source.index("    checked_cut <- function")
    end = source.index("    first <- checked_cut(", start)
    probe = tmp_path / "diagnostic.R"
    probe.write_text(
        source[start:end]
        + 'choice <- "/private/synthetic-destination"\n'
        + 'checked_cut("recover", stop(errorCondition(choice, category = "execution")))\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        ["Rscript", "--vanilla", str(probe)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert "Decisions recover failed (execution)" in result.stdout
    assert "synthetic-destination" not in result.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX creation masks")
@pytest.mark.parametrize("mask", [0o002, 0o022, 0o077])
def test_private_decisions_destination_under_inherited_mask(
    private_directory: Path, mask: int
) -> None:
    root = private_directory
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    run_id = "private-cut"
    adapter = MockDecisionsAdapter(root / "mock-service.sqlite3")
    with prepare_managed_decisions_run(
        native_spec(root / "inputs"),
        store=catalog.root,
        run_id=run_id,
        context=adapter.transport_context,
    ):
        pass

    destination = root / "missing" / "result-cut"
    with pytest.raises(LifecycleError, match="No Decisions cut is bound"):
        publish_decisions_results(
            run_id, store=catalog.root, destination=destination, recover=True
        )
    assert not destination.parent.exists()
    # A POSIX double slash must use the same verified parent and binding.
    requested = Path("/" + str(destination)) if mask == 0o002 else destination
    previous = os.umask(mask)
    try:
        cut = publish_decisions_results(
            run_id, store=catalog.root, destination=requested, snapshot=True
        )
    finally:
        os.umask(previous)
    for path in (destination.parent, destination):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
    receipt = (destination / "handoff.json").read_bytes()
    assert (
        publish_decisions_results(
            run_id, store=catalog.root, destination=destination, recover=True
        )
        == cut
    )

    assert (destination / "handoff.json").read_bytes() == receipt

    # An already shared export is neither repaired nor silently replaced.
    destination.chmod(0o775)
    for recover in (True, False):
        with pytest.raises(LifecycleError, match="Keep the original run"):
            publish_decisions_results(
                run_id,
                store=catalog.root,
                destination=requested,
                recover=recover,
                snapshot=not recover,
            )
        assert stat.S_IMODE(destination.stat().st_mode) == 0o775
        assert (destination / "handoff.json").read_bytes() == receipt
    with pytest.raises(LifecycleError, match="Keep the original run"):
        publish_decisions_results(
            run_id, store=catalog.root, destination=destination / "other", snapshot=True
        )
    assert not (destination / "other").exists()


def test_earlier_cut_regenerates_after_result_and_usage_admission(
    private_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = private_directory
    spec = native_spec(root / "inputs")
    run_id = "frozen-001"
    adapter = MockDecisionsAdapter(root / "mock-service.sqlite3")
    catalog = ManagedCatalog(root / "active")
    catalog.bootstrap()
    with prepare_managed_decisions_run(
        spec, store=catalog.root, run_id=run_id, context=adapter.transport_context
    ) as prepared:
        assert isinstance(prepared, DecisionsPreparedRun)
        manifest_sha256 = prepared.manifest_sha256
        (attempt,) = prepared.repository.iter_attempts(run_id)
        physical = physical_identity(run_id, attempt.request_uid, attempt.attempt_id)
        dependency = prepared.dependency_for_request(attempt.request_uid)
        wire = prepared.prepare_transport_attempt(dependency, physical)
        prompt = prepared.repository.get_artifact(run_id, wire.prompt_sha256)
    work = ExecutionWork(
        dependency,
        wire,
        attempt.attempt_id,
        physical.submission_id,
        physical.correlation_id,
    )
    with managed_executor(catalog, run_id) as owner:
        submission = claim_managed_decisions_work(owner, adapter, spec, work)

        def lose_acknowledgment(_stage: str, _identity: str) -> None:
            raise TimeoutError("synthetic interruption before local acceptance")

        with pytest.raises(TimeoutError, match="before local acceptance"):
            asyncio.run(
                forward_managed_decisions(
                    owner,
                    adapter,
                    spec,
                    work,
                    submission,
                    evidence_bytes=512 * 1024,
                    admission_limit=1024**2,
                    fault=lose_acknowledgment,
                )
            )

    # The first owner exits after the synthetic service accepts the request,
    # before any local acknowledgment is committed. Reconcile from its ledger.
    recovered_adapter = MockDecisionsAdapter(root / "mock-service.sqlite3")
    with managed_executor(
        catalog, run_id, recovery_operation=physical.submission_id
    ) as owner:
        response = asyncio.run(
            recover_managed_decisions_response(owner, recovered_adapter, work)
        )
        assert response is not None
        receipt = retain_decisions_response(owner, spec, work, response)
        assert receipt.response_receipt is not None and receipt.retained is not None
        assert retain_decisions_response(owner, spec, work, response) == receipt
        interpreted = interpret_decisions(
            adapter.parse_decisions(response, wire), spec, dependency, wire
        )
        results = tuple(
            result_provenance(
                row,
                spec,
                manifest_sha256=manifest_sha256,
                prompt_path=prompt.relative_path,
                raw_path=receipt.retained.relative_path,
            )
            for row in interpreted.results
        )
        vector = outcome_vector(
            interpreted,
            results,
            wire,
            observation_id=receipt.response_receipt.observation_id,
            response_sha256=bytes_digest(response.raw),
        )
        interrupted = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                """
import os
import sys
from judgmentllm.decisions.managed_cuts import freeze_decisions_cut
from judgmentllm.persistence.authority import ManagedCatalog

def interrupt(stage, cut_id):
    if stage == 'before_cut_seal':
        print(cut_id, flush=True)
        os._exit(73)

freeze_decisions_cut(ManagedCatalog(sys.argv[1]), sys.argv[2],
                     max_companion_bytes=1024**2, fault=interrupt)
""",
                str(catalog.root),
                run_id,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert interrupted.returncode == 73, (interrupted.stdout, interrupted.stderr)
        unsealed_id = interrupted.stdout.strip()
        assert len(unsealed_id) == 64
        unsealed_destination = root / "unsealed-output"
        with pytest.raises(LifecycleError, match="no committed projection seal"):
            publish_decisions_results(
                run_id,
                store=catalog.root,
                cut_id=unsealed_id,
                destination=unsealed_destination,
            )
        assert not (unsealed_destination / "handoff.json").exists()
        earlier = freeze_decisions_cut(catalog, run_id, max_companion_bytes=1024**2)
        assert earlier.selection.cut_id == unsealed_id
        assert earlier.result_rows == 0
        failed_destination = root / "failed-output"

        def fail_write(*args: object, **kwargs: object) -> None:
            raise OSError("synthetic loss during publication")

        with monkeypatch.context() as fail:
            fail.setattr(ArtifactStore, "publish_reference", fail_write)
            with pytest.raises(LifecycleError, match=earlier.selection.cut_id):
                publish_decisions_results(
                    run_id,
                    store=catalog.root,
                    snapshot=True,
                    destination=failed_destination,
                )
        assert not (failed_destination / "handoff.json").exists()
        with owner.repository() as repository:
            assert repository.commit_decisions_group(
                vector, results, owner_token=owner.owner.token
            )
            assert not repository.commit_decisions_group(
                vector, results, owner_token=owner.owner.token
            )
        before_revision = freeze_decisions_cut(
            catalog, run_id, max_companion_bytes=1024**2
        )
        assert before_revision.result_rows == 3
        with monkeypatch.context() as fail:
            fail.setattr(ArtifactStore, "publish_reference", fail_write)
            with pytest.raises(LifecycleError, match=before_revision.selection.cut_id):
                publish_decisions_results(
                    run_id,
                    store=catalog.root,
                    snapshot=True,
                    destination=root / "failed-populated-output",
                )
        with owner.repository() as repository:
            revised_usage = receipt.usage.model_copy(update={"input_tokens": 37})
            revision = UsageRevision(
                usage=revised_usage,
                revision_id="revision-001",
                revision_number=1,
                source="synthetic.authoritative",
            )
            with repository.transaction():
                publish_usage_revision(repository.receipt_store(run_id), revision)
            repository.append_usage_revision(revision, owner_token=owner.owner.token)
            assert (
                repository.authoritative_usage(run_id, submission.submission_id)
                == revised_usage
            )

    recovered_from_binding = publish_decisions_results(
        run_id, store=catalog.root, destination=failed_destination, recover=True
    )
    assert isinstance(recovered_from_binding, DecisionsHandoffReportV5)
    assert recovered_from_binding.coverage == earlier.coverage
    assert recovered_from_binding.result_high_water_mark == 0
    assert (
        publish_decisions_results(
            run_id, store=catalog.root, destination=failed_destination, snapshot=True
        )
        == recovered_from_binding
    )
    with pytest.raises(LifecycleError):
        publish_decisions_results(
            run_id,
            store=catalog.root,
            destination=failed_destination,
            cut_id=before_revision.selection.cut_id,
        )

    # A valid receipt for the same original and a later cut is not the
    # selection that was reserved at this destination.
    alternate = root / "alternate-output"
    publish_decisions_results(
        run_id, store=catalog.root, destination=alternate, snapshot=True
    )
    receipt_path = failed_destination / "handoff.json"
    original_receipt = receipt_path.read_bytes()
    receipt_path.unlink()
    shutil.copytree(alternate, failed_destination, dirs_exist_ok=True)
    with pytest.raises(LifecycleError, match="integrity") as rejected:
        publish_decisions_results(
            run_id, store=catalog.root, destination=failed_destination, recover=True
        )
    assert "bound cut" in str(rejected.value.__context__)
    receipt_path.unlink()
    receipt_path.write_bytes(original_receipt)
    assert (
        publish_decisions_results(
            run_id, store=catalog.root, destination=failed_destination, recover=True
        )
        == recovered_from_binding
    )

    recovered_path = root / "recovered"
    child = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from judgmentllm.cli import app; app()",
            "results",
            "publish-decisions",
            "--run",
            run_id,
            "--store",
            str(catalog.root),
            "--cut-id",
            earlier.selection.cut_id,
            "--destination",
            str(recovered_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 0, (child.stdout, child.stderr)
    envelope = ControlEnvelope.model_validate_json(child.stdout)
    report = DecisionsHandoffReportV5.model_validate(
        envelope.data | {"run_id": envelope.run_id, "artifacts": envelope.artifacts}
    )
    assert report.coverage == earlier.coverage
    assert report.result_high_water_mark == earlier.selection.result_high_water
    failure_path = root / "full-output"
    args = [
        "results",
        "publish-decisions",
        "--run",
        run_id,
        "--store",
        str(catalog.root),
        "--cut-id",
        earlier.selection.cut_id,
        "--destination",
    ]
    runner = CliRunner()
    probe_available = storage.available_storage

    def constrain_output(path: Path) -> int | None:
        return 0 if path in (recovered_path, failure_path) else probe_available(path)

    with monkeypatch.context() as shortage:
        shortage.setattr(storage, "available_storage", constrain_output)
        reused = runner.invoke(app, [*args, str(recovered_path), "--json"])
        blocked = runner.invoke(app, [*args, str(failure_path), "--json"])
    assert reused.exit_code == 0, reused.output
    assert ControlEnvelope.model_validate_json(reused.stdout) == envelope
    assert blocked.exit_code == 1, blocked.output
    failure = json.loads(blocked.stdout)["data"]["storage_failure"]
    assert failure["phase"] == "publishing a managed Decisions cut"
    assert failure["location"] == str(failure_path)
    assert failure["cut_id"] == earlier.selection.cut_id
    assert failure["available_bytes"] == 0 and failure["required_bytes"] > 0
    assert not (failure_path / "handoff.json").exists()

    def filesystem_full(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "synthetic exhausted output filesystem")

    with monkeypatch.context() as shortage:
        shortage.setattr(ArtifactStore, "publish_reference", filesystem_full)
        stopped = runner.invoke(app, [*args, str(failure_path), "--json"])
    assert stopped.exit_code == 1, stopped.output
    actual_failure = json.loads(stopped.stdout)["data"]["storage_failure"]
    assert actual_failure["cut_id"] == earlier.selection.cut_id
    assert actual_failure["location"] == str(failure_path)
    assert not (failure_path / "handoff.json").exists()
    resumed = runner.invoke(app, [*args, str(failure_path), "--json"])
    assert resumed.exit_code == 0, resumed.output
    assert json.loads(resumed.stdout)["data"]["handoff_sha256"] == report.handoff_sha256
    assert earlier.results.sha256 == bytes_digest(b"")
    recovered = ArtifactStore(recovered_path, create=False)
    assert recovered.read(earlier.results) == b""
    earlier, earlier_bundle = materialize_decisions_cut(
        catalog,
        run_id,
        earlier.selection.cut_id,
        recovered,
        max_companion_bytes=1024**2,
    )
    later = freeze_decisions_cut(catalog, run_id, max_companion_bytes=1024**2)
    later, later_bundle = materialize_decisions_cut(
        catalog,
        run_id,
        later.selection.cut_id,
        ArtifactStore(root / "later"),
        max_companion_bytes=1024**2,
    )
    expected_path = root / "expected.jsonl"
    write_results_jsonl(expected_path, results)
    assert later.results.sha256 == bytes_digest(expected_path.read_bytes())
    assert later.result_rows == len(results) == 3
    assert before_revision.results == later.results
    old_destination = root / "recovered-populated"
    populated = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from judgmentllm.cli import app; app()",
            "results",
            "publish-decisions",
            "--run",
            run_id,
            "--store",
            str(catalog.root),
            "--cut-id",
            before_revision.selection.cut_id,
            "--destination",
            str(old_destination),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    populated_envelope = ControlEnvelope.model_validate_json(populated.stdout)
    populated_artifacts = ArtifactStore(old_destination, create=False)
    assert (
        populated_artifacts.read(before_revision.results) == expected_path.read_bytes()
    )
    assert populated_envelope.data["coverage"] == before_revision.coverage.model_dump(
        mode="json"
    )
    # Shrink the legacy/inline byte ceiling to expose accidental reuse by
    # managed detached verification without building another large fixture.
    streamed_path = root / "streamed"
    with monkeypatch.context() as legacy_limit:
        legacy_limit.setattr(handoff, "_ROWS_LIMIT", 256)
        streamed = publish_decisions_results(
            run_id,
            store=catalog.root,
            cut_id=before_revision.selection.cut_id,
            destination=streamed_path,
        )
        assert isinstance(streamed, DecisionsHandoffReportV5)
        reopened = open_portable_decisions_handoff(
            run_id, streamed_path, streamed.handoff_sha256
        )
        assert reopened == streamed
        assert reopened.coverage == before_revision.coverage
        assert reopened.coverage.admitted_assessments == before_revision.result_rows
        results_identity = before_revision.results
        assert results_identity.byte_length > 256
        relative = results_identity.relative_path
        assert relative is not None
        corrupt = streamed_path / relative
        original_bytes = corrupt.read_bytes()
        corrupt.write_bytes(original_bytes + b"\n")
        with pytest.raises(IntegrityError, match="committed byte length"):
            open_portable_decisions_handoff(
                run_id, streamed_path, streamed.handoff_sha256
            )
        corrupt.write_bytes(original_bytes)
        assert (
            ArtifactStore(streamed_path, create=False).read(results_identity)
            == original_bytes
        )
    _, original_usage_bundle = materialize_decisions_cut(
        catalog,
        run_id,
        before_revision.selection.cut_id,
        ArtifactStore(root / "original-usage"),
        max_companion_bytes=1024**2,
    )
    assert original_usage_bundle.totals.input_tokens == receipt.usage.input_tokens
    assert original_usage_bundle.totals.known_invocations == 1
    assert earlier_bundle.totals.input_tokens == receipt.usage.input_tokens
    assert later_bundle.totals.input_tokens == 37
    assert (
        earlier_bundle.totals.known_invocations
        == later_bundle.totals.known_invocations
        == 1
    )
    with authority_repository(catalog, read_only=True) as repository:
        assert len(tuple(repository.iter_attempts(run_id))) == 1
        assert len(tuple(repository.iter_submissions(run_id))) == 1
    assert adapter.ledger.acceptance_count() == 1
    assert adapter.submit_calls == adapter.forward_entries == 1
    assert recovered_adapter.submit_calls == recovered_adapter.forward_entries == 0
    resumed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from judgmentllm.cli import app; app()",
            "runs",
            "resume",
            "--run",
            run_id,
            "--store",
            str(catalog.root),
            "--decisions-progress",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert ControlEnvelope.model_validate_json(resumed.stdout).run_status == "completed"
    assert '"stage":"recovering"' in resumed.stderr
    assert '"stage":"settled"' in resumed.stderr
    assert adapter.ledger.acceptance_count() == 1
    status = get_run(run_id, store=catalog.root)
    assert status.decisions is not None and status.attempts == 1 and status.results == 3
    (listed,) = list_runs(store=catalog.root).runs
    assert listed.storage_estimate is not None and status.storage_estimate is not None
    assert (
        listed.storage_estimate.pending_requests
        == status.storage_estimate.pending_requests
        == 0
    )
    assert listed.model_copy(update={"storage_estimate": None}) == status.model_copy(
        update={"storage_estimate": None}
    )

    def authorize(*, allow_completed: bool = False) -> AttemptRecord:
        return authorize_subset_retry(
            run_id,
            store=catalog.root,
            adapter=recovered_adapter,
            task_ids=(results[0].task_id,),
            operation_id="explicit-retry-001",
            spec=spec,
            allow_completed=allow_completed,
        )

    with pytest.raises(RetryAuthorizationError, match="requires explicit permission"):
        authorize()
    authorized = authorize(allow_completed=True)
    assert authorize(allow_completed=True) == authorized
    assert authorized.attempt_number == 2 and authorized.state == "prepared"
    with authority_repository(catalog, read_only=True) as repository:
        retry_transport = read_transport_commitment(
            repository.receipt_store(run_id), authorized.attempt_id
        )
        assert retry_transport is not None
        assert (
            retry_transport.parent_commitment_sha256
            == wire.transport_commitment.commitment_sha256
        )
        assert repository.attempt_task_ids(run_id, authorized.attempt_id) == (
            results[0].task_id,
        )
    assert recovered_adapter.submit_calls == 0
    backup_path = root / "backup"
    backup = create_verified_backup(catalog, backup_path)
    assert backup.backup.run_count == 1 and backup.backup.retained_objects > 0
    backup_name = backup.backup.database.relative_path
    assert backup_name is not None
    probe = storage.available_storage
    fresh_destination = root / "fresh-backup"

    def available(path: Path) -> int | None:
        return 0 if path in {backup_path, fresh_destination} else probe(path)

    with monkeypatch.context() as shortage:
        shortage.setattr(storage, "available_storage", available)
        assert create_verified_backup(catalog, backup_path) == backup
        with pytest.raises(storage.StorageWriteError) as blocked:
            create_verified_backup(catalog, fresh_destination)
        assert blocked.value.location == str(fresh_destination)
        assert blocked.value.required_bytes == backup.backup.database.byte_length
    assert not (fresh_destination / "backup.json").exists()
    with (
        catalog.snapshot() as source,
        closing(
            sqlite3.connect(
                f"{(backup_path / backup_name).as_uri()}?mode=ro&immutable=1", uri=True
            )
        ) as detached,
    ):
        for table, expected_count in (
            ("results", 3),
            ("attempts", 2),
            ("submissions", 2),
            ("usage_revisions", 2),
            ("authority_cuts", 3),
        ):
            original = [tuple(row) for row in source.execute(f"SELECT * FROM {table}")]
            assert len(original) == expected_count
            assert set(original) == set(detached.execute(f"SELECT * FROM {table}"))
    # The credential-free verifier gets only the research directory and the
    # caller's exact receipt digest. The backend need not open an active store.
    catalog.root.rename(root / "active-offline")
    assert verify_detached_backup(backup_path, backup.receipt_sha256) == backup
    reopened = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from judgmentllm.cli import app; app()",
            "results",
            "open-decisions",
            "--run",
            run_id,
            "--handoff-sha256",
            report.handoff_sha256,
            "--destination",
            str(recovered_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert reopened.returncode == 0, (reopened.stdout, reopened.stderr)
    envelope = ControlEnvelope.model_validate_json(reopened.stdout)
    assert (
        DecisionsHandoffReportV5.model_validate(
            envelope.data | {"run_id": envelope.run_id, "artifacts": envelope.artifacts}
        )
        == report
    )
    delivered = read_decisions_results(
        run_id,
        store=None,
        destination=recovered_path,
        handoff_sha256=report.handoff_sha256,
    )
    assert delivered.jsonl == "" and delivered.artifact_sha256 == earlier.results.sha256
    with (backup_path / backup_name).open("r+b") as database:
        database.write(b"tampered")
    with pytest.raises(IntegrityError, match="committed database"):
        verify_detached_backup(backup_path, backup.receipt_sha256)


def test_managed_nonacceptance_requires_original_reconciliation(
    private_directory: Path,
) -> None:
    spec = native_spec(private_directory / "inputs")
    catalog = ManagedCatalog(private_directory / "active")
    catalog.bootstrap()
    ledger = catalog.root / "mock-service.sqlite3"
    scenario = DecisionsScenarioV1(transport="not_submitted")
    adapter = MockDecisionsAdapter(ledger, scenario=scenario)
    run_id = "not-accepted"
    with prepare_managed_decisions_run(
        spec, store=catalog.root, run_id=run_id, context=adapter.transport_context
    ) as prepared:
        (attempt,) = prepared.repository.iter_attempts(run_id)
        physical = physical_identity(run_id, attempt.request_uid, attempt.attempt_id)
        dependency = prepared.dependency_for_request(attempt.request_uid)
        wire = prepared.prepare_transport_attempt(dependency, physical)
    work = ExecutionWork(
        dependency,
        wire,
        attempt.attempt_id,
        physical.submission_id,
        physical.correlation_id,
    )
    with managed_executor(catalog, run_id) as owner:
        submission = claim_managed_decisions_work(owner, adapter, spec, work)
        with pytest.raises(TransportNotSubmitted):
            asyncio.run(
                forward_managed_decisions(
                    owner,
                    adapter,
                    spec,
                    work,
                    submission,
                    evidence_bytes=512 * 1024,
                    admission_limit=1024**2,
                )
            )
    assert get_run(run_id, store=catalog.root).unresolved_submissions == 1
    storage = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from judgmentllm.cli import app; app()",
            "runs",
            "storage",
            "--store",
            str(catalog.root),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    envelope = ControlEnvelope.model_validate_json(storage.stdout)
    assert envelope.command == "runs storage"
    report = AuthorityStorageReport.model_validate(envelope.data)
    assert report.database_bytes > 0 and report.wal_bytes > 0
    assert report.reserved_bytes > 512 * 1024
    cancelled = cancel_run(run_id, store=catalog.root)
    assert cancelled.run_status == "cancelled" and cancelled.unresolved_submissions == 1
    assert cancel_run(run_id, store=catalog.root).run_status == "cancelled"
    recovered = resume_run(run_id, store=catalog.root)
    assert recovered.run_status == "cancelled"
    assert recovered.unresolved_submissions == 0
    repeated = resume_run(run_id, store=catalog.root)
    assert repeated.run_status == "cancelled" and repeated.unresolved_submissions == 0
    assert repeated.decisions_progress == recovered.decisions_progress
    with authority_repository(catalog, read_only=True) as repository:
        assert repository.get_attempt(run_id, work.attempt_id).state == "not_submitted"
        name = semantic_digest(
            "managed-decisions-nonacceptance-v1", submission.submission_id
        )
        proof = repository.receipt_store(run_id).read_reference(
            f"decisions-nonacceptance/{name}.json", max_bytes=4096
        )
        assert b'"outcome":"not_submitted"' in proof
    assert adapter.forward_entries == 1
