"""Real installed-console death and fresh-process recovery of filtered wire output."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from csv import DictReader
from pathlib import Path
from typing import Any

import pytest
from test_decisions_contracts import pair_spec
from test_openai_decisions_sdk import spec_for

import judgmentllm
from judgmentllm.config import RunSpecV4
from judgmentllm.execution.retry import prepare_subset_retry
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.decisions_account import (
    OpenAIDecisionsAccountProofV1,
    account_proof_reference,
    read_account_proof,
)
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError, NotFoundError
from judgmentllm.persistence.ownership import ExecutorOwnership, executor_is_active
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.decisions import DecisionsPreparedRun
from judgmentllm.providers.openai_decisions import OpenAIDecisionsAdapter

HOOK = Path(__file__).parent / "fixtures/openai_decisions"
OFFLINE_LAUNCHER = HOOK.parent / "decisions_parity/run_offline.py"


def cli(
    root: Path,
    *args: str,
    crash: str = "",
    crash_on_occurrence: int = 1,
    interrupt: str = "",
    filtered: bool = True,
    choice_confidence: bool = False,
    key: str | None = "synthetic-decisions-key",
    deny_credential_lookup: bool = False,
    offline_auth: bool = False,
    queued_schedule: Path | None = None,
    python: Path | None = None,
    entrypoint: Path | None = None,
    stop_before_ordinal: int | None = None,
    rotate_credential_to: str | None = None,
    account_publication_fault: str = "",
) -> subprocess.CompletedProcess[str]:
    root.mkdir(parents=True, exist_ok=True)
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "LANG",
            "LC_ALL",
            "SystemRoot",
            "WINDIR",
            "TEMP",
            "TMP",
            "TMPDIR",
        )
        if key in os.environ
    }
    env.update(
        HOME=str(root),
        DECISIONS_FIXTURE_ROOT=str(root),
        DECISIONS_FIXTURE_FILTER="1" if filtered else "0",
        DECISIONS_FIXTURE_CRASH=crash,
        DECISIONS_FIXTURE_CRASH_ON_OCCURRENCE=str(crash_on_occurrence),
        DECISIONS_FIXTURE_INTERRUPT=interrupt,
        DECISIONS_FIXTURE_DENY_CREDENTIAL_LOOKUP="1" if deny_credential_lookup else "0",
        DECISIONS_FIXTURE_OFFLINE_AUTH="1" if offline_auth else "0",
        DECISIONS_FIXTURE_ACCOUNT_PUBLICATION_FAULT=account_publication_fault,
    )
    if rotate_credential_to is not None:
        env["DECISIONS_FIXTURE_ROTATE_CREDENTIAL_TO"] = rotate_credential_to
    if choice_confidence:
        env["DECISIONS_FIXTURE_CHOICE_CONFIDENCE"] = "1"
    elif key is not None and not offline_auth:
        env["OPENAI_API_KEY"] = key
    if queued_schedule is not None:
        env["DECISIONS_FIXTURE_QUEUED_SCHEDULE"] = str(queued_schedule)
    if stop_before_ordinal is not None:
        env["DECISIONS_FIXTURE_STOP_BEFORE_ORDINAL"] = str(stop_before_ordinal)
    executable = python or Path(sys.executable)
    console = entrypoint or executable.with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    result = subprocess.run(
        [
            str(executable),
            "-I",
            "-B",
            str(OFFLINE_LAUNCHER.resolve()),
            str((HOOK / "sitecustomize.py").resolve()),
            str(console),
            *args,
            "--json",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "UNSAFE_WIRE_CANARY" not in result.stdout + result.stderr
    for credential in (key, rotate_credential_to):
        if credential is not None:
            assert credential not in result.stdout + result.stderr
    return result


def control(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert result.returncode in (0, 3), (result.stdout, result.stderr)
    data = json.loads(result.stdout)
    assert data["schema_version"] == 1
    return data


@pytest.mark.parametrize("pending_state", ["prepared", "claimed"])
def test_mixed_bulk_live_legacy_retry_allows_independent_work(
    tmp_path: Path, pending_state: str
) -> None:
    spec = spec_for(tmp_path / "inputs", sources=4, maximum=3)
    config = tmp_path / "run.json"
    document = spec.model_dump(mode="json", exclude_unset=True)
    document["execution"].update(mode="bulk_live", concurrency=1)
    config.write_text(json.dumps(document), encoding="utf-8")
    store = tmp_path / "store"
    store_option = ("--store", str(store))
    # The optional historical interpreter reproduces the upgrade against a
    # locally installed base. Standard tests use the same journal writer and
    # synthesize the legacy explicit authorization through its lower-level API.
    historical = os.environ.get("JUDGMENTLLM_TEST_DECISIONS_LEGACY_PYTHON")
    legacy_python = Path(historical).absolute() if historical else None
    started = control(
        cli(
            tmp_path,
            "run",
            "--config",
            str(config),
            *store_option,
            python=legacy_python,
            stop_before_ordinal=1,
        )
    )
    assert started["data"]["results"] == 3
    run_id = started["run_id"]
    run = ("--run", run_id, *store_option)
    crash = cli(
        tmp_path,
        "resume",
        *run,
        crash="after_submit",
        python=legacy_python,
        stop_before_ordinal=2,
    )
    assert crash.returncode == 79, (crash.stdout, crash.stderr)
    crash = cli(
        tmp_path,
        "resume",
        *run,
        crash="after_evidence_commit",
        python=legacy_python,
        stop_before_ordinal=3,
    )
    assert crash.returncode == 79, (crash.stdout, crash.stderr)
    staged = cli(
        tmp_path,
        str(store),
        run_id,
        pending_state,
        key=None,
        deny_credential_lookup=True,
        python=legacy_python,
        entrypoint=HOOK / "legacy_retry.py",
    )
    assert staged.returncode == 0, (staged.stdout, staged.stderr)
    legacy_origin = (tmp_path / "import-origin.txt").read_text()
    forwarding_log = tmp_path / "forwarding.jsonl"
    original_forwards = forwarding_log.read_bytes()
    assert len(original_forwards.splitlines()) == 3
    with Repository(store) as repository:
        committed, held, uncertain, received, untouched = repository.iter_attempts(
            run_id
        )
        assert [a.state for a in (committed, held, uncertain, received, untouched)] == [
            "normalized",
            pending_state,
            "uncertain",
            "response_saved",
            "prepared",
        ]
        held_submission = repository.get_submission_for_attempt(run_id, held.attempt_id)
        assert (
            held_submission is not None and held_submission.certainty == "not_started"
        )
        assert held.authorization_id == "legacy-retry"
        original_rows = tuple(repository.iter_results(run_id))
        assert [row.status for row in original_rows] == [
            "complete",
            "invalid",
            "complete",
        ]

    resumed = cli(tmp_path, "resume", *run, filtered=False)
    data = control(resumed)["data"]
    assert (
        resumed.returncode == 3
        and data["decisions"]["held_account_unverified_retries"] == 1
    )
    if historical:
        assert (tmp_path / "import-origin.txt").read_text() != legacy_origin
    assert data["successful_results"] == 7 and data["unsuccessful_results"] == 2
    assert data["unresolved_submissions"] == 1 and data["retry_operations"] == 1
    assert data["submission_certainty"]["unknown"] == 1
    assert data["submission_certainty"]["not_started"] == 1
    assert data["decisions"]["known_invocations"] == 3
    assert data["decisions"]["input_tokens"] is None
    with Repository(store) as repository:
        final_attempts = tuple(repository.iter_attempts(run_id))
        assert final_attempts[:3] == (committed, held, uncertain)
        final_received, final_first_send = final_attempts[3:]
        assert (final_received.attempt_id, final_first_send.attempt_id) == (
            received.attempt_id,
            untouched.attempt_id,
        )
        assert final_received.state == final_first_send.state == "normalized"
        assert (
            repository.get_submission_for_attempt(run_id, held.attempt_id)
            == held_submission
        )
        rows = tuple(repository.iter_results(run_id))
        assert rows[:3] == original_rows
        assert [row.attempt_id for row in rows[3:]] == [received.attempt_id] * 3 + [
            untouched.attempt_id
        ] * 3
    all_forwards = forwarding_log.read_bytes()
    assert all_forwards.startswith(original_forwards)
    assert len(all_forwards.splitlines()) == len(set(all_forwards.splitlines())) == 4

    status = control(
        cli(tmp_path, "runs", "status", *run, key=None, deny_credential_lookup=True)
    )
    assert status["data"]["decisions"]["held_account_unverified_retries"] == 1
    replay = cli(tmp_path, "resume", *run, key=None, deny_credential_lookup=True)
    assert replay.returncode == 3
    assert control(replay)["data"]["decisions"] == status["data"]["decisions"]
    bundle = control(
        cli(
            tmp_path,
            "results",
            "provenance",
            *run,
            key=None,
            deny_credential_lookup=True,
        )
    )
    physical = next(
        f["artifact"]
        for f in bundle["data"]["manifest"]["files"]
        if f["name"] == "physical.jsonl"
    )
    run_directory = Path(status["artifacts"]["run_directory"])
    physicals = [
        json.loads(line)
        for line in (run_directory / physical["relative_path"])
        .read_bytes()
        .splitlines()
    ]
    original_hold = next(
        row for row in physicals if row["identity"]["attempt_id"] == held.attempt_id
    )
    assert original_hold["identity"]["submission_id"] == held_submission.submission_id
    assert original_hold["invocation_evidence"] == "not_started"
    assert original_hold["state"] == "prepared" and "reservation" not in original_hold
    assert forwarding_log.read_bytes() == all_forwards
    assert not (tmp_path / "unexpected-credential-lookup").exists()


def test_installed_retry_reports_unverified_original_account(tmp_path: Path) -> None:
    spec = spec_for(tmp_path, traits=3, maximum=3)
    scope = "declared-synthetic-project"
    config = tmp_path / "run.json"
    config.write_text(
        spec.model_copy(update={"account_scope": scope}).model_dump_json(),
        encoding="utf-8",
    )
    store = ("--store", str(tmp_path / "store"))
    original_key = "synthetic-original-decisions-key"
    changed_key = "synthetic-changed-decisions-key"
    historical = os.environ.get("JUDGMENTLLM_TEST_DECISIONS_LEGACY_PYTHON")
    legacy_python = Path(historical).absolute() if historical else None
    started = control(
        cli(
            tmp_path,
            "run",
            "--config",
            str(config),
            *store,
            key=original_key,
            python=legacy_python,
        )
    )
    assert started["status"] == "partial"
    run_id = started["run_id"]
    run = ("--run", run_id, *store)
    manifest = json.loads(Path(started["artifacts"]["manifest"]).read_bytes())
    assert manifest["production_context"]["account_scope"] == scope

    exported = control(cli(tmp_path, "results", "export", *run))
    original_path = Path(exported["artifacts"]["export"])
    original = original_path.read_bytes()
    rows = [json.loads(line) for line in original.splitlines()]
    assert [row["status"] for row in rows] == ["complete", "invalid", "complete"]
    forwarding_log = tmp_path / "forwarding.jsonl"
    original_forwards = forwarding_log.read_bytes()
    assert len(original_forwards.splitlines()) == 1

    for command, key in (
        (("resume",), changed_key),
        (("runs", "resume"), original_key),
        (("resume",), None),
    ):
        denied = cli(
            tmp_path,
            *command,
            *run,
            "--retry-task",
            rows[1]["task_id"],
            "--retry-id",
            "retry-original",
            key=key,
            deny_credential_lookup=True,
        )
        assert denied.returncode == 2, (denied.stdout, denied.stderr)
        reply = json.loads(denied.stdout)
        assert reply["schema_version"] == 1
        assert reply["status"] == "error"
        assert reply["run_id"] == run_id
        assert reply["run_status"] == started["run_status"]
        assert reply["error"]["category"] == "retry_account_unverified"
        assert reply["error"]["retryable"] is False
        for private in (scope, original_key, changed_key):
            assert private not in denied.stdout + denied.stderr

    recovered = control(
        cli(tmp_path, "resume", *run, key=None, deny_credential_lookup=True)
    )
    assert recovered["data"]["retry_operations"] == 0
    assert recovered["data"]["attempts"] == started["data"]["attempts"] == 1
    assert control(cli(tmp_path, "results", "export", *run)) == exported
    assert original_path.read_bytes() == original
    assert forwarding_log.read_bytes() == original_forwards
    assert not (tmp_path / "unexpected-credential-lookup").exists()
    if historical:
        with ReadOnlyRepository(store[1]) as repo:
            (submission,) = repo.iter_submissions(run_id)
            artifacts = ArtifactStore(repo.run_directory(run_id), create=False)
            assert (
                read_account_proof(repo, artifacts, run_id, submission.submission_id)
                is None
            )


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_installed_account_proof_tracks_each_actual_sender(
    tmp_path: Path, mode: str
) -> None:
    spec = spec_for(tmp_path / "inputs", sources=3, maximum=3)
    document = spec.model_dump(mode="json", exclude_unset=True)
    document["account_scope"] = "same-declared-scope"
    document["execution"].update(mode=mode, concurrency=1)
    config = tmp_path / "run.json"
    config.write_text(json.dumps(document), encoding="utf-8")
    store = tmp_path / "store"
    keys = ("synthetic-sender-A", "synthetic-sender-B")
    prepared = control(
        cli(
            tmp_path,
            "runs",
            "prepare",
            "--config",
            str(config),
            "--run",
            "001",
            "--store",
            str(store),
            key=None,
            deny_credential_lookup=True,
        )
    )
    seal = prepared["data"]["preparation"]["source_manifest_sha256"]
    identity = ("--run", "001", "--store", str(store))
    start = ("runs", "start", *identity, "--preparation-seal", seal)
    first = control(cli(tmp_path, *start, key=keys[0], stop_before_ordinal=1))
    assert first["data"]["decisions"]["known_invocations"] == 1
    forwards = tmp_path / "forwarding.jsonl"
    first_forward = forwards.read_bytes()
    assert len(first_forward.splitlines()) == 1

    stopped = cli(
        tmp_path,
        *start,
        key=keys[0],
        stop_before_ordinal=2,
        crash="after_decisions_account_commit",
    )
    assert stopped.returncode == 79, (stopped.stdout, stopped.stderr)
    assert forwards.read_bytes() == first_forward
    recovered = control(cli(tmp_path, *start, key=keys[1]))
    assert recovered["data"]["decisions"]["known_invocations"] == 2
    assert recovered["data"]["retry_operations"] == 0
    with ReadOnlyRepository(store) as repo:
        submissions = list(repo.iter_submissions("001"))
        assert [s.certainty for s in submissions] == ["accepted", "unknown", "accepted"]
        first_attempt = submissions[0].attempt_id
        assert first_attempt is not None
        assert len(repo.get_results_for_attempt("001", first_attempt)) == 3
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        proofs: list[OpenAIDecisionsAccountProofV1] = []
        for submission, key in zip(
            submissions, (keys[0], keys[0], keys[1]), strict=True
        ):
            proof = read_account_proof(repo, artifacts, "001", submission.submission_id)
            assert proof is not None and proof.matches_credential(key)
            assert proof.manifest_sha256 == seal
            assert not proof.matches_credential(keys[1 - keys.index(key)])
            proofs.append(proof)
        assert len({proof.nonce for proof in proofs}) == 3
        first_id = submissions[0].submission_id
        reference = artifacts.reference_path(account_proof_reference(first_id))
        reference.unlink()
        reference.write_bytes(canonical_bytes(proofs[2]))
        with pytest.raises(IntegrityError, match="credential proof is invalid"):
            read_account_proof(repo, artifacts, "001", first_id)
        reference.write_bytes(
            canonical_bytes(proofs[0].model_copy(update={"key_mac": "0" * 64}))
        )
        with pytest.raises(IntegrityError, match="credential proof is invalid"):
            read_account_proof(repo, artifacts, "001", first_id)
        reference.write_bytes(canonical_bytes(proofs[0]))

    all_forwards = forwards.read_bytes()
    assert len(set(all_forwards.splitlines())) == 2
    replay = control(cli(tmp_path, *start, key=None, deny_credential_lookup=True))
    assert replay["data"]["decisions"] == recovered["data"]["decisions"]
    assert forwards.read_bytes() == all_forwards
    exported = control(cli(tmp_path, "results", "export", *identity, key=None))
    provenance = control(cli(tmp_path, "results", "provenance", *identity, key=None))
    output = Path(exported["artifacts"]["export"]).read_bytes()
    for file in provenance["data"]["manifest"]["files"]:
        output += (artifacts.root / file["artifact"]["relative_path"]).read_bytes()
    assert all(proof.key_mac.encode() not in output for proof in proofs)
    assert all(proof.nonce.encode() not in output for proof in proofs)
    for path in store.rglob("*"):
        if path.is_file():
            assert all(key.encode() not in path.read_bytes() for key in keys)
    assert not (tmp_path / "unexpected-credential-lookup").exists()


def prepare_account_boundary_run(root: Path, mode: str) -> tuple[Path, tuple[str, ...]]:
    spec = spec_for(root / "inputs", sources=2, maximum=3)
    document = spec.model_dump(mode="json", exclude_unset=True)
    document["execution"].update(mode=mode, concurrency=1)
    config = root / "run.json"
    config.write_text(json.dumps(document), encoding="utf-8")
    store = root / "store"
    run = ("--run", "001", "--store", str(store))
    prepared = control(
        cli(root, "runs", "prepare", "--config", str(config), *run, key=None)
    )
    seal = prepared["data"]["preparation"]["source_manifest_sha256"]
    return store, ("runs", "start", *run, "--preparation-seal", seal)


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_installed_same_executor_refuses_changed_credential(
    tmp_path: Path, mode: str
) -> None:
    store, start = prepare_account_boundary_run(tmp_path, mode)
    original = "synthetic-initial-executor-key"
    replacement = "synthetic-replacement-executor-key"
    refused = cli(tmp_path, *start, key=original, rotate_credential_to=replacement)
    forwards = tmp_path / "forwarding.jsonl"
    first_forward = forwards.read_bytes()
    assert len(first_forward.splitlines()) == 1
    assert refused.returncode == 1, (refused.stdout, refused.stderr)
    assert json.loads(refused.stdout)["error"]["category"] == "execution"
    with ReadOnlyRepository(store) as repo:
        first, second = repo.iter_submissions("001")
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        proof = read_account_proof(repo, artifacts, "001", first.submission_id)
        assert proof is not None and proof.matches_credential(original)
        assert not proof.matches_credential(replacement)
        assert first.certainty == "accepted"
        assert read_account_proof(repo, artifacts, "001", second.submission_id) is None
    # The synthetic rotation happened after the second send intent committed.
    # A fresh process reconciles that intent without forwarding it.
    replay = control(cli(tmp_path, *start, key=None, deny_credential_lookup=True))
    assert replay["data"]["decisions"]["known_invocations"] == 1
    assert replay["data"]["submission_certainty"]["unknown"] == 1
    assert replay["data"]["retry_operations"] == 0
    assert forwards.read_bytes() == first_forward
    assert not (tmp_path / "unexpected-credential-lookup").exists()


@pytest.mark.skipif(os.name != "posix", reason="real SIGINT to the SDK executor")
@pytest.mark.parametrize("mode", ["live", "bulk_live"])
def test_installed_openai_rearms_interrupted_account_bound_attempt(
    tmp_path: Path, mode: str
) -> None:
    store, start = prepare_account_boundary_run(tmp_path, mode)
    original = "synthetic-initial-executor-key"
    replacement = "synthetic-replacement-executor-key"
    forwards = tmp_path / "forwarding.jsonl"
    interrupted = cli(
        tmp_path, *start, key=original, interrupt="after_decisions_account_commit"
    )
    assert interrupted.returncode == 130, (interrupted.stdout, interrupted.stderr)
    assert not forwards.exists()
    with ReadOnlyRepository(store) as repository:
        first = next(repository.iter_submissions("001"))
        artifacts = ArtifactStore(repository.run_directory("001"), create=False)
        proof = read_account_proof(repository, artifacts, "001", first.submission_id)
        assert proof is not None and proof.matches_credential(original)
        assert repository.has_local_interruption("001", first.submission_id)

    rejected = cli(tmp_path, *start, key=replacement)
    assert rejected.returncode == 1, (rejected.stdout, rejected.stderr)
    assert not forwards.exists()
    with ReadOnlyRepository(store) as repository:
        assert repository.has_local_interruption("001", first.submission_id)
        assert repository.local_untouched_requests("001") == 1

    resumed = control(cli(tmp_path, *start, key=original, filtered=False))
    assert resumed["data"]["attempts"] == 2
    assert resumed["data"]["successful_results"] == 6
    assert resumed["data"]["decisions"]["known_invocations"] == 2
    forward_rows = forwards.read_bytes().splitlines()
    assert len(forward_rows) == len(set(forward_rows)) == 2
    with ReadOnlyRepository(store) as repository:
        assert (
            repository.get_submission("001", first.submission_id).certainty
            == "accepted"
        )
        assert (
            read_account_proof(repository, artifacts, "001", first.submission_id)
            == proof
        )
        assert all(
            attempt.attempt_number == 1 for attempt in repository.iter_attempts("001")
        )


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
@pytest.mark.parametrize("fault", ["interrupt", "lose-owner"])
def test_installed_unregistered_account_reference_cannot_authorize_forwarding(
    tmp_path: Path, mode: str, fault: str
) -> None:
    store, start = prepare_account_boundary_run(tmp_path, mode)
    stopped = cli(tmp_path, *start, account_publication_fault=fault)
    if fault == "interrupt":
        assert stopped.returncode == 79, (stopped.stdout, stopped.stderr)
    else:
        assert stopped.returncode == 1, (stopped.stdout, stopped.stderr)
        error = json.loads(stopped.stdout)["error"]
        assert error["category"] == "execution" and "ownership" in error["message"]
    forwards = tmp_path / "forwarding.jsonl"
    assert not forwards.exists()
    with ReadOnlyRepository(store) as repo:
        first = next(repo.iter_submissions("001"))
        assert first.state == "submitting"
        assert executor_is_active(repo, "001") is False
        assert (repo.get_owner("001") is not None) == (fault == "interrupt")
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        reference = artifacts.reference_path(
            account_proof_reference(first.submission_id)
        )
        orphan = reference.read_bytes()
        with pytest.raises(NotFoundError):
            repo.get_registered_artifact("001", bytes_digest(orphan))
        with pytest.raises(IntegrityError, match="credential proof is invalid"):
            read_account_proof(repo, artifacts, "001", first.submission_id)

    key = "synthetic-unrelated-original-key"
    recovered = control(cli(tmp_path, *start, key=key))
    assert recovered["data"]["decisions"]["known_invocations"] == 1
    assert recovered["data"]["submission_certainty"]["unknown"] == 1
    assert recovered["data"]["retry_operations"] == 0
    original_forward = forwards.read_bytes()
    assert len(original_forward.splitlines()) == 1
    with ReadOnlyRepository(store) as repo:
        uncertain, accepted = repo.iter_submissions("001")
        assert uncertain.submission_id == first.submission_id
        assert uncertain.certainty == "unknown" and accepted.certainty == "accepted"
        proof = read_account_proof(repo, artifacts, "001", accepted.submission_id)
        assert proof is not None and proof.matches_credential(key)
        with pytest.raises(IntegrityError, match="credential proof is invalid"):
            read_account_proof(repo, artifacts, "001", first.submission_id)
    assert reference.read_bytes() == orphan
    replay = control(cli(tmp_path, *start, key=None, deny_credential_lookup=True))
    assert replay["data"]["decisions"] == recovered["data"]["decisions"]
    assert forwards.read_bytes() == original_forward
    assert not (tmp_path / "unexpected-credential-lookup").exists()


@pytest.mark.parametrize("pending_state", ["prepared", "claimed"])
def test_installed_legacy_retry_refusal_preserves_partial_run(
    tmp_path: Path, pending_state: str
) -> None:
    spec = spec_for(tmp_path / "inputs", traits=3, maximum=3)
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    store = tmp_path / "store"
    started = control(
        cli(tmp_path, "run", "--config", str(config), "--store", str(store))
    )
    assert started["run_status"] == "partial"
    run_id = started["run_id"]
    run = ("--run", run_id, "--store", str(store))
    export = control(cli(tmp_path, "results", "export", *run))
    original = Path(export["artifacts"]["export"]).read_bytes()
    forwarding_log = tmp_path / "forwarding.jsonl"
    forwards = forwarding_log.read_bytes()
    assert len(forwards.splitlines()) == 1

    # Reconstruct a legacy unsent retry under ownership without starting execution.
    adapter = OpenAIDecisionsAdapter(spec.model)
    with (
        Repository(store) as repository,
        ExecutorOwnership(repository, run_id) as owned,
    ):
        assert owned.owner is not None
        token = owned.owner.token
        with open_prepared_run(run_id, store=store, owner_token=token) as prepared:
            assert isinstance(prepared, DecisionsPreparedRun)
            assert prepared.context() == adapter.transport_context
            rows = tuple(repository.iter_results(run_id))
            assert [row.status for row in rows] == ["complete", "invalid", "complete"]
            failed = rows[1]
            pending = prepare_subset_retry(
                prepared,
                adapter,
                dependency=prepared.dependency_for_request(failed.request_uid),
                task_ids=(failed.task_id,),
                operation_id="legacy-retry",
                owner_token=token,
            )
        if pending_state == "claimed":
            with repository.execution_transaction(run_id, token):
                repository.transition("attempt", run_id, pending.attempt_id, "claimed")
                repository.transition("request", run_id, pending.request_uid, "active")
                repository.transition("task", run_id, failed.task_id, "active")
        before = repository.summary(run_id)
        attempts = tuple(repository.iter_attempts(run_id))
        submissions = tuple(repository.iter_submissions(run_id))
        assert before.state == "partial" and before.retry_operations == 1
        assert [attempt.state for attempt in attempts] == ["normalized", pending_state]
        assert [submission.state for submission in submissions] == [
            "resolved",
            "prepared",
        ]
        event_cut = repository.connection.execute(
            "SELECT MAX(event_seq) FROM events"
        ).fetchone()[0]

    denied = cli(tmp_path, "resume", *run, key=None, deny_credential_lookup=True)
    assert denied.returncode == 2, (denied.stdout, denied.stderr)
    reply = json.loads(denied.stdout)
    assert reply["schema_version"] == 1
    assert reply["status"] == "error"
    assert reply["run_id"] == run_id
    assert reply["run_status"] == "partial"
    assert reply["error"]["category"] == "retry_account_unverified"
    assert reply["error"]["retryable"] is False
    assert reply["data"]["decisions"]["held_account_unverified_retries"] == 1
    with Repository(store) as repository:
        assert repository.summary(run_id) == before
        assert repository.get_owner(run_id) is None
        assert executor_is_active(repository, run_id) is False
        assert tuple(repository.iter_attempts(run_id)) == attempts
        assert tuple(repository.iter_submissions(run_id)) == submissions
        assert tuple(repository.iter_results(run_id)) == rows
        assert (
            repository.connection.execute(
                "SELECT 1 FROM events WHERE run_id=? AND event_seq>? AND kind='transition'",
                (run_id, event_cut),
            ).fetchone()
            is None
        )
    exported = control(cli(tmp_path, "results", "export", *run))
    assert Path(exported["artifacts"]["export"]).read_bytes() == original
    assert forwarding_log.read_bytes() == forwards
    assert not (tmp_path / "unexpected-credential-lookup").exists()


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_missing_choice_confidence_keeps_question_evidence(
    tmp_path: Path, capture: str
) -> None:
    base = pair_spec(tmp_path / "inputs", criteria=6)
    spec = RunSpecV4.model_validate(
        base.model_dump()
        | {"provider": "openai", "endpoint": "decisions", "model": "gpt-6-luna"}
        | {
            "capture": capture,
            "execution": base.execution.model_dump() | {"concurrency": 1},
        }
    )
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    store = tmp_path / "store"

    def command(*args: str, crash: str = "") -> subprocess.CompletedProcess[str]:
        return cli(
            tmp_path,
            *args,
            "--store",
            str(store),
            filtered=False,
            choice_confidence=True,
            crash=crash,
            crash_on_occurrence=4,
        )

    run = command(
        "run",
        "--config",
        str(config),
        crash="after_receipt" if capture == "full" else "",
    )
    if capture == "full":
        assert run.returncode == 79, run.stderr
        with Repository(store) as repo:
            run_id = repo.connection.execute("SELECT run_id FROM runs").fetchone()[0]
        run = command("resume", "--run", run_id)
    assert run.returncode == 3, (run.stdout, run.stderr)
    run_id = control(run)["run_id"]
    args = ("--run", run_id)
    manifest = control(command("results", "provenance", *args))["data"]["manifest"]
    export = control(
        command(
            "results",
            "export",
            *args,
            "--format",
            "jsonl",
            "--view",
            "canonical",
            "--high-water-mark",
            str(manifest["result_high_water_mark"]),
        )
    )
    run_root = Path(export["artifacts"]["run_directory"])

    def companion(name: str) -> Path:
        artifact = next(f["artifact"] for f in manifest["files"] if f["name"] == name)
        path = run_root / artifact["relative_path"]
        assert bytes_digest(path.read_bytes()) == artifact["sha256"]
        return path

    physicals = {
        p["identity"]["attempt_id"]: p
        for p in map(json.loads, companion("physical.jsonl").read_text().splitlines())
    }
    questions = list(
        map(json.loads, companion("questions.jsonl").read_text().splitlines())
    )
    with companion("questions.csv").open(newline="") as stream:
        assert [
            {k: json.loads(v) for k, v in row.items()} for row in DictReader(stream)
        ] == questions
    results = {
        r["task_id"]: r
        for r in map(
            json.loads, Path(export["artifacts"]["export"]).read_text().splitlines()
        )
    }
    assert (
        len(physicals)
        == len((tmp_path / "forwarding.jsonl").read_text().splitlines())
        == 4
    )
    assert len(questions) == len(results) == 24
    orientations: set[tuple[str, ...]] = set()
    for member in questions:
        identity = member["identity"]
        physical = physicals[identity["attempt_id"]]
        assert identity == physical["identity"]
        assert member["observation_id"] == physical["observation_id"] is not None
        assert physical["retained_kind"] == "filtered_replay"
        assert (physical["retained_response"]["relative_path"] is None) == (
            capture == "minimal"
        )
        assert physical["raw_response"] is None
        assert "choice_evidence" not in json.dumps(physical["validation"])
        question = member["question"]
        result = results.pop(question["task_id"])
        assert result["attempt_id"] == identity["attempt_id"]
        assert result["request_uid"] == identity["request_uid"]
        pair = question["pair"]
        assert result["original_order"] == pair["original_order"] == ["001", "002"]
        assert result["presented_order"] == pair["presented_order"]
        assert result["pair_uid"] == pair["pair_uid"]
        trait = question["trait_id"]
        assert (
            result["source_pair_uid"] == pair["source_pair_uid"] == f"criterion-{trait}"
        )
        presented = tuple(pair["presented_order"])
        orientations.add(presented)
        answer = member["answer"]
        assert answer["key"] == question["key"]
        assert answer["answer_type"] == "choice"
        assert answer["answer_ordinals"] == [int(trait) - 1]
        assert result["status"] == member["status"]
        values = tuple(
            result[k] for k in ("winner_id", "p_left", "p_right", "confidence")
        )
        if trait == "03":
            assert result["status"] == "complete"
            assert values == ("001", 0.2, 0.8, 0.7)
        else:
            assert (
                result["status"] == "invalid"
                and result["error_kind"] == "invalid_output"
            )
            assert values == (None, None, None, None)
        if trait in {"01", "02"}:
            assert answer["choice_evidence"] == {
                "schema_version": 1,
                "choice_evidence_version": 1,
                "winner_id": "001",
                "probabilities": [0.2, 0.8] if presented[0] == "001" else [0.8, 0.2],
                "confidence": None,
                "confidence_state": "omitted" if trait == "01" else "null",
            }
        else:
            assert "choice_evidence" not in answer
    assert not results and orientations == {("001", "002"), ("002", "001")}
    assert (
        Path((tmp_path / "import-origin.txt").read_text())
        == Path(judgmentllm.__file__).resolve()
    )


@pytest.mark.parametrize(
    "stage",
    [
        "manifest_published",
        "after_evidence_receipt",
        "after_receipt",
        "during_evidence_transaction",
        "during_member_validation",
        "after_decisions_outcome_artifact",
        "during_result_transaction",
    ],
)
def test_filtered_death_replays_same_siblings_without_forwarding(
    tmp_path: Path, stage: str
) -> None:
    spec = spec_for(tmp_path / "inputs").model_copy(
        update={"account_scope": "fixture-scope"}
    )
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json())
    store = tmp_path / "store"
    crash = cli(
        tmp_path, "run", "--config", str(config), "--store", str(store), crash=stage
    )
    assert crash.returncode == 79, crash.stderr
    with Repository(store) as repo:
        run_id = str(repo.connection.execute("SELECT run_id FROM runs").fetchone()[0])
    recovered = control(cli(tmp_path, "resume", "--run", run_id, "--store", str(store)))
    assert recovered["data"]["decisions"]["known_invocations"] == 1
    assert recovered["data"]["decisions"]["input_tokens"] == 120
    with Repository(store) as repo:
        rows = list(repo.iter_results(run_id))
        assert [r.status for r in rows] == ["complete", "invalid", "complete"]
        assert rows[1].error_kind == "invalid_output"
        assert all(r.raw_response_path is None for r in rows)
        assert (
            repo.connection.execute("SELECT count(*) FROM usage_revisions").fetchone()[
                0
            ]
            == 1
        )
    exported = control(
        cli(tmp_path, "results", "provenance", "--run", run_id, "--store", str(store))
    )
    manifest = json.loads(Path(exported["data"]["manifest_path"]).read_text())
    physical_file = next(f for f in manifest["files"] if f["name"] == "physical.jsonl")
    run_root = next((store / "runs").iterdir())
    physical = json.loads(
        (run_root / physical_file["artifact"]["relative_path"]).read_text()
    )
    assert (
        physical["original_response"]["sha256"]
        != physical["retained_response"]["sha256"]
    )
    assert physical["retained_kind"] == "filtered_replay"
    validation = physical["validation"]
    assert validation["unexpected_members"] == 1
    assert [m["answer_ordinals"] for m in validation["members"]] == [[0], [2], [3]]
    questions_file = next(
        f for f in manifest["files"] if f["name"] == "questions.jsonl"
    )
    questions = [
        json.loads(line)
        for line in (run_root / questions_file["artifact"]["relative_path"])
        .read_text()
        .splitlines()
    ]
    assert all(q["whole_response_valid"] is False for q in questions)
    control(cli(tmp_path, "resume", "--run", run_id, "--store", str(store)))
    assert len((tmp_path / "forwarding.jsonl").read_text().splitlines()) == 1
    for path in run_root.rglob("*"):
        if path.is_file():
            assert b"UNSAFE_WIRE_CANARY" not in path.read_bytes()
    assert (
        Path((tmp_path / "import-origin.txt").read_text()).resolve()
        == Path(judgmentllm.__file__).resolve()
    )


def test_minimal_uncommitted_response_stays_held(tmp_path: Path) -> None:
    spec = spec_for(tmp_path / "inputs", capture="minimal")
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json())
    store = tmp_path / "store"
    assert (
        cli(
            tmp_path,
            "run",
            "--config",
            str(config),
            "--store",
            str(store),
            crash="after_receipt",
        ).returncode
        == 79
    )
    with Repository(store) as repo:
        run_id = str(repo.connection.execute("SELECT run_id FROM runs").fetchone()[0])
    report = control(cli(tmp_path, "resume", "--run", run_id, "--store", str(store)))
    assert report["data"]["recovery_required"] is True
    with Repository(store) as repo:
        assert len(list(repo.iter_results(run_id))) == 0
    assert len((tmp_path / "forwarding.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("target", ["derivative", "evidence", "acknowledgment"])
def test_corrupt_filtered_receipts_never_forward_or_fabricate_results(
    tmp_path: Path, target: str
) -> None:
    spec = spec_for(tmp_path / "inputs")
    config = tmp_path / "run.json"
    config.write_text(spec.model_dump_json())
    store = tmp_path / "store"
    assert (
        cli(
            tmp_path,
            "run",
            "--config",
            str(config),
            "--store",
            str(store),
            crash="after_receipt",
        ).returncode
        == 79
    )
    with Repository(store) as repo:
        run_id = str(repo.connection.execute("SELECT run_id FROM runs").fetchone()[0])
        run_root = repo.run_directory(run_id)
    if target == "derivative":
        evidence = json.loads(next((run_root / "evidence").glob("*.json")).read_text())
        path = run_root / evidence["retained"]["relative_path"]
    else:
        directory = "evidence" if target == "evidence" else "acknowledgments"
        path = next((run_root / directory).glob("*.json"))
    path.write_bytes(path.read_bytes() + b" ")
    result = cli(tmp_path, "resume", "--run", run_id, "--store", str(store))
    assert result.returncode not in (0, 3)
    with Repository(store) as repo:
        assert list(repo.iter_results(run_id)) == []
    assert len((tmp_path / "forwarding.jsonl").read_text().splitlines()) == 1
