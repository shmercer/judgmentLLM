"""Original #39 rubric conditions through the installed CLI and pinned OpenAI SDK."""

from __future__ import annotations

import base64
import csv
import gzip
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from batch_clock import batch_clock
from openai_batch_fixture import Service, diagnostic_records, install, specification

from judgmentllm import (
    acollect_batch,
    collect_batch,
    export_batch_provenance,
    get_batch_status,
    native_batch,
    plan_batch_jobs,
    poll_batch,
    resume_batch,
    submit_batch,
)
from judgmentllm.batch_models import (
    BatchControlOptionsV1,
    BatchDiagnosticV1,
    BatchMemberV1,
    OpenAIBatchShardV1,
)
from judgmentllm.config import load_run_spec
from judgmentllm.execution import _openai_batch_admission
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.openai_batch_transport import PreparedOpenAIBatchRequest
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.native_batch import fact, register
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import reconstruct
from judgmentllm.providers import openai_batch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/study-native"
ITEM = "essay_demo_001"
TRAIT = "introductory_sentence"
MECHANISM = "openai.responses.text.format"


@pytest.fixture(scope="module")
def archived_previews() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    def load(name: str) -> list[dict[str, Any]]:
        archive = PACKAGE / f"{name}-previews.jsonl.gz.base64"
        return [
            json.loads(line)
            for line in gzip.decompress(
                base64.b64decode(archive.read_bytes())
            ).splitlines()
        ]

    return {row["name"]: row for row in load("original")}, load("native")


def cli(
    directory: Path,
    *args: str,
    exit_code: int = 0,
    study: bool = False,
    key: str = "synthetic-batch-key",
    cut: str = "",
    keyring: bool = False,
    error_category: str | None = None,
    error_message: str | None = None,
    full_envelope: bool = False,
    timeout_seconds: float = 35,
) -> dict[str, Any]:
    wheel = os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
    python = wheel or sys.executable
    console = Path(python).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    assert console.is_file()
    environment = {
        key: os.environ[key] for key in ("PATH", "SystemRoot") if key in os.environ
    }
    environment.update(
        HOME=str(directory),
        USERPROFILE=str(directory),
        TMPDIR=str(directory),
        TMP=str(directory),
        TEMP=str(directory),
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if os.environ.get("JUDGMENTLLM_TEST_OPENAI_RESOURCE") == "1":
        environment["JUDGMENTLLM_TEST_OPENAI_RESOURCE"] = "1"
    if study:
        environment.update(
            JUDGMENTLLM_TEST_OPENAI_STUDY="1",
            JUDGMENTLLM_TEST_OPENAI_CUT=cut,
            OPENAI_PROJECT_ID="synthetic-project-must-be-omitted",
            OPENAI_ORG_ID="synthetic-organization-must-be-omitted",
        )
        if keyring:
            environment["JUDGMENTLLM_TEST_OPENAI_KEYRING"] = "1"
        else:
            environment["OPENAI_API_KEY"] = key
    process = subprocess.run(
        [
            python,
            str(ROOT / "scripts/openai_batch_fixture.py"),
            "cli",
            str(directory),
            str(console),
            *args,
            "--json",
        ],
        cwd=directory,
        env=environment,
        stdin=subprocess.DEVNULL,
        encoding="utf-8",
        capture_output=True,
        timeout=timeout_seconds,
    )
    assert not (directory / "forbidden-io").exists()
    assert process.returncode == exit_code, (process.stdout, process.stderr)
    for marker in (
        "synthetic-batch-key",
        "synthetic-replacement-key",
        "synthetic-project-must-be-omitted",
    ):
        assert marker not in process.stdout + process.stderr
    if exit_code == 77:
        assert not process.stdout
        return {}
    assert len(process.stdout.splitlines()) == 1
    envelope: dict[str, Any] = json.loads(process.stdout)
    assert list(envelope) == [
        "schema_version",
        "command",
        "status",
        "run_id",
        "run_status",
        "artifacts",
        "data",
        "error",
    ]
    assert envelope["schema_version"] == 1
    if error_category is not None:
        assert envelope["status"] == ("partial" if exit_code == 3 else "error")
        assert envelope["error"]["category"] == error_category
    if error_message is not None:
        assert envelope["error"]["message"] == error_message
    for line in process.stderr.splitlines():
        diagnostic = json.loads(line)
        assert diagnostic["schema_version"] == 1
        assert diagnostic["event"] in {"progress", "diagnostic"}
    return envelope if full_envelope else envelope["data"]


def approval(
    seal: str,
    *,
    expires_at: datetime | None = None,
    members: int = 1,
    input_bytes: int = 20_000,
    tokens: int = 4096,
    selector: str = "OPENAI_API_KEY",
) -> tuple[str, ...]:
    return (
        "--manifest-sha256",
        seal,
        "--credential-selector",
        selector,
        "--expires-at",
        (expires_at or (datetime.now(UTC) + timedelta(hours=1))).isoformat(),
        "--max-members",
        str(members),
        "--max-input-bytes",
        str(input_bytes),
        "--max-output-tokens",
        str(tokens),
    )


def companion(report: dict[str, Any], name: str) -> Path:
    manifest = Path(report["manifest_path"])
    (entry,) = [
        row for row in json.loads(manifest.read_bytes())["files"] if row["name"] == name
    ]
    return manifest.parents[2] / entry["artifact"]["relative_path"]


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def replace_companions(
    store: Path, report: dict[str, Any], name: str, rows: list[dict[str, Any]]
) -> None:
    """Keep the companion bytes and registrations consistent with the forged data."""
    path = Path(report["manifest_path"])
    bundle = json.loads(path.read_bytes())
    run_id = bundle["run_id"]
    with Repository(store) as repository:
        artifacts = ArtifactStore(repository.run_directory(run_id), create=False)
        for extension in ("jsonl", "csv"):
            (entry,) = [
                f for f in bundle["files"] if f["name"] == f"{name}.{extension}"
            ]
            if extension == "jsonl":
                raw = b"".join(canonical_bytes(row) + b"\n" for row in rows)
            else:
                from io import StringIO

                with companion(report, entry["name"]).open(
                    newline="", encoding="utf-8"
                ) as previous:
                    fields = next(csv.reader(previous))
                output = StringIO(newline="")
                writer = csv.writer(output)
                writer.writerow(fields)
                writer.writerows(
                    [canonical_bytes(row[field]).decode() for field in fields]
                    for row in rows
                )
                raw = output.getvalue().encode()
            identity = artifacts.put(raw, entry["artifact"]["media_type"])
            register(repository, run_id, identity)
            entry.update(rows=len(rows), artifact=identity.model_dump(mode="json"))
        identity = artifacts.put(canonical_bytes(bundle), "application/json")
        register(repository, run_id, identity)
        path.unlink()
        artifacts.publish_reference(
            identity, f"batch/audits/{bundle['bundle_id']}.json"
        )


@pytest.mark.parametrize("capture", ["full", "minimal"])
def test_installed_named_audit_verifies_original_cut(
    tmp_path: Path, capture: str
) -> None:
    from test_openai_batch_recovery import prepare_legacy_openai_retry

    from judgmentllm import RetrySelection

    spec = specification(tmp_path, responses=2, traits=2, capture=capture)
    config = tmp_path / "config.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    store = tmp_path / "store"
    scope = ("--run", "001", "--store", str(store))
    cli(tmp_path, "batch", "prepare", *scope, "--config", str(config))
    service = Service(tmp_path / "service.sqlite")
    service.configure(store, load_run_spec(config))
    with service.connect() as db:
        db.execute("UPDATE outputs SET text='invalid result'")

    def publish() -> dict[str, Any]:
        report = cli(tmp_path, "results", "provenance", *scope)
        assert report["manifest"]["schema_version"] == 2
        return report

    def reopen(report: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        return cli(
            tmp_path,
            "results",
            "provenance",
            *scope,
            "--bundle-id",
            report["manifest"]["bundle_id"],
            study=True,
            key="",
            **kwargs,
        )

    prepared = publish()
    cli(tmp_path, "batch", "submit", *scope)
    posts = [event for event in service.events() if event[0] == "POST"]
    assert posts == [("POST", "/v1/files"), ("POST", "/v1/batches")]
    cli(tmp_path, "batch", "status", *scope, "--refresh")
    cli(tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", exit_code=3)
    partial = publish()
    links = records(companion(partial, "members.jsonl"))
    assert sorted(len(link["result_ids"]) for link in links) == [0, 2]
    assert sum(link["evidence"] is None for link in links) == 1
    task = records(companion(partial, "results.jsonl"))[0]["task_id"]
    retry = RetrySelection(task_ids=(task,), operation_id="legacy-audit-retry")

    class RetryCut(Exception):
        pass

    def interrupt(stage: str, identity: str) -> None:
        if stage == "after_batch_retry_attempt":
            assert identity == retry.operation_id
            raise RetryCut

    with pytest.raises(RetryCut):
        prepare_legacy_openai_retry(store, load_run_spec(config), retry, interrupt)
    attempt_only = publish()
    assert records(companion(attempt_only, "members.jsonl")) == links
    prepare_legacy_openai_retry(store, load_run_spec(config), retry)
    retry_cut = publish()
    retry_links = records(companion(retry_cut, "members.jsonl"))
    assert retry_links[:2] == links
    assert retry_links[2]["evidence"] is None and retry_links[2]["result_ids"] == []
    assert retry_links[2]["preparation"]["parent_receipt_sha256"] is not None
    # Ready selection visits the separate empty error file before returning to output.
    for _ in range(2):
        cli(tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", exit_code=3)
    with service.connect() as db:
        db.execute("UPDATE jobs SET body=json_set(body,'$.status','failed')")
    cli(tmp_path, "batch", "status", *scope, "--refresh", exit_code=1)
    conflicted = publish()
    assert len(records(companion(conflicted, "results.jsonl"))) == 4
    controls = records(companion(conflicted, "controls.jsonl"))
    (conflict,) = [
        row for row in controls if row["record"].get("code") == "conflicting_terminal"
    ]
    assert (
        conflict["entity_id"]
        == records(companion(partial, "jobs.jsonl"))[0]["submission_id"]
    )

    def store_bytes() -> dict[Path, bytes]:
        return {
            path.relative_to(store): path.read_bytes()
            for path in store.rglob("*")
            if path.is_file()
        }

    sealed_files = store_bytes()
    before = service.events()
    for report in (prepared, partial, attempt_only, retry_cut, conflicted):
        reopened = reopen(report)
        assert reopened["manifest"] == report["manifest"]
    assert service.events() == before
    assert store_bytes() == sealed_files

    # The same run ID in a different sealed store cannot authorize this bundle.
    other = tmp_path / "other"
    other_scope = ("--run", "001", "--store", str(other))
    other_config = tmp_path / "other.json"
    other_config.write_text(
        spec.model_copy(
            update={"capture": "minimal" if capture == "full" else "full"}
        ).model_dump_json(),
        encoding="utf-8",
    )
    cli(tmp_path, "batch", "prepare", *other_scope, "--config", str(other_config))
    bundle_id = conflicted["manifest"]["bundle_id"]
    with ReadOnlyRepository(other, preserve_files=True) as repository:
        other_run = repository.run_directory("001")
    artifacts = ArtifactStore(other_run, create=False)
    copied = artifacts.put(
        Path(conflicted["manifest_path"]).read_bytes(), "application/json"
    )
    artifacts.publish_reference(copied, f"batch/audits/{bundle_id}.json")
    cli(
        tmp_path,
        "results",
        "provenance",
        *other_scope,
        "--bundle-id",
        bundle_id,
        study=True,
        key="",
        exit_code=1,
        error_category="execution",
    )

    # Rebinding an unresolved row cannot hide behind null evidence.
    links[0]["preparation"]["request_uid"] = links[1]["preparation"]["request_uid"]
    assert links[0]["evidence"] is None
    replace_companions(store, partial, "members", links)
    reopen(partial, exit_code=1, error_category="execution")

    # A genuine later conflict cannot be added to a cut before that fact existed.
    early_controls = records(companion(retry_cut, "controls.jsonl"))
    assert conflict["fact_seq"] > retry_cut["manifest"]["cut"]["fact_high_water_mark"]
    replace_companions(store, retry_cut, "controls", [*early_controls, conflict])
    reopen(retry_cut, exit_code=1, error_category="execution")

    # Equal diagnostic bytes cannot substitute for the owning submission.
    conflict["entity_id"] = "0" * 64
    replace_companions(store, conflicted, "controls", controls)
    reopen(conflicted, exit_code=1, error_category="execution")

    # A registered conflict without a prior accepted create is also invalid.
    with Repository(store) as repository, ExecutorOwnership(repository, "001") as owned:
        assert owned.owner is not None
        fact(
            repository,
            "001",
            owned.owner.token,
            "conflict",
            conflict["entity_id"],
            BatchDiagnosticV1(code="conflicting_terminal"),
        )
    reopen(publish(), exit_code=1, error_category="execution")

    # Ordinary status/results remain available after the named proof fails.
    assert cli(tmp_path, "batch", "status", *scope)["batch"]["accepted_jobs"] == 1
    assert cli(tmp_path, "results", "export", *scope)["row_count"] == 4
    assert service.events() == before
    assert [event for event in service.events() if event[0] == "POST"] == posts


def test_named_audit_rejects_mixed_watermarks_with_shared_conflict_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_openai_batch_recovery import (
        _setup_terminal_sibling,  # pyright: ignore[reportPrivateUsage]
    )

    from judgmentllm.execution import batch_exports

    service, _, store, accepted, directory = _setup_terminal_sibling(
        tmp_path, monkeypatch
    )
    scope = ("--run", "001", "--store", str(store))

    def publish() -> dict[str, Any]:
        return cli(tmp_path, "results", "provenance", *scope)

    def reopen(bundle: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        return cli(
            tmp_path,
            "results",
            "provenance",
            *scope,
            "--bundle-id",
            bundle["bundle_id"],
            study=True,
            key="",
            **kwargs,
        )

    def conflicts(report: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            row
            for row in records(companion(report, "controls.jsonl"))
            if row["record"].get("code") == "conflicting_terminal"
        ]

    with Repository(store) as repository, ExecutorOwnership(repository, "001") as owned:
        assert owned.owner is not None
        token = owned.owner.token
        diagnostic = BatchDiagnosticV1(code="conflicting_terminal")
        first = fact(repository, "001", token, "conflict", accepted[0][0], diagnostic)
        earlier = publish()
        event_before_second = repository.connection.execute(
            "SELECT max(event_seq) FROM events WHERE run_id='001'"
        ).fetchone()[0]
        prior_audits = set(directory.glob("batch/audits/*.json"))
        write_results = batch_exports.write_audit_results

        def write_results_during_conflict(*args: Any) -> int:
            if args[-1].name == "results.jsonl":
                second = fact(
                    repository, "001", token, "conflict", accepted[1][0], diagnostic
                )
                assert first == second
            return write_results(*args)

        # Commit the second fact after the reader freezes its cut and before
        # the publisher opens its write transaction. This adds no event.
        with monkeypatch.context() as patch:
            patch.setattr(
                batch_exports, "write_audit_results", write_results_during_conflict
            )
            with pytest.raises(LifecycleError) as error:
                export_batch_provenance("001", store=store)
        assert error.value.category == "execution"
        cause = error.value.__context__
        assert isinstance(cause, IntegrityError)
        assert str(cause) == "OpenAI Batch audit cut advanced during publication"
        assert set(directory.glob("batch/audits/*.json")) == prior_audits
        assert (
            repository.connection.execute(
                "SELECT max(event_seq) FROM events WHERE run_id='001'"
            ).fetchone()[0]
            == event_before_second
        )
        later = publish()

    (first_conflict,) = conflicts(earlier)
    assert [row["entity_id"] for row in conflicts(later)] == [
        job[0] for job in accepted
    ]
    assert conflicts(later)[0] == first_conflict
    before = service.events()
    early, late = earlier["manifest"], later["manifest"]
    assert early["schema_version"] == late["schema_version"] == 2
    assert reopen(early)["manifest"] == early
    assert reopen(late)["manifest"] == late
    assert early["cut"]["fact_high_water_mark"] < late["cut"]["fact_high_water_mark"]

    def register_cut(source: dict[str, Any], event_high: int) -> dict[str, Any]:
        cut = {**source["cut"], "event_high_water_mark": event_high}
        bundle_id = semantic_digest("native-batch-audit-v1", ["001", cut])
        bundle = {**source, "cut": cut, "bundle_id": bundle_id}
        with Repository(store) as repository:
            artifacts = ArtifactStore(directory, create=False)
            identity = artifacts.put(canonical_bytes(bundle), "application/json")
            register(repository, "001", identity)
            artifacts.publish_reference(identity, f"batch/audits/{bundle_id}.json")
        return bundle

    # The later controls already have canonical, registered JSONL and CSV bytes.
    # Pair their later fact watermark with the genuine earlier event watermark.
    mixed = register_cut(late, early["cut"]["event_high_water_mark"])
    reopen(mixed, exit_code=1, error_category="execution")

    # This pair really was current before registration, but the legacy publisher
    # left only a generic artifact registration, which cannot attest the cut.
    with ReadOnlyRepository(store) as repository:
        current_event, current_fact = repository.connection.execute(
            "SELECT (SELECT max(event_seq) FROM events WHERE run_id='001'), "
            "(SELECT max(fact_seq) FROM batch_facts WHERE run_id='001')"
        ).fetchone()
    assert current_fact == late["cut"]["fact_high_water_mark"]
    legacy = register_cut(late, current_event)
    reopen(legacy, exit_code=1, error_category="execution")
    assert cli(tmp_path, "results", "export", *scope)["row_count"] == 0
    assert service.events() == before


def small_study(
    root: Path,
    *,
    native: bool = True,
    capture: str = "full",
    responses: int = 1,
    keyring: bool = False,
) -> tuple[Service, tuple[str, ...], str]:
    spec = specification(root, responses=responses, capture=capture).model_dump(
        mode="json"
    )
    if native:
        spec["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    spec["generation"] = {"max_output_tokens": 256}
    config = root / "study.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    store = root / "store"
    store.mkdir(mode=0o700)
    scope = ("--run", "001", "--store", str(store))
    cli(
        root,
        "batch",
        "prepare",
        *scope,
        "--config",
        str(config),
        study=True,
        keyring=keyring,
    )
    service = Service(root / "service.sqlite")
    service.configure(store, load_run_spec(config))
    with ReadOnlyRepository(store) as repository:
        seal = repository.get_manifest("001").artifact.sha256
    return service, scope, seal


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux keyring approval")
def test_installed_keyring_collects_only_the_original_receipt(tmp_path: Path) -> None:
    pytest.importorskip("secretstorage")
    service, scope, seal = small_study(tmp_path, keyring=True)
    expiry = datetime(2500, 1, 1, tzinfo=UTC)
    sealed = (*scope, "--openai-keyring-seal", seal)
    environment_seal = ("--openai-study-seal", seal)

    def invoke(operation: str, *args: str, exit_code: int = 0, cut: str = "") -> Any:
        return cli(
            tmp_path,
            "batch",
            operation,
            *args,
            study=True,
            keyring=True,
            exit_code=exit_code,
            cut=cut,
        )

    for denied in (
        (*scope, *approval(seal, selector="provider=gemini")),
        (*scope, *approval("0" * 64, selector="provider=openai")),
        (*scope, *approval(seal, input_bytes=1, selector="provider=openai")),
    ):
        invoke("approve-openai-submit", *denied, exit_code=2)
    invoke("submit", *sealed, exit_code=2)
    assert service.events() == []
    for case in ("missing", "locked"):
        service.set("keyring_case", case)
        invoke(
            "approve-openai-submit",
            *scope,
            *approval(seal, selector="provider=openai"),
            exit_code=2,
        )
    assert (
        service.events()
        == [("KEYRING", name) for name in ("GetId", "GetNameOwner", "SearchItems")] * 2
    )

    service.set("keyring_case", "original")
    invoke(
        "approve-openai-submit",
        *scope,
        *approval(seal, selector="provider=openai", expires_at=expiry),
    )
    before = service.events()
    assert before.count(("KEYRING", "GetSecret")) == 1
    assert all(method == "KEYRING" for method, _ in before)
    for denied in (
        scope,
        (*scope, *environment_seal),
        (*sealed, *environment_seal),
        (*scope, "--openai-keyring-seal", "0" * 64),
    ):
        invoke("submit", *denied, exit_code=2)
    assert service.events() == before
    invoke("submit", *sealed, cut="create_receipt", exit_code=77)
    store = tmp_path / "store"
    with ReadOnlyRepository(store) as repo:
        run = repo.run_directory("001")
        receipt_path = next(
            path
            for path in (run / "batch/operations").glob("*.json")
            if json.loads(path.read_bytes())["remote_id"] == "batch_1"
        )
        original = receipt_path.read_bytes()
        grant = json.loads((run / "batch/openai-study-approval.json").read_bytes())
        assert grant["selector"] == "provider=openai"
        assert grant["item"]["owner"] == ":1.7"
    assert get_batch_status("001", store=store).batch.accepted_jobs == 0

    before = service.events()
    invoke("submit", *sealed, exit_code=2)
    invoke("collect", *sealed, "--wait", cut="expired", exit_code=2)
    detached = receipt_path.with_suffix(".detached")
    receipt_path.rename(detached)
    invoke("resume", *sealed, exit_code=2)
    detached.rename(receipt_path)
    assert service.events() == before
    for case, expected in (
        ("new_bus", ("GetId", "GetNameOwner")),
        ("new_owner", ("GetId", "GetNameOwner")),
        ("new_item", ("GetId", "GetNameOwner", "Label", "Created")),
        ("new_selector", ("GetId", "GetNameOwner", "Label", "Created", "Attributes")),
        (
            "locked",
            ("GetId", "GetNameOwner", "Label", "Created", "Attributes", "Locked"),
        ),
        ("missing", ("GetId", "GetNameOwner", "Label")),
    ):
        service.set("keyring_case", case)
        before = service.events()
        invoke("collect", *sealed, "--wait", exit_code=2)
        assert service.events()[len(before) :] == [
            ("KEYRING", name) for name in expected
        ]
        assert receipt_path.read_bytes() == original
    service.set("keyring_case", "new_key")
    before = service.events()
    invoke("collect", *sealed, "--wait", exit_code=2)
    after = service.events()[len(before) :]
    assert ("KEYRING", "GetSecret") in after
    assert all(method == "KEYRING" for method, _ in after)

    service.set("keyring_case", "original")
    status = invoke(
        "collect", *sealed, "--wait", cut="expire_after_metadata", exit_code=3
    )
    assert (
        status["batch"]["accepted_jobs"] == 1 and status["batch"]["recovery_required"]
    )
    assert ("GET", "/v1/files/file-output_1") in service.events()
    assert ("GET", "/v1/files/file-output_1/content") not in service.events()

    status = invoke("resume", *sealed, exit_code=3)
    assert status["batch"]["recovery_required"]
    status = invoke("resume", *sealed)
    assert not status["batch"]["recovery_required"]
    assert receipt_path.read_bytes() == original
    traffic = [
        (method, path) for method, path in service.events() if method != "KEYRING"
    ]
    assert [event for event in traffic if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ]
    assert ("GET", "/v1/batches/batch_1") in traffic
    assert ("GET", "/v1/files/file-output_1/content") in traffic
    assert ("GET", "/v1/batches") not in traffic
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
    assert diagnostic_records(store, "file_content")
    report = cli(tmp_path, "results", "provenance", *scope)
    controls = companion(report, "controls.jsonl").read_bytes()
    for private in (grant["nonce"], grant["key_mac"], grant["item"]["path"]):
        assert private.encode() not in controls
    assert (tmp_path / "sdk.log").is_file()
    for path in tmp_path.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            for secret in (b"synthetic-batch-key", b"synthetic-replacement-key"):
                assert secret not in data
                assert bytes_digest(secret).encode() not in data


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux keyring approval")
@pytest.mark.parametrize(
    ("cut", "projected_id"),
    [("create_receipt", "batch_conflicting"), ("", "batch_conflicting"), ("", None)],
)
def test_installed_keyring_rejects_invalid_batch_projection(
    tmp_path: Path, cut: str, projected_id: str | None
) -> None:
    pytest.importorskip("secretstorage")
    service, scope, seal = small_study(tmp_path, keyring=True)
    sealed = (*scope, "--openai-keyring-seal", seal)
    cli(
        tmp_path,
        "batch",
        "approve-openai-submit",
        *scope,
        *approval(seal, selector="provider=openai"),
        study=True,
        keyring=True,
    )
    cli(
        tmp_path,
        "batch",
        "submit",
        *sealed,
        study=True,
        keyring=True,
        cut=cut,
        exit_code=77 if cut else 0,
    )
    store = tmp_path / "store"
    with Repository(store) as repo:
        (submission,) = repo.connection.execute(
            "SELECT submission_id,certainty FROM submissions WHERE run_id='001'"
        )
        assert submission["certainty"] == ("unknown" if cut else "accepted")
        receipt = (
            repo.run_directory("001")
            / "batch/operations"
            / f"{submission['submission_id']}.json"
        )
        original = receipt.read_bytes()
        assert json.loads(original)["remote_id"] == "batch_1"
        assert (
            repo.connection.execute(
                "UPDATE batches SET remote_id=? WHERE run_id='001'", (projected_id,)
            ).rowcount
            == 1
        )

    before = service.events()
    for operation, *flags in (
        ("collect",),
        ("collect", "--wait"),
        ("status", "--refresh"),
        ("resume",),
    ):
        cli(
            tmp_path,
            "batch",
            operation,
            *sealed,
            *flags,
            study=True,
            keyring=True,
            exit_code=1,
            error_message="durable run integrity or storage operation failed",
        )
        assert service.events() == before
        assert receipt.read_bytes() == original

    with ReadOnlyRepository(store) as repo:
        assert (
            repo.connection.execute(
                "SELECT remote_id FROM batches WHERE run_id='001'"
            ).fetchone()[0]
            == projected_id
        )
    assert get_batch_status("001", store=store).batch.accepted_jobs == int(not cut)


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux keyring approval")
@pytest.mark.parametrize("lost", ["lose_upload_ack", "lose_create_ack"])
def test_installed_keyring_stops_on_uncertain_acceptance(
    tmp_path: Path, lost: str
) -> None:
    pytest.importorskip("secretstorage")
    service, scope, seal = small_study(tmp_path, keyring=True)
    sealed = (*scope, "--openai-keyring-seal", seal)
    cli(
        tmp_path,
        "batch",
        "approve-openai-submit",
        *scope,
        *approval(seal, selector="provider=openai"),
        study=True,
        keyring=True,
    )
    service.set(lost, True)
    cli(tmp_path, "batch", "submit", *sealed, study=True, keyring=True, exit_code=3)
    before = service.events()
    assert before.count(("POST", "/v1/files")) == 1
    assert before.count(("POST", "/v1/batches")) == (lost == "lose_create_ack")
    for operation in ("resume", "submit"):
        cli(
            tmp_path, "batch", operation, *sealed, study=True, keyring=True, exit_code=2
        )
    assert service.events() == before


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
def test_installed_study_admission_denies_before_upload(tmp_path: Path) -> None:
    service, scope, seal = small_study(tmp_path, responses=2)
    sealed = (*scope, "--openai-study-seal", seal)
    for arguments in (
        (*scope, "--max-members", "1"),
        sealed,
        (*scope, "--openai-study-seal", "0" * 64),
    ):
        cli(tmp_path, "batch", "submit", *arguments, study=True, exit_code=2)
    for limits in (
        approval(seal),
        approval(seal, members=2, input_bytes=1),
        approval(seal, members=2, tokens=255),
        approval(seal, members=2, expires_at=datetime.now(UTC) - timedelta(days=1)),
    ):
        cli(
            tmp_path,
            "batch",
            "approve-openai-submit",
            *scope,
            *limits,
            study=True,
            exit_code=2,
        )
    assert service.events() == []
    cli(
        tmp_path,
        "batch",
        "approve-openai-submit",
        *scope,
        *approval(seal, members=2),
        study=True,
    )
    assert service.events() == [("LOOKUP", "openai")]
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        "--openai-keyring-seal",
        seal,
        study=True,
        keyring=True,
        exit_code=2,
    )
    cli(tmp_path, "batch", "submit", *scope, study=True, exit_code=2)
    cli(tmp_path, "batch", "submit", *sealed, study=True, cut="expired", exit_code=2)
    with ReadOnlyRepository(tmp_path / "store") as repository:
        grant = repository.run_directory("001") / "batch/openai-study-approval.json"
    detached = tmp_path / "detached-approval"
    grant.rename(detached)
    cli(tmp_path, "batch", "submit", *sealed, study=True, exit_code=2)
    detached.rename(grant)
    cli(
        tmp_path,
        "batch",
        "submit",
        *sealed,
        "--max-io-steps",
        "1025",
        study=True,
        exit_code=2,
    )
    cli(
        tmp_path,
        "batch",
        "submit",
        *sealed,
        "--max-result-rows",
        "129",
        study=True,
        exit_code=2,
    )
    assert service.events() == [("LOOKUP", "openai")]
    cli(
        tmp_path,
        "batch",
        "submit",
        *sealed,
        study=True,
        key="synthetic-replacement-key",
        exit_code=2,
    )
    assert service.events() == [("LOOKUP", "openai")] * 2
    cli(tmp_path, "batch", "submit", *sealed, study=True)
    with service.connect() as db:
        (upload,) = db.execute(
            "SELECT body FROM files WHERE purpose='batch'"
        ).fetchone()
        assert db.execute("SELECT count(*) FROM jobs").fetchone() == (1,)
    assert len(upload.splitlines()) == 2
    for row in upload.splitlines():
        wire = json.loads(row)
        assert wire["url"] == "/v1/responses"
        assert wire["body"]["model"] == "gpt-6-luna"
        assert wire["body"]["max_output_tokens"] == 256
    for path in (tmp_path / "store").rglob("*"):
        if path.is_file():
            assert b"synthetic-batch-key" not in path.read_bytes()
            assert b"synthetic-replacement-key" not in path.read_bytes()


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
@pytest.mark.parametrize("cut", ["after_batch_operation_receipt", "create_receipt"])
def test_installed_study_receipt_recovery_uses_original_bearer(
    tmp_path: Path,
    cut: str,
) -> None:
    service, scope, seal = small_study(tmp_path, capture="minimal")
    sealed = (*scope, "--openai-study-seal", seal)
    cli(tmp_path, "batch", "approve-openai-submit", *scope, *approval(seal), study=True)
    cli(tmp_path, "batch", "submit", *sealed, study=True, cut=cut, exit_code=77)
    before = service.events()
    cli(
        tmp_path,
        "batch",
        "resume",
        *sealed,
        study=True,
        key="synthetic-replacement-key",
        exit_code=2,
    )
    assert service.events() == [*before, ("LOOKUP", "openai")]
    cli(tmp_path, "batch", "resume", *scope, study=True, exit_code=2)
    accepted = cut == "create_receipt"
    # Refresh projects the retained acceptance. It can never allocate a create.
    status = cli(tmp_path, "batch", "status", *sealed, "--refresh", study=True)
    assert status["batch"]["accepted_jobs"] == int(accepted)
    retry = cli(
        tmp_path, "batch", "submit", *sealed, study=True, exit_code=0 if accepted else 3
    )
    assert retry["batch"]["accepted_jobs"] == int(accepted)
    posts = [("POST", "/v1/files")]
    if accepted:
        posts.append(("POST", "/v1/batches"))
        assert ("GET", "/v1/batches/batch_1") in service.events()
    assert [event for event in service.events() if event[0] == "POST"] == posts


@pytest.fixture
def approved_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Service, tuple[str, ...], str, datetime]:
    service, scope, seal = small_study(tmp_path)
    expiry = datetime.now(UTC) + timedelta(hours=1)
    cli(
        tmp_path,
        "batch",
        "approve-openai-submit",
        *scope,
        *approval(seal, expires_at=expiry),
        study=True,
    )
    install(monkeypatch, service)
    monkeypatch.setenv("JUDGMENTLLM_TEST_OPENAI_STUDY", "1")

    def credentials(_provider: str) -> SimpleNamespace:
        return SimpleNamespace(_api_key=lambda: "synthetic-batch-key")

    monkeypatch.setattr(_openai_batch_admission, "_resolve_credentials", credentials)
    return service, (*scope, "--openai-study-seal", seal), seal, expiry


class StudyClock:
    def __init__(self, expiry: datetime) -> None:
        self.current = expiry - timedelta(seconds=1)
        self.expiry = expiry

    def now(self, _tz: tzinfo) -> datetime:
        return self.current

    def expire(self) -> None:
        self.current = self.expiry


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
@pytest.mark.asyncio
async def test_extended_study_wait_stops_at_original_approval_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved_study: tuple[Service, tuple[str, ...], str, datetime],
) -> None:
    service, sealed, seal, expiry = approved_study
    service.set("initial_status", "in_progress")
    cli(tmp_path, "batch", "submit", *sealed, study=True)
    before = service.events()
    wall = StudyClock(expiry)
    sleeps: list[float] = []
    with batch_clock(monkeypatch) as clock:

        async def idle(seconds: float) -> None:
            sleeps.append(seconds)
            clock.advance(seconds)
            wall.current += timedelta(seconds=seconds)

        monkeypatch.setattr(_openai_batch_admission, "datetime", wall)
        monkeypatch.setattr(native_batch, "sleep", idle)
        with pytest.raises(LifecycleError, match="approval has expired"):
            await acollect_batch(
                "001",
                store=tmp_path / "store",
                openai_study_seal=seal,
                wait=True,
                wait_seconds=86_400,
            )
        assert clock.budgets[0].deadline == clock.start + 1
    assert sleeps == [1]
    assert service.events()[len(before) :] == [("GET", "/v1/batches/batch_1")]
    status = get_batch_status("001", store=tmp_path / "store")
    assert status.batch.accepted_jobs == 1 and status.batch.recovery_required


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
def test_study_lost_create_requires_matching_direct_job_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved_study: tuple[Service, tuple[str, ...], str, datetime],
) -> None:
    import httpx2

    service, sealed, seal, _ = approved_study
    store = tmp_path / "store"
    service.set("lose_create_ack", True)
    cli(tmp_path, "batch", "submit", *sealed, study=True, exit_code=3)
    original = service.request
    field: str | None = None

    def request(req: Any) -> Any:
        response = original(req)
        if field is not None and req.url.path == "/v1/batches/batch_1":
            body = json.loads(response.read())
            body["metadata"][field] = "0" * 64
            return httpx2.Response(200, json=body)
        return response

    monkeypatch.setattr(service, "request", request)
    before = service.events()
    for field in ("judgmentllm_operation", "judgmentllm_manifest", "judgmentllm_shard"):
        result = resume_batch("001", store=store, openai_study_seal=seal)
        assert (
            result.outcome,
            result.batch.accepted_jobs,
            result.batch.unresolved_operations,
        ) == (
            "partial",
            0,
            1,
        ), field
    assert (
        service.events()[len(before) :]
        == [
            ("GET", "/v1/batches"),
            ("GET", "/v1/batches/batch_1"),
        ]
        * 3
    )
    assert [
        row["reason"]
        for row in diagnostic_records(store, "create_get")
        if row["outcome"] == "withheld"
    ] == ["binding"] * 3
    with ReadOnlyRepository(store) as repo:
        assert (
            len(list((repo.run_directory("001") / "batch/operations").glob("*.json")))
            == 1
        )

    field = None
    recovered = resume_batch("001", store=store, openai_study_seal=seal)
    assert (recovered.batch.accepted_jobs, recovered.batch.unresolved_operations) == (
        1,
        0,
    )
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ]


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
@pytest.mark.parametrize(
    ("boundary", "allowed_reads"),
    [
        ("poll", 0),
        ("list", 0),
        ("reconcile-get", 1),
        ("metadata", 1),
        ("content", 2),
        ("final-metadata", 3),
    ],
)
def test_study_approval_expires_before_each_new_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved_study: tuple[Service, tuple[str, ...], str, datetime],
    boundary: str,
    allowed_reads: int,
) -> None:
    service, sealed, seal, expiry = approved_study
    store = tmp_path / "store"
    uncertain = boundary in ("list", "reconcile-get")
    if uncertain:
        service.set("lose_create_ack", True)
        cli(tmp_path, "batch", "submit", *sealed, study=True, exit_code=3)
        paths = ["/v1/batches", "/v1/batches/batch_1"]
    elif boundary == "poll":
        cli(
            tmp_path,
            "batch",
            "submit",
            *sealed,
            study=True,
            cut="create_receipt",
            exit_code=77,
        )
        assert not get_batch_status("001", store=store).batch.accepted_jobs
        paths = ["/v1/batches/batch_1"]
    else:
        cli(tmp_path, "batch", "submit", *sealed, study=True)
        paths = [
            "/v1/batches/batch_1",
            "/v1/files/file-output_1",
            "/v1/files/file-output_1/content",
            "/v1/files/file-output_1",
        ]

    clock = StudyClock(expiry)
    monkeypatch.setattr(_openai_batch_admission, "datetime", clock)
    before = service.events()
    original_request = service.request
    original_client = openai_batch.OpenAIBatchAdapter.client

    def request(req: Any) -> Any:
        response = original_request(req)
        if len(service.events()) - len(before) == allowed_reads:
            clock.expire()
        return response

    async def client(adapter: openai_batch.OpenAIBatchAdapter) -> Any:
        if allowed_reads == 0:
            clock.expire()
        return await original_client(adapter)

    monkeypatch.setattr(service, "request", request)
    monkeypatch.setattr(openai_batch.OpenAIBatchAdapter, "client", client)
    polling = uncertain or boundary == "poll"
    if polling:
        result = poll_batch("001", store=store, openai_study_seal=seal)
    else:
        result = collect_batch(
            "001",
            store=store,
            openai_study_seal=seal,
            wait=True,
            options=BatchControlOptionsV1(max_polls=1),
        )
    assert get_batch_status("001", store=store).batch == result.batch
    assert service.events() == [
        *before,
        *(("GET", path) for path in paths[:allowed_reads]),
    ]
    assert result.outcome == "partial"
    assert result.batch.accepted_jobs == int(not uncertain)
    assert result.batch.unresolved_operations == int(uncertain)
    if not polling:
        assert result.collection is not None
        assert result.collection.failed_sources == 0
        assert result.collection.pending_sources == 2
        with ReadOnlyRepository(store) as repo:
            assert repo.connection.execute(
                "SELECT count(*) FROM batch_member_receipts"
            ).fetchone()[0] == int(boundary == "final-metadata")


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
def test_study_expiry_before_create_preserves_upload_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved_study: tuple[Service, tuple[str, ...], str, datetime],
) -> None:
    service, _, seal, expiry = approved_study
    store = tmp_path / "store"
    clock = StudyClock(expiry)
    monkeypatch.setattr(_openai_batch_admission, "datetime", clock)

    def expire_before_create(stage: str, _identity: str) -> None:
        if (
            stage == "before_batch_forward"
            and ("POST", "/v1/files") in service.events()
        ):
            clock.expire()

    result = submit_batch(
        "001", store=store, openai_study_seal=seal, _fault=expire_before_create
    )
    assert result.outcome == "partial"
    assert result.batch.accepted_jobs == 0
    assert result.batch.unresolved_operations == 1
    assert service.events() == [("LOOKUP", "openai"), ("POST", "/v1/files")]
    with ReadOnlyRepository(store) as repo:
        (receipt,) = (repo.run_directory("001") / "batch/operations").glob("*.json")
        assert json.loads(receipt.read_bytes())["remote_id"] == "file-input_1"


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
def test_installed_retry_has_no_public_account_proof(
    tmp_path: Path, native: bool
) -> None:
    service, scope, seal = small_study(tmp_path, native=native)
    control = scope
    if native:
        cli(
            tmp_path,
            "batch",
            "approve-openai-submit",
            *scope,
            *approval(seal),
            study=True,
        )
        control = (*scope, "--openai-study-seal", seal)
    else:
        cli(
            tmp_path,
            "batch",
            "approve-openai-submit",
            *scope,
            *approval(seal),
            study=True,
            exit_code=2,
        )
        assert service.events() == []
    with service.connect() as db:
        db.execute("UPDATE outputs SET text='invalid result'")
    cli(tmp_path, "batch", "submit", *control, study=True)
    cli(tmp_path, "batch", "status", *control, "--refresh", study=True)
    status = cli(tmp_path, "batch", "resume", *control, study=True, exit_code=3)
    assert status["batch"]["accepted_jobs"] == 1
    with ReadOnlyRepository(tmp_path / "store") as repository:
        (failed,) = repository.iter_results("001")
        assert failed.status == "invalid"
    before = service.events()
    retry = ("--retry-task", failed.task_id, "--retry-id", "retry-original")
    cli(tmp_path, "batch", "resume", *control, *retry, study=True, exit_code=2)
    cli(tmp_path, "runs", "resume", *scope, *retry, study=True, exit_code=2)
    assert service.events() == before
    with ReadOnlyRepository(tmp_path / "store") as repository:
        assert repository.summary("001").retry_operations == 0
        assert tuple(repository.iter_results("001")) == (failed,)


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6.1-terra"])
def test_explicit_cache_batch_prepares_split_groups(tmp_path: Path, model: str) -> None:
    slug = model.replace("-", "_").replace(".", "_")
    source = PACKAGE / "sources/rubric/configs" / f"{slug}__all_12_score_only.yaml"
    spec = load_run_spec(source)
    assert spec.rubric is not None
    trait_ids = [trait.trait_id for trait in spec.rubric.traits]
    data = spec.model_dump(mode="json")
    data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    data["execution"].update(
        mode="batch_native",
        groups=[trait_ids[start : start + 2] for start in range(0, len(trait_ids), 2)],
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    preview = ("templates", "preview", "--config", str(config), "--item-id", ITEM)
    service = Service(tmp_path / "service.sqlite")
    off = cli(tmp_path, *preview, "--trait", TRAIT)
    assert len(off["output_commitment"]["contract"]["traits"]) == 2

    data["execution"]["cache_policy"] = "explicit"
    data["prompt"]["cache_breakpoints"] = [{"after": "output_instructions"}]
    config.write_text(json.dumps(data), encoding="utf-8")
    explicit = cli(tmp_path, *preview, "--trait", TRAIT)
    assert explicit["text"] == off["text"]
    assert len(explicit["explicit_cache"]["prefixes"]) == 1
    store = tmp_path / "store"
    cli(
        tmp_path,
        "batch",
        "prepare",
        "--config",
        str(config),
        "--store",
        str(store),
    )
    assert store.exists()
    assert service.events() == []


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6.1-terra"])
@pytest.mark.parametrize(
    "condition,cap,prefix_bytes",
    [("all_12_score_only", 4096, 7042), ("all_12_score_explanation", 8192, 7319)],
)
def test_explicit_cache_batch_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    condition: str,
    cap: int,
    prefix_bytes: int,
) -> None:
    slug = model.replace("-", "_").replace(".", "_")
    source = PACKAGE / "sources/rubric/configs" / f"{slug}__{condition}.yaml"
    data = load_run_spec(source).model_dump(mode="json")
    fixture = Path(data["input"]["path"])
    with fixture.open(newline="", encoding="utf-8") as inputs:
        (original,) = list(csv.DictReader(inputs))
    second = {"item_id": "002", "text": "A café in another city is worth visiting."}
    responses = tmp_path / "essays.jsonl"
    responses.write_text(
        "".join(json.dumps(essay) + "\n" for essay in (original, second)),
        encoding="utf-8",
    )
    data["input"].update(path=str(responses), format="jsonl")
    data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    data["execution"].update(mode="batch_native")
    data["execution"].pop("cache_policy")
    data.update(capture="full", generation={"max_output_tokens": cap})
    service = Service(tmp_path / "service.sqlite")
    store = tmp_path / "store"
    batch_rows: dict[str, list[tuple[bytes, dict[str, Any]]]] = {}
    for policy, revision in (("off", 2), ("explicit", 3)):
        config = tmp_path / f"{policy}.json"
        if policy == "explicit":
            data["execution"]["cache_policy"] = "explicit"
            data["prompt"]["cache_breakpoints"] = [{"after": "output_instructions"}]
        config.write_text(json.dumps(data), encoding="utf-8")
        cli(
            tmp_path,
            "batch",
            "prepare",
            "--config",
            str(config),
            "--run",
            policy,
            "--store",
            str(store),
        )
        if policy == "explicit":
            plan = json.loads(
                plan_batch_jobs(policy, store=store, schema_version=2).model_dump_json()
            )
            assert plan["input_token_estimate_method"] is None
            assert plan["queue"]["unit"] == "model_input_tokens"
            assert plan["queue"]["available"] is plan["queue"]["demand"] is None
            assert plan["queue"]["estimated_input_tokens"] is None
            (job,) = plan["jobs"]
            assert job["estimated_input_tokens"] is None
            assert all(m["estimated_input_tokens"] is None for m in job["members"])
        with open_prepared_run(policy, store=store) as prepared:
            repo = prepared.repository
            manifest = json.loads(
                prepared.store.read(repo.get_manifest(policy).artifact)
            )
            assert manifest["cache_policy_version"] == revision
            (shard_raw,) = repo.connection.execute(
                "SELECT record_json FROM batch_preparations WHERE run_id=?", (policy,)
            )
            shard = OpenAIBatchShardV1.model_validate_json(shard_raw[0])
            assert (shard.context.endpoint, shard.context.model) == ("responses", model)
            assert manifest["batch_context"] == shard.context.model_dump(mode="json")
            assert manifest["batch_member_count"] == shard.member_count == 2
            members = [
                BatchMemberV1.model_validate_json(row[0])
                for row in repo.connection.execute(
                    "SELECT record_json FROM batch_prepared_members "
                    "WHERE run_id=? ORDER BY position",
                    (policy,),
                )
            ]
            assert len({member.member_key for member in members}) == 2
            assert len({member.request_uid for member in members}) == 2
            assert len({member.attempt_id for member in members}) == 2
            adapter = openai_batch.OpenAIBatchAdapter(shard.context)
            batch_rows[policy] = []
            for member, line in zip(
                members,
                prepared.store.read(shard.input).splitlines(keepends=True),
                strict=True,
            ):
                row = json.loads(line)
                dependency, wire = reconstruct(prepared, adapter, member)
                assert isinstance(wire, PreparedOpenAIBatchRequest)
                assert len(dependency.request.trait_ids) == len(wire.task_ids) == 12
                assert wire.output_commitment.cache_policy_version == revision
                assert row["custom_id"] == member.member_key
                assert (row["method"], row["url"]) == ("POST", "/v1/responses")
                assert bytes_digest(line) == member.row_sha256
                assert line.endswith(b',"body":' + wire.payload + b"}\n")
                prompt = prepared.store.read(member.prompt)
                batch_rows[policy].append((prompt, row["body"]))

    prefixes: list[bytes] = []
    suffixes: list[bytes] = []
    for (off_prompt, off_body), (prompt, body) in zip(
        batch_rows["off"], batch_rows["explicit"], strict=True
    ):
        assert off_prompt == prompt
        (message,) = body["input"]
        assert message["role"] == "user"
        prefix, suffix = message["content"]
        assert prefix["prompt_cache_breakpoint"] == {"mode": "explicit"}
        assert set(suffix) == {"type", "text"}
        assert prefix["type"] == suffix["type"] == "input_text"
        prefix_raw, suffix_raw = prefix["text"].encode(), suffix["text"].encode()
        assert len(prefix_raw) == prefix_bytes
        assert prefix_raw + suffix_raw == prompt
        assert b"\n## Student Essay\n" in suffix_raw
        for essay in (original, second):
            assert essay["text"].strip().encode() not in prefix_raw
        prefixes.append(prefix_raw)
        suffixes.append(suffix_raw)
        assert off_body["input"] == [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt.decode()}],
            }
        ]
        assert body | {"input": off_body["input"]} == off_body
        assert body["text"]["format"]["type"] == "json_schema"
        assert body["text"]["format"]["strict"] is True
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        assert set(body).isdisjoint({"reasoning", "temperature", "top_p"})
    assert len(set(prefixes)) == 1
    assert len(set(suffixes)) == 2
    for essay in (original, second):
        assert sum(essay["text"].strip().encode() in suffix for suffix in suffixes) == 1

    explicit = str(tmp_path / "explicit.json")
    validation = cli(tmp_path, "validate", "--config", explicit)
    assert validation["valid"] and validation["response_count"] == 2
    plan = cli(tmp_path, "plan", "--config", explicit)
    assert (plan["response_count"], plan["logical_tasks"], plan["requests"]) == (
        2,
        24,
        2,
    )
    assert plan["cache_policy"] == "explicit" and plan["cache_report"] == "unknown"
    preview = cli(
        tmp_path, "templates", "preview", "--config", explicit, "--item-id", ITEM
    )
    assert preview["text"].encode() == batch_rows["explicit"][0][0]
    assert preview["explicit_cache"]["prefixes"] == [
        {
            "schema_version": 1,
            "anchor": "output_instructions",
            "prefix_bytes": prefix_bytes,
            "prefix_sha256": bytes_digest(prefixes[0]),
        }
    ]

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A remote control reached the OpenAI Batch adapter")

    monkeypatch.setattr(openai_batch.OpenAIBatchAdapter, "__init__", forbidden)
    for control in (submit_batch, resume_batch):
        with pytest.raises(
            LifecycleError, match="require separate qualification"
        ) as error:
            control("explicit", store=store)
        assert error.value.category == "unsupported_capability"
    assert service.events() == []


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6.1-terra"])
@pytest.mark.parametrize(
    "scenario,condition,cap",
    [
        ("grouped_scores", "all_12_score_only", 4096),
        ("grouped_explanations", "all_12_score_explanation", 8192),
        ("independent_scores", "one_trait_score_only", 2048),
        ("independent_explanations", "one_trait_score_explanation", 4096),
    ],
)
@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
def test_study_conditions(
    tmp_path: Path,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
    model: str,
    scenario: str,
    condition: str,
    cap: int,
) -> None:
    exercise_condition(tmp_path, archived_previews, model, scenario, condition, cap)


def exercise_condition(
    tmp_path: Path,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
    model: str,
    scenario: str,
    condition: str,
    cap: int,
) -> dict[str, Any]:
    original, native = archived_previews
    slug = model.replace("-", "_").replace(".", "_")
    source = PACKAGE / "sources/rubric/configs" / f"{slug}__{condition}.yaml"
    spec_data = load_run_spec(source).model_dump(mode="json")
    spec_data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    spec_data["execution"]["mode"] = "batch_native"
    spec_data["generation"] = {"max_output_tokens": cap}
    spec_data["capture"] = "full"
    config = tmp_path / "config.json"
    config.write_text(json.dumps(spec_data), encoding="utf-8")
    spec = load_run_spec(config)
    assert spec.rubric is not None
    independent = scenario.startswith("independent_")
    expected_count = 12 if independent else 1
    archives = {
        row["prompt_sha256"]: row
        for row in native
        if (row["model"], row["scenario"], row["tier"]) == (model, scenario, "default")
    }
    assert len(archives) == expected_count

    service = Service(tmp_path / "service.sqlite")
    plan = cli(tmp_path, "plan", "--config", str(config))
    assert (plan["response_count"], plan["logical_tasks"], plan["requests"]) == (
        1,
        12,
        expected_count,
    )
    preview = cli(
        tmp_path,
        "templates",
        "preview",
        "--config",
        str(config),
        "--item-id",
        ITEM,
        "--trait",
        TRAIT,
    )
    commitment = preview["output_commitment"]
    assert commitment["selection"]["mechanism"] == MECHANISM
    assert commitment["selection"]["native_support"] == "unknown"
    assert commitment["selection"]["authority_kind"] == "qualification_probe"
    assert commitment["scope"]["model"] == model
    assert commitment["repetition"] == "omit"

    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    selection = ("--run", "001", "--store", str(store))
    cli(tmp_path, "batch", "prepare", "--config", str(config), *selection)
    if scenario == "grouped_scores":
        other = tmp_path / "other-model.json"
        other_model = "gpt-6-luna" if model == "gpt-6.1-terra" else "gpt-6.1-terra"
        other.write_text(
            json.dumps(spec_data | {"model": other_model}), encoding="utf-8"
        )
        cli(
            tmp_path, "batch", "submit", "--config", str(other), *selection, exit_code=1
        )
    assert service.events() == []
    with ReadOnlyRepository(store) as repo:
        artifacts = ArtifactStore(repo.run_directory("001"), create=False)
        (shard_row,) = repo.connection.execute(
            "SELECT record_json FROM batch_preparations"
        )
        shard = OpenAIBatchShardV1.model_validate_json(shard_row[0])
        assert shard.member_count == expected_count
        assert (shard.context.endpoint, shard.context.model) == ("responses", model)
        manifest = json.loads(artifacts.read(repo.get_manifest("001").artifact))
        seal = repo.get_manifest("001").artifact.sha256
        assert manifest["batch_context"] == shard.context.model_dump(mode="json")
        upload = artifacts.read(shard.input)
        members = [
            BatchMemberV1.model_validate_json(row[0])
            for row in repo.connection.execute(
                "SELECT record_json FROM batch_prepared_members ORDER BY position"
            )
        ]
        assert {member.prompt.sha256 for member in members} == set(archives)
        assert len({member.request_uid for member in members}) == expected_count
        assert len({member.attempt_id for member in members}) == expected_count
        task_ids: dict[str, list[str]] = {}
        for member, row_raw in zip(members, upload.splitlines(), strict=True):
            task_ids[member.attempt_id] = list(
                repo.attempt_task_ids("001", member.attempt_id)
            )
            archive = archives[member.prompt.sha256]["files"]
            payload = artifacts.read(member.payload)
            body = json.loads(payload)
            row = json.loads(row_raw)
            assert row == dict(
                custom_id=member.member_key,
                method="POST",
                url="/v1/responses",
                body=body,
            )
            assert row_raw.endswith(b',"body":' + payload + b"}")
            assert set(body).isdisjoint({"reasoning", "temperature", "top_p"})
            assert body["prompt_cache_options"] == {"mode": "explicit"}
            assert payload.replace(
                b',"prompt_cache_options":{"mode":"explicit"}', b"", 1
            ) == archive["00.payload.json"].encode("utf-8")
            assert body["text"]["format"]["type"] == "json_schema"
            assert body["text"]["format"]["strict"] is True
            prompt = artifacts.read(member.prompt).decode("utf-8")
            assert body["input"] == [
                {"role": "user", "content": [{"type": "input_text", "text": prompt}]}
            ]
            assert prompt == archive["00.prompt.txt"]

            schema = json.loads(archive["00.schema.json"])
            variants = schema["properties"]["scores"]["items"]["oneOf"]
            trait_ids = [
                variant["properties"]["trait_id"]["const"] for variant in variants
            ]
            suffix = f"__{trait_ids[0]}" if independent else ""
            historical = original[f"{slug}__{condition}{suffix}"]
            assert schema == json.loads(historical["schema_text"])
            for boundary, index in (
                ("\n## Output Format\n", 0),
                ("\n## Student Essay\n", 1),
            ):
                assert (
                    prompt.split(boundary, 1)[index]
                    == historical["text"].split(boundary, 1)[index]
                )
            assert "Required JSON schema:" not in prompt
            if TRAIT in trait_ids:
                assert preview["text"] == prompt
                assert commitment["schema_text"] == archive["00.schema.json"]
                assert commitment["projection"] == json.loads(
                    archive["00.projection.json"]
                )
                projected = json.loads(commitment["sdk_config_fragment_text"])
                assert projected == {"text": body["text"]}

    service.configure(store, spec)
    cli(
        tmp_path,
        "batch",
        "approve-openai-submit",
        *selection,
        *approval(seal, members=expected_count, input_bytes=len(upload), tokens=cap),
        study=True,
    )
    sealed = (*selection, "--openai-study-seal", seal)
    # Recover an accepted create whose acknowledgment was lost, via a new CLI process.
    lose_ack = scenario == "independent_explanations"
    service.set("lose_create_ack", lose_ack)
    status = cli(
        tmp_path,
        "batch",
        "submit",
        *sealed,
        exit_code=3 if lose_ack else 0,
        study=True,
    )
    assert status["batch"]["accepted_jobs"] == (0 if lose_ack else 1)
    assert (
        cli(tmp_path, "batch", "status", *sealed, "--refresh", study=True)["batch"][
            "accepted_jobs"
        ]
        == 1
    )
    with service.connect() as db:
        (job,) = db.execute("SELECT id,body FROM jobs").fetchall()
        (uploaded,) = db.execute(
            "SELECT id,body FROM files WHERE purpose='batch'"
        ).fetchall()
    job_state = json.loads(job[1])
    assert job[0] == "batch_1" and job_state["input_file_id"] == uploaded[0]
    assert job_state["endpoint"] == "/v1/responses" and uploaded[1] == upload
    if lose_ack:
        assert ("GET", "/v1/batches") in service.events()

    partial_path = None
    partial_bytes = None
    if independent:
        cli(
            tmp_path,
            "batch",
            "collect",
            *sealed,
            "--max-result-rows",
            "1",
            exit_code=3,
            study=True,
        )
        partial = cli(tmp_path, "results", "provenance", *selection)
        partial_path = companion(partial, "results.jsonl")
        partial_bytes = partial_path.read_bytes()
        assert [row["attempt_id"] for row in records(partial_path)] == [
            members[-1].attempt_id
        ]
        cli(tmp_path, "batch", "resume", *sealed, exit_code=3, study=True)
    else:
        cli(tmp_path, "batch", "collect", *sealed, exit_code=3, study=True)
    status = cli(tmp_path, "batch", "resume", *sealed, study=True)
    assert (
        status["batch"]["accepted_jobs"] == 1
        and not status["batch"]["recovery_required"]
    )
    final = cli(tmp_path, "results", "provenance", *selection)
    results = records(companion(final, "results.jsonl"))
    evidence = records(companion(final, "members.jsonl"))
    by_attempt = {member["preparation"]["attempt_id"]: member for member in evidence}
    assert len(evidence) == len(by_attempt) == expected_count
    assert len(results) == 12
    assert {row["trait_id"] for row in results} == {
        trait.trait_id for trait in spec.rubric.traits
    }
    for row in results:
        member = by_attempt[row["attempt_id"]]
        assert row["request_uid"] == member["preparation"]["request_uid"]
        assert row["task_id"] in task_ids[row["attempt_id"]]
        assert (row["run_id"], row["item_id"], row["model"], row["status"]) == (
            "001",
            ITEM,
            model,
            "complete",
        )
        assert row["category_label"] == "0" and row["numeric_category_value"] == 0
        assert row["probabilities"] is None
        assert (row["explanation"] is not None) == spec.execution.explanations
    assert {row["task_id"] for row in results} == {
        task for ids in task_ids.values() for task in ids
    }
    assert {entry["preparation"]["member_key"] for entry in evidence} == {
        member.member_key for member in members
    }
    for entry in evidence:
        prepared = entry["preparation"]
        receipt = entry["evidence"]
        assert receipt["member_key"] == prepared["member_key"]
        assert receipt["identity"]["request_uid"] == prepared["request_uid"]
        assert receipt["identity"]["attempt_id"] == prepared["attempt_id"]
        assert receipt["usage"]["invocation_kind"] == "native_batch"
        assert receipt["usage"]["sdk_version"] == "3.42.1"
        assert receipt["usage"]["reported_model"] == "synthetic-reported-model"
    assert (
        len({entry["evidence"]["identity"]["observation_id"] for entry in evidence})
        == expected_count
    )
    assert (
        sum(entry["evidence"]["usage"]["total_tokens"] for entry in evidence)
        == 30 * expected_count
    )
    cli(tmp_path, "batch", "resume", *sealed, study=True)
    replay = cli(tmp_path, "results", "provenance", *selection)
    assert records(companion(replay, "results.jsonl")) == results
    assert records(companion(replay, "members.jsonl")) == evidence
    assert [event for event in service.events() if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ]
    if partial_path is not None:
        assert partial_path.read_bytes() == partial_bytes
    return final


@pytest.mark.r_interop
@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
def test_r_consumes_native_grouped_scores_and_explanations(
    tmp_path: Path, archived_previews: tuple[dict[str, Any], list[dict[str, Any]]]
) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    report = exercise_condition(
        tmp_path,
        archived_previews,
        "gpt-6.1-terra",
        "grouped_explanations",
        "all_12_score_explanation",
        8192,
    )
    script = """
args <- commandArgs(trailingOnly = TRUE)
read_jsonl <- function(path) lapply(readLines(path, encoding = "UTF-8"),
  jsonlite::fromJSON, simplifyVector = FALSE)
results <- read_jsonl(args[[1L]])
members <- read_jsonl(args[[2L]])
csv <- read.csv(args[[3L]], colClasses = "character", na.strings = "NA",
  check.names = FALSE, encoding = "UTF-8")
stopifnot(length(results) == nrow(csv), nrow(csv) == 12L, length(members) == 1L,
  all(csv$run_id == "001"), all(csv$category_label == "0"),
  all(as.numeric(csv$numeric_category_value) == 0), all(is.na(csv$probabilities_json)),
  all(csv$model == "gpt-6.1-terra"), all(csv$mode == "batch_native"))
receipt <- members[[1L]]$evidence
stopifnot(receipt$usage$total_tokens == 30L, is.null(receipt$usage$reported_cost))
for (i in seq_along(results)) {
  row <- results[[i]]
  coding <- jsonlite::fromJSON(csv$resolved_levels_json[[i]])
  stopifnot(identical(coding$label, c("0", "1", "2")),
    identical(as.numeric(coding$numeric_value), c(0, 1, 2)),
    identical(row$category_label, csv$category_label[[i]]), is.null(row$probabilities),
    identical(row$task_id, csv$task_id[[i]]), identical(row$trait_id, csv$trait_id[[i]]),
    identical(row$request_uid, receipt$identity$request_uid),
    identical(row$request_uid, csv$request_uid[[i]]),
    identical(row$attempt_id, receipt$identity$attempt_id),
    identical(row$attempt_id, csv$attempt_id[[i]]),
    identical(row$explanation, csv$explanation[[i]]), nzchar(row$explanation))
}
"""
    process = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            script,
            *(
                str(companion(report, name))
                for name in ("results.jsonl", "members.jsonl", "results_r.csv")
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, (process.stdout, process.stderr)
