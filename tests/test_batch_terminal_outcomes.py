"""Installed, credential-free reads of synthetic Batch terminal member evidence."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fixture_artifacts import snapshot
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_original_waves_cli import prepare as prepare_anthropic
from test_anthropic_study_batch_cli import cli as anthropic_cli
from test_gemini_configured_collection_capacity import (
    _configured_case,  # pyright: ignore[reportPrivateUsage]
    _row,  # pyright: ignore[reportPrivateUsage]
)
from test_openai_original_waves_cli import (
    corrupt_synthetic_registry,
    expire_wave,
    named_audit,
)
from test_openai_original_waves_cli import (
    prepare as prepare_openai,
)
from test_openai_responses_batch_study import cli as openai_cli
from test_openai_responses_batch_study import companion, records

from judgmentllm import export_batch_provenance, export_batch_terminal_outcomes
from judgmentllm.execution import batch_terminal_outcomes
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.repository import Repository
from scripts.anthropic_batch_fixture import PRIVATE
from scripts.gemini_batch_fixture import CONFIGURED_KEY

_MARKER = "synthetic-student-answer-must-stay-private"


def _read(
    root: Path,
    audit: dict[str, Any],
    *options: str,
    code: int = 0,
    audit_digest: str | None = None,
    destination: Path | None = None,
) -> dict[str, Any]:
    manifest = audit["manifest"]
    if destination is None:
        destination = root / "diagnostics"
        destination.mkdir(exist_ok=True)
    before = snapshot(destination)
    python = os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON", sys.executable)
    console = Path(python).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    # Deny any accidental network use in the credential-free installed reader.
    (root / "sitecustomize.py").write_text(
        "import socket\n"
        "def denied(*args, **kwargs):\n"
        "    raise AssertionError('Batch reader attempted network access')\n"
        "socket.getaddrinfo = socket.create_connection = denied\n"
        "socket.socket.connect = socket.socket.connect_ex = denied\n",
        encoding="utf-8",
    )
    process = subprocess.run(
        [
            str(console),
            "batch",
            "terminal-outcomes",
            "--json",
            "--run",
            manifest["run_id"],
            "--store",
            str(root / "store"),
            "--bundle-id",
            manifest["bundle_id"],
            "--source-manifest-sha256",
            manifest["cut"]["source_manifest_sha256"],
            "--audit-manifest-sha256",
            audit_digest or bytes_digest(Path(audit["manifest_path"]).read_bytes()),
            "--destination",
            str(destination),
            *options,
        ],
        cwd=root,
        env={
            **{
                key: os.environ[key]
                for key in ("PATH", "SystemRoot", "WINDIR")
                if key in os.environ
            },
            "HOME": str(root),
            "USERPROFILE": str(root),
            "PYTHONPATH": str(root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(root),
            "TMP": str(root),
            "TEMP": str(root),
        },
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    for marker in (
        PRIVATE,
        _MARKER,
        "synthetic provider error",
        "Authorization",
        CONFIGURED_KEY,
        "unlisted_code",
        "Internal error encountered.",
    ):
        assert marker not in process.stdout + process.stderr
    assert process.returncode == code, (process.stdout, process.stderr)
    envelope = json.loads(process.stdout)
    if code:
        assert envelope["status"] == "error"
        assert snapshot(destination) == before
        assert not envelope["artifacts"]
        return envelope
    data = envelope["data"]
    assert envelope["run_id"] == manifest["run_id"] == "001"
    assert data["bundle_id"] == manifest["bundle_id"]
    assert data["cut"] == manifest["cut"]
    assert data["audit_manifest_sha256"] == bytes_digest(
        Path(audit["manifest_path"]).read_bytes()
    )
    stream = Path(envelope["artifacts"]["terminal_outcomes"])
    assert stream == destination / data["file"]["relative_path"]
    wire = stream.read_bytes()
    assert data["file"]["sha256"] == bytes_digest(wire)
    assert data["file"]["byte_length"] == len(wire)
    rows = [json.loads(line) for line in wire.splitlines()]
    assert data["row_count"] == len(rows)
    assert not set(destination.glob(".pending-*"))
    for marker in (
        PRIVATE,
        _MARKER,
        "Authorization",
        CONFIGURED_KEY,
        "Internal error encountered.",
    ):
        assert marker.encode() not in wire
    members = {
        row["preparation"]["member_key"]: row["preparation"]
        for row in records(companion(audit, "members.jsonl"))
    }
    for row in rows:
        member = members[row["member_key"]]
        assert (row["request_uid"], row["attempt_id"]) == (
            member["request_uid"],
            member["attempt_id"],
        )
        assert row["provider_message"] is None
    return {"descriptor": envelope, "outcomes": rows, **data}


@pytest.mark.serial
@pytest.mark.parametrize("recognized", [True, False], ids=["verified", "unavailable"])
def test_openai_terminal_outcomes_keep_original_cut(
    tmp_path: Path, recognized: bool
) -> None:
    scope, service, _ = prepare_openai(tmp_path, requests=4)
    service.set("initial_status", "expired")
    openai_cli(tmp_path, "batch", "submit", *scope, study=True, exit_code=3)
    empty = named_audit(tmp_path, scope)
    failed = expire_wave(service, 1, count=1)
    if not recognized:
        file = "file-error_1"
        wire = service.file(file)[0].replace(b"batch_expired", b"unlisted_code")
        service.file(file, body=wire, declared=len(wire))
    for _ in range(2):
        openai_cli(
            tmp_path, "batch", "collect", *scope, "--wait", study=True, exit_code=3
        )
    cut = named_audit(tmp_path, scope)
    before, calls = snapshot(tmp_path / "store"), service.events()
    data = _read(tmp_path, cut)
    assert [row["member_key"] for row in data["outcomes"]] == failed
    row = data["outcomes"][0]
    assert (row["outcome"], row["provider_code"], row["provider_reason"]) == (
        ("expired", "batch_expired", None)
        if recognized
        else ("provider_error", None, None)
    )
    assert cut["manifest"]["cut"]["member_receipt_count"] == 2
    assert _read(tmp_path, empty)["outcomes"] == []
    pin = bytes_digest(Path(empty["manifest_path"]).read_bytes())
    _read(tmp_path, cut, code=1, audit_digest=pin)
    _read(tmp_path, cut, destination=tmp_path / "store", code=2)
    assert _read(tmp_path, cut)["descriptor"] == data["descriptor"]
    assert service.events() == calls
    assert snapshot(tmp_path / "store") == before


@pytest.mark.serial
def test_anthropic_terminal_outcomes_distinguish_result_type_and_code(
    tmp_path: Path,
) -> None:
    service, scope, _ = prepare_anthropic(tmp_path, comparative=True)
    service.set("first_result", "server_error")
    service.set("expire_original_positions", [1])
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    cut = anthropic_cli(tmp_path, "results", "provenance", *scope, mode="closed")[
        "data"
    ]
    assert cut["manifest"]["cut"]["member_receipt_count"] == 2
    before, calls = snapshot(tmp_path / "store"), service.events()
    data = _read(tmp_path, cut)
    assert [
        (row["outcome"], row["provider_code"], row["provider_reason"])
        for row in data["outcomes"]
    ] == [
        ("provider_error", "api_error", "errored"),
        ("expired", None, "expired"),
    ]
    assert service.events() == calls
    assert snapshot(tmp_path / "store") == before


@pytest.fixture(scope="module")
def gemini_terminal_report(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, Any], Path]:
    root = tmp_path_factory.mktemp("terminal-outcomes")
    service, config, cli = _configured_case(root, count=133, comparative=True)
    service.set("study_prepare", True)
    service.set("study_pure_success", True)
    service.set("shards", 2)
    prepared = cli(
        "batch",
        "prepare",
        "--config",
        str(config),
        "--max-job-requests",
        "132",
        key=None,
    )
    remote = ("--gemini-developer-seal", prepared["data"]["source_manifest_sha256"])
    cli("batch", "submit", *remote, expected=3)
    keys = service.get("keys", 0)
    status_rows = [
        {"code": 13, "message": "Internal error encountered."},
        {"code": 14, "message": _MARKER},
        *({"code": 13} for _ in range(128)),
        {"code": 13, "message": f"Authorization: Bearer {CONFIGURED_KEY}"},
    ]
    wire_rows = [
        json.dumps({"key": key, "status": status})
        for key, status in zip(keys[:-1], status_rows, strict=True)
    ]
    wire_rows.append(_row(keys[-1], 131, comparative=True).decode())
    service.set("result", "\n".join(wire_rows), 0)
    cli(
        "batch",
        "collect",
        *remote,
        "--wait",
        "--wait-seconds",
        "12",
        "--max-result-rows",
        "132",
        expected=3,
    )
    cut = cli("results", "provenance", key=None)["data"]
    before, calls = snapshot(root / "store"), (service.calls(0), service.calls(1))
    data = _read(root, cut)
    assert data["provider"] == "gemini"
    assert cut["manifest"]["cut"]["member_receipt_count"] == 131
    assert data["row_count"] == 130
    assert [
        (row["provider_code"], row["member_key"]) for row in data["outcomes"]
    ] == list(zip([13, 14] + [13] * 128, keys[:130], strict=True))
    assert [row["judgmentllm_diagnostic"] for row in data["outcomes"][:2]] == [
        "INTERNAL (13)",
        "UNAVAILABLE (14)",
    ]
    assert all(
        row["outcome"] == "provider_error" and row["provider_reason"] is None
        for row in data["outcomes"]
    )
    assert (service.calls(0), service.calls(1)) == calls
    assert snapshot(root / "store") == before
    path = root / "outcomes.json"
    path.write_text(json.dumps(data["descriptor"]), encoding="utf-8")
    return root, cut, path


@pytest.mark.serial
def test_gemini_terminal_export_crosses_128(
    gemini_terminal_report: tuple[Path, dict[str, Any], Path],
) -> None:
    _, _, report = gemini_terminal_report
    assert json.loads(report.read_bytes())["data"]["row_count"] == 130


@pytest.mark.serial
@pytest.mark.parametrize("mismatch", ["status", "file"])
def test_gemini_terminal_export_rejects_different_status_or_file(
    tmp_path: Path,
    gemini_terminal_report: tuple[Path, dict[str, Any], Path],
    mismatch: str,
) -> None:
    root, saved, _ = gemini_terminal_report
    store = tmp_path / "store"
    shutil.copytree(root / "store", store)
    run_id = saved["manifest"]["run_id"]
    with Repository(store) as repository:
        sequence, raw = repository.connection.execute(
            "SELECT fact_seq,record_json FROM batch_facts WHERE run_id=? AND "
            + (
                "kind='status' AND json_extract(record_json,'$.provider_state')='succeeded'"
                if mismatch == "status"
                else "kind='cursor' AND entity_id LIKE 'gemini-study-media:%'"
            ),
            (run_id,),
        ).fetchone()
        record = json.loads(raw)
        if mismatch == "status":
            record["output_file"] = "files/different-terminal-output"
        else:
            record["binding"]["name"] = "files/different-generated-file"
        encoded = canonical_bytes(record)
        artifact = ArtifactStore(repository.run_directory(run_id)).put(
            encoded, "application/json"
        )
        repository.register_artifact(run_id, artifact)
    with corrupt_synthetic_registry(
        store / "registry.sqlite3", "batch_facts_immutable_update"
    ) as db:
        db.execute(
            "UPDATE batch_facts SET receipt_sha256=?,record_json=? WHERE fact_seq=?",
            (artifact.sha256, encoded.decode(), sequence),
        )
    reopened = dict(
        saved,
        manifest_path=str(
            store / Path(saved["manifest_path"]).relative_to(root / "store")
        ),
    )
    _read(tmp_path, reopened, code=1)
    # Republish only in this disposable fixture so its exact pinned controls now
    # agree with the registry. The status-to-File binding must still fail.
    republished = export_batch_provenance(run_id, store=store).model_dump(mode="json")
    assert republished["manifest"]["bundle_id"] != saved["manifest"]["bundle_id"]
    before = snapshot(store)
    _read(tmp_path, republished, code=1)
    assert snapshot(store) == before


@pytest.mark.parametrize(
    "limit", ["MAX_OUTCOME_RECORDS", "MAX_OUTCOME_BYTES", "MAX_OUTCOME_RECORD_BYTES"]
)
def test_export_limit_discards_staged_output(
    tmp_path: Path,
    gemini_terminal_report: tuple[Path, dict[str, Any], Path],
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
) -> None:
    root, audit, report = gemini_terminal_report
    data = json.loads(report.read_bytes())["data"]
    size = data["file"]["byte_length"] // 2 if limit == "MAX_OUTCOME_BYTES" else 1
    monkeypatch.setattr(batch_terminal_outcomes, limit, size)
    with pytest.raises(LifecycleError, match="exceeds its limits"):
        export_batch_terminal_outcomes(
            "001",
            store=root / "store",
            bundle_id=data["bundle_id"],
            audit_manifest_sha256=bytes_digest(
                Path(audit["manifest_path"]).read_bytes()
            ),
            source_manifest_sha256=data["cut"]["source_manifest_sha256"],
            destination=tmp_path,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.r_interop
def test_r_reads_gemini_terminal_outcomes(
    gemini_terminal_report: tuple[Path, dict[str, Any], Path],
) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None
    _, audit, report = gemini_terminal_report
    subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            "args <- commandArgs(TRUE); x <- jsonlite::fromJSON(args[1], simplifyVector=FALSE); "
            "audit <- jsonlite::fromJSON(args[2], simplifyVector=FALSE); "
            "d <- x$data; file <- x$artifacts$terminal_outcomes; "
            "stopifnot(file.size(file) == d$file$byte_length, grepl('^[0-9a-f]{64}$', d$file$sha256)); "
            "if ('sha256sum' %in% getNamespaceExports('tools')) "
            "stopifnot(unname(getExportedValue('tools', 'sha256sum')(file)) == d$file$sha256, "
            "unname(getExportedValue('tools', 'sha256sum')(args[2])) == d$audit_manifest_sha256); "
            "fields <- sort(names(d$cut)); "
            "stopifnot(identical(d$cut[fields], audit$cut[fields]), "
            "identical(d$bundle_id, audit$bundle_id)); "
            "r <- lapply(readLines(file), jsonlite::fromJSON, simplifyVector=FALSE); "
            "stopifnot(x$run_id == '001', d$terminal_outcomes_version == 1L, "
            "length(r) == d$row_count, length(r) == 130L, "
            "identical(vapply(r[1:2], function(y) y$provider_code, integer(1)), c(13L, 14L)), "
            "all(vapply(r, function(y) is.character(y$request_uid) && "
            "is.character(y$attempt_id) && is.null(y$provider_message), logical(1))))",
            str(report),
            audit["manifest_path"],
        ],
        check=True,
        timeout=30,
    )
