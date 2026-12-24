"""Installed CLI acceptance for the original #39 comparative study, entirely offline."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

import pytest
from openai_batch_fixture import Service, install
from test_openai_responses_batch_study import (
    MECHANISM,
    PACKAGE,
    approval,
    cli,
    companion,
    records,
)
from test_openai_responses_batch_study import archived_previews as archived_previews

from judgmentllm import BatchSubmitLimitsV1, submit_batch
from judgmentllm.batch_models import OpenAIBatchShardV1
from judgmentllm.config import load_run_spec
from judgmentllm.execution._openai_batch_admission import _store_identity  # pyright: ignore[reportPrivateUsage]
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository

CJ = PACKAGE / "sources/cj"
MODELS = ("gpt-6-luna", "gpt-6.1-terra")
CAP = 2048
CONSENT = ("--accept-charges", "--accept-provider-retention")
SPEND_LIMIT = ("--max-spend-microusd", "1000000")
POSTS = [("POST", "/v1/files"), ("POST", "/v1/batches")]


def budget_packet(store: Path, expiry: datetime, tokens: int) -> dict[str, Any]:
    with Repository(store) as repo:
        seal = repo.get_manifest("001").artifact.sha256
        identity = _store_identity(repo)
        (row,) = repo.connection.execute("SELECT record_json FROM batch_preparations")
        shard = OpenAIBatchShardV1.model_validate_json(row[0])
    return {
        "schema_version": 1,
        "provider": "openai",
        "endpoint": "responses",
        "model": shard.context.model,
        "store_identity_sha256": identity,
        "manifest_sha256": seal,
        "shard_id": shard.shard_id,
        "input_sha256": shard.input.sha256,
        "member_count": shard.member_count,
        "billable_input_token_bound": 100_001,
        "input_bound_evidence_sha256": "1" * 64,
        "max_output_tokens_per_member": tokens,
        "pricing_basis": "responses_batch_uncached_upper_bound",
        "input_microusd_per_million_tokens": 2_000_001,
        "output_microusd_per_million_tokens": 4_000_000,
        "price_evidence_sha256": "2" * 64,
        "approved_spend_microusd": 1_000_000,
        "files_retention_anchor": "created_at",
        "files_retention_seconds": 2_592_000,
        "retention_evidence_sha256": "3" * 64,
        "expires_at": expiry.isoformat().replace("+00:00", "Z"),
    }


def issue_budget(
    service: Service, packet: dict[str, Any], digest: str | None = None
) -> str:
    raw = canonical_bytes(packet)
    digest = digest if digest is not None else bytes_digest(raw)
    service.set("reviewed_comparative_budget", (raw.decode(), digest))
    return digest


def study_config(model: str) -> dict[str, Any]:
    stem = model.replace("-", "_").replace(".", "_")
    source = CJ / "configs" / f"{stem}__cj_13_independent_score_only.yaml"
    data = load_run_spec(source).model_dump(mode="json")
    data["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    data["execution"]["mode"] = "batch_native"
    return data | {"capture": "full", "generation": {"max_output_tokens": CAP}}


def prepare_comparative(
    root: Path,
    model: str,
    *,
    capped: bool = True,
    capture: Literal["full", "minimal"] = "full",
    pairs: Path | None = None,
) -> tuple[Path, str, Service]:
    data = study_config(model)
    data["capture"] = capture
    if not capped:
        del data["generation"]
    if pairs is not None:
        data["pairs"]["path"] = str(pairs)
    config = root / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = root / "store"
    store.mkdir(mode=0o700)
    service = Service(root / "service.sqlite")
    prepared = cli(
        root,
        "batch",
        "prepare",
        "--run",
        "001",
        "--store",
        str(store),
        "--config",
        str(config),
        study=True,
        key="",
    )
    assert service.events() == []
    service.configure(store, load_run_spec(config))
    return store, prepared["source_manifest_sha256"], service


def exercise_ordinary(root: Path, model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    full = model == MODELS[0]
    store, seal, service = prepare_comparative(
        root, model, capped=full, capture="full" if full else "minimal"
    )
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, root, "batch", study=True)
    assert invoke("status", *selection, key="")["batch"]["accepted_jobs"] == 0
    for command in ("status", "resume", "collect"):
        args = (*selection, "--refresh") if command == "status" else selection
        invoke(command, *args, key="", exit_code=3, error_category="partial_completion")
    for limit in ("--max-members", "--max-input-bytes", "--max-output-tokens"):
        invoke(
            "submit", *selection, limit, "1", exit_code=2, error_category="validation"
        )
    assert service.events() == []

    submitted = invoke("submit", *selection, "--max-members", "13", full_envelope=True)
    data = submitted["data"]
    assert submitted["run_id"] == "001" and submitted["status"] == "ok"
    assert data["source_manifest_sha256"] == seal
    receipt = data["create_receipt"]
    assert receipt["remote_id"] == "batch_1" and receipt["outcome"] == "accepted"
    assert data["batch"]["accepted_jobs"] == 1
    assert service.events() == [("LOOKUP", "openai"), *POSTS]
    assert invoke("submit", *selection, key="")["create_receipt"] == receipt
    local = invoke("status", *selection, key="")
    assert local["batch"]["accepted_jobs"] == 1 and "create_receipt" not in local
    assert service.events() == [("LOOKUP", "openai"), *POSTS]
    with ReadOnlyRepository(store) as repository:
        run = repository.run_directory("001")
        raw = (run / "batch/operations" / f"{receipt['instance_id']}.json").read_bytes()
        assert receipt == json.loads(raw)
        assert not (run / "batch/openai-study-approval.json").exists()
        (shard,) = repository.connection.execute(
            "SELECT record_json FROM batch_preparations"
        )
        input_artifact = OpenAIBatchShardV1.model_validate_json(shard[0]).input
        (private,) = repository.connection.execute(
            "SELECT record_json FROM batch_facts WHERE entity_id='openai-comparative-sender'"
        )
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
        ((upload,),) = db.execute(
            "SELECT body FROM files WHERE purpose='batch'"
        ).fetchall()
    assert (bytes_digest(upload), len(upload)) == (
        input_artifact.sha256,
        input_artifact.byte_length,
    )
    if full:
        assert ArtifactStore(run, create=False).read(input_artifact) == upload
    else:
        assert input_artifact.relative_path is None
    for row in (json.loads(line) for line in upload.splitlines()):
        assert row["body"]["model"] == model
        assert row["body"]["text"]["format"]["strict"] is True
        if full:
            assert row["body"]["max_output_tokens"] == CAP
        else:
            assert "max_output_tokens" not in row["body"]

    invoke(
        "status",
        *selection,
        "--refresh",
        key="synthetic-replacement-key",
        exit_code=2,
        error_category="validation",
    )
    assert service.events() == [("LOOKUP", "openai"), *POSTS, ("LOOKUP", "openai")]
    assert invoke("status", *selection, "--refresh")["batch"]["missing_members"] == 13
    collected = invoke(
        "resume", *selection, exit_code=3, error_category="partial_completion"
    )
    assert collected["batch"]["missing_members"] == 0
    assert not invoke("collect", *selection)["batch"]["recovery_required"]
    report = cli(root, "results", "provenance", *selection)
    (job,) = records(companion(report, "jobs.jsonl"))
    assert job["remote_id"] == receipt["remote_id"]
    assert records(companion(report, "operations.jsonl"))[-1]["receipt"] == receipt
    assert (
        cli(
            root,
            "results",
            "provenance",
            *selection,
            "--bundle-id",
            report["manifest"]["bundle_id"],
        )["manifest"]
        == report["manifest"]
    )
    controls = companion(report, "controls.jsonl").read_bytes()
    assert json.loads(private[0])["key_mac"].encode() not in controls
    assert [event for event in service.events() if event[0] == "POST"] == POSTS
    for path in root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            for secret in (b"synthetic-batch-key", b"synthetic-replacement-key"):
                assert secret not in content
                assert bytes_digest(secret).encode() not in content
    return submitted, report


@pytest.mark.parametrize("model", MODELS)
def test_installed_ordinary_comparative_submit(tmp_path: Path, model: str) -> None:
    exercise_ordinary(tmp_path, model)


def test_ordinary_comparative_python_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, seal, service = prepare_comparative(tmp_path, MODELS[0])
    install(monkeypatch, service)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-batch-key")
    status = submit_batch(
        "001", store=store, submit_limits=BatchSubmitLimitsV1(max_members=13)
    )
    assert status.outcome == "ok" and status.source_manifest_sha256 == seal
    assert (
        status.create_receipt is not None
        and status.create_receipt.remote_id == "batch_1"
    )
    assert service.events() == POSTS


@pytest.mark.parametrize(
    "lose_create_ack", [False, True], ids=["accepted", "ambiguous"]
)
def test_ordinary_submit_io_budget_preserves_first_send(
    tmp_path: Path, lose_create_ack: bool
) -> None:
    originals = CJ / "pairs_demo.jsonl"
    first = records(originals)[0]
    repeat = first | {
        "pair_uid": "0001",
        "source_pair_uid": first["pair_uid"],
        "repetition_index": 1,
    }
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_bytes(
        originals.read_bytes()
        + (CJ / "pairs_reversal_demo.jsonl").read_bytes()
        + canonical_bytes(repeat)
        + b"\n"
    )
    store, seal, service = prepare_comparative(tmp_path, MODELS[0], pairs=pairs)
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    with ReadOnlyRepository(store) as repository:
        (row,) = repository.connection.execute(
            "SELECT record_json FROM batch_preparations"
        )
        shard = OpenAIBatchShardV1.model_validate_json(row[0])
    assert shard.input.byte_length > 65_536
    # The fixture streams one acknowledgment chunk plus EOF per mutation.
    minimum = (shard.input.byte_length + 65_535) // 65_536 + 8
    for steps in (1, minimum - 1):
        invoke(
            "submit",
            *selection,
            "--max-io-steps",
            str(steps),
            exit_code=2,
            error_category="validation",
            error_message=f"OpenAI comparative Batch submit needs at least {minimum} I/O steps",
        )
    assert service.events() == []
    with ReadOnlyRepository(store) as repository:
        for table in ("batch_facts", "batch_operations", "submissions"):
            assert (
                repository.connection.execute(f"SELECT * FROM {table}").fetchall() == []
            )

    service.set("lose_create_ack", lose_create_ack)
    expected = 3 if lose_create_ack else 0
    category = "partial_completion" if lose_create_ack else None
    submitted = invoke(
        "submit",
        *selection,
        "--max-io-steps",
        str(minimum),
        exit_code=expected,
        error_category=category,
    )
    assert submitted["source_manifest_sha256"] == seal
    assert service.events() == [("LOOKUP", "openai"), *POSTS]
    service.set("lose_create_ack", False)
    replay = invoke(
        "submit", *selection, key="", exit_code=expected, error_category=category
    )
    assert replay == submitted
    if lose_create_ack:
        assert replay["batch"]["unresolved_operations"] == 1
        assert replay["batch"]["accepted_jobs"] == 0
        assert "create_receipt" not in replay
    else:
        assert replay["create_receipt"]["remote_id"] == "batch_1"
    assert service.events() == [("LOOKUP", "openai"), *POSTS]
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]


def test_ordinary_wait_requires_projected_acceptance_unless_extended(
    tmp_path: Path,
) -> None:
    store, seal, service = prepare_comparative(tmp_path, MODELS[0])
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True)
    service.set("initial_status", "in_progress")
    invoke("submit", *selection, cut="create_receipt", exit_code=77)
    service.set("comparative_read_only", True)
    before = service.events()
    assert before == [("LOOKUP", "openai"), *POSTS]

    def evidence(table: str) -> list[tuple[Any, ...]]:
        with ReadOnlyRepository(store) as repository:
            return [
                tuple(row)
                for row in repository.connection.execute(
                    f"SELECT * FROM {table} ORDER BY rowid"
                )
            ]

    tables = (
        "batch_operations",
        "batch_facts",
        "submissions",
        "batches",
        "batch_member_receipts",
    )
    prelude = {table: evidence(table) for table in tables}
    with ReadOnlyRepository(store) as repository:
        run = repository.run_directory("001")
        (create,) = repository.connection.execute(
            "SELECT instance_id FROM batch_operations WHERE kind='create'"
        )
    receipt = run / "batch/operations" / f"{create[0]}.json"
    original = receipt.read_bytes()
    assert json.loads(original)["remote_id"] == "batch_1"

    short = invoke(
        "collect",
        *selection,
        "--wait",
        "--max-polls",
        "1",
        exit_code=3,
        error_category="partial_completion",
    )
    assert short["source_manifest_sha256"] == seal
    assert (
        short["batch"]["accepted_jobs"] == 0
        and short["batch"]["unresolved_operations"] == 1
    )
    assert service.events() == before
    assert {table: evidence(table) for table in tables} == prelude
    assert receipt.read_bytes() == original

    extended = invoke(
        "collect",
        *selection,
        "--wait",
        "--wait-seconds",
        "31",
        exit_code=3,
        error_category="partial_completion",
    )
    assert extended["source_manifest_sha256"] == seal
    assert (
        extended["batch"]["accepted_jobs"] == 1
        and extended["batch"]["unresolved_operations"] == 0
    )
    assert extended["batch"]["missing_members"] == 13
    assert evidence("batch_operations") == prelude["batch_operations"]
    assert evidence("batch_member_receipts") == []
    facts = evidence("batch_facts")
    previous_facts = prelude["batch_facts"]
    assert facts[: len(previous_facts)] == previous_facts
    added_facts = facts[len(previous_facts) :]
    assert {(row[2], row[3]) for row in added_facts if row[2] != "cursor"} == {
        ("operation", create[0]),
        ("status", create[0]),
    }
    assert all(
        row[3].startswith("openai-diagnostic:")
        for row in added_facts
        if row[2] == "cursor"
    )
    assert receipt.read_bytes() == original
    assert service.events()[len(before) :] == [
        ("LOOKUP", "openai"),
        ("GET", "/v1/batches/batch_1"),
        ("SLEEP", "30"),
        ("LOOKUP", "openai"),
        ("GET", "/v1/batches/batch_1"),
        ("SLEEP", "1.0"),
    ]

    with service.connect() as db:
        db.execute(
            "UPDATE jobs SET body=json_set(body,'$.status','completed','$.error_file_id',NULL)"
        )
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
    before = service.events()
    accepted = invoke("collect", *selection, "--wait", "--max-polls", "1")
    assert (
        accepted["batch"]["accepted_jobs"] == 1
        and accepted["batch"]["missing_members"] == 0
    )
    assert service.events()[len(before) :] == [
        ("LOOKUP", "openai"),
        ("GET", "/v1/batches/batch_1"),
        ("GET", "/v1/files/file-output_1"),
        ("GET", "/v1/files/file-output_1/content"),
        ("GET", "/v1/files/file-output_1"),
    ]
    assert [event for event in service.events() if event[0] == "POST"] == POSTS
    assert evidence("batch_operations") == prelude["batch_operations"]
    assert receipt.read_bytes() == original


@pytest.mark.skipif(
    sys.platform != "linux", reason="Private Linux study receipt controls"
)
@pytest.mark.parametrize(
    "retained", [True, False], ids=["receipt-before-projection", "lost-create-ack"]
)
def test_ordinary_submit_of_historical_comparative_job(
    tmp_path: Path, retained: bool
) -> None:
    pytest.importorskip("secretstorage")
    store, seal, service = prepare_comparative(tmp_path, MODELS[0])
    selection = ("--run", "001", "--store", str(store))
    sealed = (*selection, "--openai-keyring-seal", seal)
    legacy = partial(cli, tmp_path, "batch", study=True, keyring=True)
    ordinary = partial(cli, tmp_path, "batch", study=True, key="")
    expiry = datetime(2500, 1, 1, tzinfo=UTC)
    issue_budget(service, budget_packet(store, expiry, CAP))
    legacy(
        "approve-openai-submit",
        *selection,
        *approval(
            seal,
            members=13,
            input_bytes=1_000_000,
            tokens=CAP,
            selector="provider=openai",
            expires_at=expiry,
        ),
        *CONSENT,
        *SPEND_LIMIT,
    )
    service.set("lose_create_ack", not retained)
    if retained:
        legacy("submit", *sealed, cut="create_receipt", exit_code=77)
    else:
        legacy("submit", *sealed, exit_code=3, error_category="partial_completion")
    service.set("reviewed_comparative_budget", None)
    service.set("comparative_read_only", True)
    before = service.events()
    assert [event for event in before if event[0] == "POST"] == POSTS
    with ReadOnlyRepository(store) as repository:
        run = repository.run_directory("001")
        (creation,) = repository.connection.execute(
            "SELECT instance_id FROM batch_operations WHERE kind='create'"
        )
    receipt = run / "batch/operations" / f"{creation[0]}.json"
    assert receipt.exists() == retained
    assert ordinary("status", *selection)["batch"]["accepted_jobs"] == 0
    if retained:
        original = receipt.read_bytes()
        (upload,) = [path for path in receipt.parent.glob("*.json") if path != receipt]
        receipt.write_bytes(upload.read_bytes())
        try:
            ordinary("submit", *selection, exit_code=1, error_category="execution")
            assert ordinary("status", *selection)["batch"]["accepted_jobs"] == 0
        finally:
            receipt.write_bytes(original)
        recovered = ordinary("submit", *selection, cut="expired")
        assert recovered["source_manifest_sha256"] == seal
        assert recovered["create_receipt"] == json.loads(original)
        assert recovered["create_receipt"]["remote_id"] == "batch_1"
        assert (
            ordinary("submit", *selection)["create_receipt"]
            == recovered["create_receipt"]
        )
        assert ordinary("status", *selection)["batch"]["accepted_jobs"] == 1
        assert receipt.read_bytes() == original
    else:
        for _ in range(2):
            unresolved = ordinary(
                "submit", *selection, exit_code=3, error_category="partial_completion"
            )
            assert unresolved["batch"]["unresolved_operations"] == 1
            assert unresolved["batch"]["accepted_jobs"] == 0
            assert "create_receipt" not in unresolved
    assert service.events() == before
    assert receipt.exists() == retained


@pytest.mark.r_interop
def test_r_reads_ordinary_comparative_receipt(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    submitted, report = exercise_ordinary(tmp_path, MODELS[0])
    envelope = tmp_path / "submit.json"
    envelope.write_text(json.dumps(submitted), encoding="utf-8")
    code = """
args <- commandArgs(TRUE)
submission <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
jobs <- jsonlite::stream_in(file(args[2]), verbose = FALSE)
operations <- lapply(readLines(args[3]), jsonlite::fromJSON, simplifyVector = FALSE)
canonical <- jsonlite::stream_in(file(args[4]), verbose = FALSE)
csv <- read.csv(args[5], colClasses = 'character', na.strings = 'NA')
receipt <- submission$data$create_receipt
stopifnot(identical(submission$run_id, '001'), identical(submission$command, 'batch submit'),
          identical(receipt[sort(names(receipt))], operations[[2L]]$receipt),
          receipt$remote_id == jobs$remote_id,
          receipt$instance_id == jobs$submission_id, nrow(canonical) == 13L,
          all(canonical$manifest_sha256 == submission$data$source_manifest_sha256),
          identical(canonical$winner_id, csv$winner_id), all(csv$run_id == '001'),
          all(is.na(csv$p_left)), all(is.na(csv$confidence)))
"""
    process = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            code,
            str(envelope),
            *(
                str(companion(report, name))
                for name in (
                    "jobs.jsonl",
                    "operations.jsonl",
                    "results.jsonl",
                    "results_r.csv",
                )
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert process.returncode == 0, (process.stdout, process.stderr)


def test_unsupported_comparative_batch_preparation_is_offline(tmp_path: Path) -> None:
    service = Service(tmp_path / "service.sqlite")
    config = tmp_path / "config.json"
    baseline = study_config(MODELS[0])
    store = tmp_path / "store"
    for change in (
        {"allow_ties": True},
        {"execution": baseline["execution"] | {"explanations": True}},
        {"execution": baseline["execution"] | {"grouping": "grouped"}},
        {"execution": baseline["execution"] | {"tier": "flex"}},
        {"execution": baseline["execution"] | {"cache_policy": "auto"}},
        {"generation": {"max_output_tokens": CAP, "temperature": 0}},
        {"generation": {"max_output_tokens": CAP, "top_p": 1}},
        {"generation": {"max_output_tokens": CAP, "reasoning": {"effort": "unknown"}}},
        {"model": "gpt-6-luna-unknown"},
        {
            "endpoint": "chat.completions",
            "prompt": baseline["prompt"]
            | {"native_mechanism": "openai.chat.response_format"},
        },
        {
            "strict_capabilities": True,
            "prompt": {
                key: "auto" if key == "structured_output" else value
                for key, value in baseline["prompt"].items()
                if key != "native_mechanism"
            },
        },
    ):
        config.write_text(json.dumps(baseline | change), encoding="utf-8")
        cli(
            tmp_path,
            "batch",
            "prepare",
            "--config",
            str(config),
            "--run",
            "001",
            "--store",
            str(store),
            study=True,
            keyring=True,
            exit_code=2,
            error_category="unsupported_capability" if "model" in change else None,
            error_message="The OpenAI native comparative Batch seal supports "
            "gpt-6-luna and gpt-6.1-terra"
            if "model" in change
            else None,
        )
        assert not store.exists()
    assert service.events() == []


@pytest.mark.skipif(sys.platform != "linux", reason="Private Linux study approval")
def test_installed_comparative_budget_fails_before_credentials(tmp_path: Path) -> None:
    pytest.importorskip("secretstorage")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(study_config(MODELS[0])), encoding="utf-8")
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    selection = ("--run", "001", "--store", str(store))
    invoke = partial(cli, tmp_path, "batch", study=True, keyring=True)
    prepared = invoke("prepare", *selection, "--config", str(config))
    seal = prepared["source_manifest_sha256"]
    expiry = datetime(2500, 1, 1, tzinfo=UTC)
    approve = partial(
        invoke,
        "approve-openai-submit",
        *selection,
        *CONSENT,
        *approval(
            seal,
            members=13,
            input_bytes=1_000_000,
            tokens=CAP,
            selector="provider=openai",
            expires_at=expiry,
        ),
    )
    service = Service(tmp_path / "service.sqlite")
    packet = budget_packet(store, expiry, CAP)
    approve(*SPEND_LIMIT, exit_code=2, error_category="unsupported_capability")
    digest = issue_budget(service, packet)
    approve(exit_code=2, error_category="validation")

    issue_budget(service, packet | {"billable_input_token_bound": 1}, digest)
    approve(*SPEND_LIMIT, exit_code=2, error_category="validation")
    for changes in (
        {"schema_version": 2},
        {"model": MODELS[1]},
        {"store_identity_sha256": "f" * 64},
        {"manifest_sha256": "f" * 64},
        {"shard_id": "different_shard"},
        {"input_sha256": "f" * 64},
        {"member_count": 1},
        {"billable_input_token_bound": None},
        {"max_output_tokens_per_member": CAP - 1},
        {"pricing_basis": "live_list_price"},
        {"price_evidence_sha256": None},
        {"output_microusd_per_million_tokens": 0},
        {"files_retention_seconds": 2_591_999},
        {"expires_at": "2499-01-01T00:00:00Z"},
    ):
        issue_budget(service, packet | changes)
        approve(*SPEND_LIMIT, exit_code=2, error_category="validation")

    issue_budget(service, packet)
    spend_in_millionths = (
        packet["billable_input_token_bound"]
        * packet["input_microusd_per_million_tokens"]
        + 13 * CAP * packet["output_microusd_per_million_tokens"]
    )
    floor_limit, fraction = divmod(spend_in_millionths, 1_000_000)
    assert fraction > 0
    for cap in (floor_limit, packet["approved_spend_microusd"] + 1):
        approve(
            "--max-spend-microusd", str(cap), exit_code=2, error_category="validation"
        )
    assert service.events() == []

    approve("--max-spend-microusd", str(floor_limit + 1))
    before = service.events()
    sealed = (*selection, "--openai-keyring-seal", seal)
    service.set("reviewed_comparative_budget", None)
    invoke("submit", *sealed, exit_code=2, error_category="unsupported_capability")
    issue_budget(service, packet | {"price_evidence_sha256": "9" * 64})
    invoke("submit", *sealed, exit_code=2, error_category="validation")
    issue_budget(service, packet | {"approved_spend_microusd": floor_limit}, digest)
    invoke("submit", *sealed, exit_code=2, error_category="validation")
    approve(*SPEND_LIMIT, exit_code=2, error_category="validation")
    assert service.events() == before
    with ReadOnlyRepository(store) as repo:
        (operations,) = repo.connection.execute(
            "SELECT count(*) FROM batch_operations"
        ).fetchone()
        assert operations == 0


@pytest.mark.skipif(
    sys.platform != "linux", reason="Private Linux study receipt controls"
)
@pytest.mark.parametrize(
    "model,reasoning",
    [(MODELS[0], None), (MODELS[1], {"effort": "medium", "mode": "standard"})],
    ids=["luna-omitted", "terra-explicit-defaults"],
)
def test_installed_comparative_batch(
    tmp_path: Path,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
    model: str,
    reasoning: dict[str, str] | None,
) -> None:
    exercise_study(tmp_path, archived_previews[1], model, reasoning=reasoning)


def exercise_study(
    root: Path,
    archives: list[dict[str, Any]],
    model: str,
    *,
    reasoning: dict[str, str] | None = None,
) -> tuple[dict[str, Any], Path, dict[str, Any], list[dict[str, Any]]]:
    pytest.importorskip("secretstorage")
    data = study_config(model)
    if reasoning is not None:
        data["generation"]["reasoning"] = reasoning
    originals = records(CJ / "pairs_demo.jsonl")
    reversals = records(CJ / "pairs_reversal_demo.jsonl")
    repeat = originals[0] | {
        "pair_uid": "0001",
        "source_pair_uid": originals[0]["pair_uid"],
        "repetition_index": 1,
    }
    schedule = originals + reversals + [repeat]
    pairs = root / "pairs.jsonl"
    # Use the pairwiseLLM writer's field order and explicit schedule columns so
    # its importer can independently verify the sealed pair-source bytes.
    wire_schedule: list[dict[str, Any]] = []
    for pair in schedule:
        original = [pair["left_item_id"], pair["right_item_id"]]
        wire_schedule.append(
            {
                key: pair[key]
                for key in (
                    "schema_version",
                    "pair_id",
                    "pair_uid",
                    "left_item_id",
                    "right_item_id",
                    "trait_id",
                )
            }
            | {
                "original_order": original,
                "presented_order": pair.get("presented_order", original),
            }
            | {
                key: pair[key]
                for key in ("source_pair_uid", "reversal_group")
                if key in pair
            }
            | {
                "repetition_index": pair.get("repetition_index", 0),
                "is_reversal": pair.get("is_reversal", False),
            }
        )
    pairs.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in wire_schedule),
        encoding="utf-8",
    )
    data["pairs"]["path"] = str(pairs)
    config = root / "config.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    store = root / "store"
    store.mkdir(mode=0o700)
    selection = ("--run", "001", "--store", str(store))
    service = Service(root / "service.sqlite")
    plan = cli(root, "plan", "--config", str(config), study=True, keyring=True)
    assert (plan["logical_tasks"], plan["requests"]) == (27, 27)
    assert {row["trait_id"] for row in originals} == {
        row["trait_id"] for row in reversals
    }
    assert len({row["trait_id"] for row in originals}) == 13

    cli(
        root,
        "batch",
        "prepare",
        *selection,
        "--config",
        str(config),
        study=True,
        keyring=True,
    )
    crosswalk = cli(root, "batch", "crosswalk", *selection, study=True, keyring=True)
    assert crosswalk["presentation_version"] == 2
    links = crosswalk["rows"]
    assert [link["pair_uid"] for link in links] == [
        pair["pair_uid"] for pair in schedule
    ]
    for field in ("task_id", "request_uid", "attempt_id", "member_key"):
        assert len({link[field] for link in links}) == len(schedule)
    assert all(link["attempt_number"] == 1 for link in links)
    assert all(link["shard_id"] == links[0]["shard_id"] for link in links)
    for link, pair in zip(links, schedule, strict=True):
        original_order = [pair["left_item_id"], pair["right_item_id"]]
        assert link["original_order"] == original_order
        assert link["presented_order"] == pair.get("presented_order", original_order)
        for field in ("pair_id", "trait_id"):
            assert link[field] == pair[field]

    archived = {
        row["files"]["00.prompt.txt"]
        .split("Criterion ID: `", 1)[1]
        .split("`", 1)[0]: row["files"]
        for row in archives
        if (row["model"], row["scenario"], row["tier"]) == (model, "cj", "default")
    }
    assert len(archived) == 13
    with ReadOnlyRepository(store) as repo:
        identifier = repo.get_manifest("001").artifact
        run = repo.run_directory("001")
        artifact_store = ArtifactStore(run, create=False)
        manifest = json.loads(artifact_store.read(identifier))
        assert manifest["native_comparative"] is True
        assert identifier.sha256 == crosswalk["source_manifest_sha256"]
        assert manifest["execution"]["grouping"] == "independent"
        assert manifest["generation"]["settings"] == data["generation"]
        assert manifest["batch_member_count"] == len(schedule)
        (shard_row,) = repo.connection.execute(
            "SELECT record_json FROM batch_preparations"
        )
        shard = OpenAIBatchShardV1.model_validate_json(shard_row[0])
        upload = artifact_store.read(shard.input)

    prompts: list[str] = []
    for raw, link, pair in zip(upload.splitlines(), links, schedule, strict=True):
        row = json.loads(raw)
        prompt = row["body"]["input"][0]["content"][0]["text"]
        prompts.append(prompt)
        fixture = archived[link["trait_id"]]
        assert all(identifier not in prompt for identifier in link["original_order"])
        assert "Required JSON schema:" not in prompt
        stem = model.replace("-", "_").replace(".", "_")
        orientation = "reversed" if pair.get("is_reversal") else "original"
        sample = (
            (
                CJ
                / "rendered_samples"
                / (
                    f"{stem}__cj_13_independent_score_only__{link['trait_id']}__{orientation}.txt"
                )
            )
            .read_bytes()
            .decode("utf-8")
        )
        section = "\n## Essays\n"
        native_prefix, original_essays = fixture["00.prompt.txt"].split(section, 1)
        essay_text = sample.split(section, 1)[1]
        assert (
            native_prefix.split("\n## Output Format\n")[0]
            == (sample.split("\n## Output Format\n")[0])
        )
        assert prompt == native_prefix + section + essay_text
        if orientation == "original":
            assert essay_text == original_essays
        # The native archive contains original orientations. Apply the archived
        # V3 text reversal and the current cache-OFF field to the exact body.
        original_body = fixture["00.payload.json"].encode("utf-8")
        controls = b',"prompt_cache_options":{"mode":"explicit"}'
        if reasoning is not None:
            controls += (
                b',"reasoning":' + json.dumps(reasoning, separators=(",", ":")).encode()
            )
        expected_body = original_body.replace(
            json.dumps(fixture["00.prompt.txt"], ensure_ascii=False).encode("utf-8"),
            json.dumps(prompt, ensure_ascii=False).encode("utf-8"),
            1,
        ).replace(
            b',"store":false',
            controls + b',"store":false',
            1,
        )
        header = json.dumps(
            dict(custom_id=link["member_key"], method="POST", url="/v1/responses"),
            separators=(",", ":"),
        ).encode()
        assert raw == header[:-1] + b',"body":' + expected_body + b"}"
    assert len({bytes_digest(prompt.encode()) for prompt in prompts}) == 26
    assert prompts[0] == prompts[-1] and prompts[0] != prompts[len(originals)]

    seal = crosswalk["source_manifest_sha256"]
    expiry = datetime(2500, 1, 1, tzinfo=UTC)
    consent = approval(
        seal,
        members=len(schedule),
        input_bytes=len(upload),
        tokens=CAP,
        selector="provider=openai",
        expires_at=expiry,
    )
    sealed = (*selection, "--openai-keyring-seal", seal)
    collection_envelopes: list[dict[str, Any]] = []

    def invoke(
        operation: str,
        *args: str,
        exit_code: int = 0,
        cut: str = "",
        error_category: str | None = None,
    ) -> dict[str, Any]:
        envelope = cli(
            root,
            "batch",
            operation,
            *args,
            exit_code=exit_code,
            cut=cut,
            study=True,
            keyring=True,
            error_category=error_category,
            full_envelope=True,
        )
        if exit_code == 77:
            return {}
        assert envelope["command"] == f"batch {operation}"
        if exit_code in (0, 3):
            assert envelope["run_id"] == "001"
        if exit_code in (0, 3) and operation in (
            "submit",
            "status",
            "collect",
            "resume",
        ):
            assert envelope["artifacts"]["store"] == str(store)
            assert envelope["data"]["source_manifest_sha256"] == seal
            if exit_code == 3:
                assert envelope["status"] == "partial"
                assert envelope["error"]["category"] == "partial_completion"
                assert envelope["error"]["retryable"] is False
            else:
                assert envelope["status"] == "ok" and envelope["error"] is None
            if operation in ("collect", "resume"):
                collection_envelopes.append(envelope)
        return envelope["data"]

    for authorization in ((), CONSENT[:1], CONSENT[1:]):
        invoke(
            "approve-openai-submit",
            *selection,
            *consent,
            *authorization,
            exit_code=2,
            error_category="validation",
        )
    for bounds in (
        approval("0" * 64, selector="provider=openai"),
        approval(seal, selector="OPENAI_API_KEY", members=27, input_bytes=len(upload)),
        approval(seal, selector="provider=openai", members=26, input_bytes=len(upload)),
        approval(
            seal, selector="provider=openai", members=27, input_bytes=len(upload) - 1
        ),
        approval(
            seal,
            selector="provider=openai",
            members=27,
            input_bytes=len(upload),
            tokens=CAP - 1,
        ),
    ):
        invoke(
            "approve-openai-submit",
            *selection,
            *bounds,
            *CONSENT,
            exit_code=2,
            error_category="validation",
        )
    for operation, args, category in (
        ("submit", sealed, "validation"),
        ("submit", (*selection, "--openai-study-seal", seal), "validation"),
        ("status", (*sealed, "--refresh"), "validation"),
        ("collect", sealed, "validation"),
        ("collect", (*sealed, "--wait", "--wait-seconds", "1"), "validation"),
        ("resume", sealed, "validation"),
        ("cancel", selection, "unsupported_capability"),
    ):
        invoke(operation, *args, exit_code=2, error_category=category)
    assert service.events() == []
    assert invoke("status", *selection)["batch"]["accepted_jobs"] == 0
    service.set("keyring_case", "original")
    service.set("initial_status", "in_progress")
    service.configure(store, load_run_spec(config))
    malformed = (
        '{"winner_id":"essay_01","winner_id":"essay_02"}',
        '{"winner_id":"student_opaque_Z19"}',
        '{"winner_id":null,"tie":true}',
        '{"winner_id":"essay_01","explanation":"extra"}',
        '{"p_left":0.2,"p_right":0.8,"confidence":0.7}',
    )
    invalid_keys = {row["member_key"] for row in links[1:6]}
    flipped = links[len(originals) + 1]["member_key"]
    with service.connect() as db:
        db.executemany(
            "UPDATE outputs SET text=? WHERE member=?",
            zip(malformed, (row["member_key"] for row in links[1:6]), strict=True),
        )
        db.execute(
            "UPDATE outputs SET text=? WHERE member=?",
            ('{"winner_id":"essay_02"}', flipped),
        )

    digest = issue_budget(service, budget_packet(store, expiry, CAP))
    assert invoke(
        "approve-openai-submit", *selection, *consent, *CONSENT, *SPEND_LIMIT
    ) == {
        "approved": True,
    }
    assert all(method == "KEYRING" for method, _ in service.events())
    before = service.events()
    invoke("collect", *sealed, exit_code=2, error_category="validation")
    assert service.events() == before
    invoke("submit", *sealed, cut="expired", exit_code=2, error_category="validation")
    assert service.events() == before
    projected = reasoning is not None
    if projected:
        assert invoke("submit", *sealed)["batch"]["accepted_jobs"] == 1
    else:
        invoke("submit", *sealed, cut="create_receipt", exit_code=77)
    service.set("reviewed_comparative_budget", None)
    service.set("comparative_read_only", True)
    receipt_path = next(
        path
        for path in (run / "batch/operations").glob("*.json")
        if json.loads(path.read_bytes())["remote_id"] == "batch_1"
    )
    original_receipt = receipt_path.read_bytes()
    approval_path = run / "batch/openai-study-approval.json"
    original_approval = approval_path.read_bytes()
    grant = json.loads(original_approval)
    assert grant["limits"]["comparative_consent"] == "charges-and-30-day-files-v1"
    assert grant["limits"]["max_spend_microusd"] == 1_000_000
    assert grant["comparative_budget_sha256"] == digest
    assert invoke("status", *selection)["batch"]["accepted_jobs"] == int(projected)
    before = service.events()
    for operation, args, category in (
        ("approve-openai-submit", (*selection, *consent, *CONSENT), "validation"),
        ("submit", sealed, "validation"),
        ("cancel", sealed, "unsupported_capability"),
        (
            "resume",
            (*sealed, "--retry-task", links[0]["task_id"], "--retry-id", "retry"),
            "unsupported_capability",
        ),
        ("collect", selection, "validation"),
        ("collect", (*selection, "--openai-study-seal", seal), "validation"),
    ):
        invoke(operation, *args, exit_code=2, error_category=category)
    invoke(
        "collect",
        *selection,
        "--openai-keyring-seal",
        "0" * 64,
        exit_code=2,
        error_category="validation",
    )
    invoke("collect", *sealed, "--wait", cut="expired", exit_code=2)
    detached = receipt_path.with_suffix(".detached")
    receipt_path.rename(detached)
    try:
        invoke(
            "collect",
            *sealed,
            "--wait",
            "--wait-seconds",
            "1",
            exit_code=2,
            error_category="validation",
        )
        invoke("resume", *sealed, exit_code=2, error_category="validation")
    finally:
        detached.rename(receipt_path)
    upload_receipt = next(
        path for path in receipt_path.parent.glob("*.json") if path != receipt_path
    )
    receipt_path.write_bytes(upload_receipt.read_bytes())
    try:
        invoke("resume", *sealed, exit_code=1)
    finally:
        receipt_path.write_bytes(original_receipt)
    assert service.events() == before
    with Repository(store) as repo:
        operations = repo.connection.execute(
            "SELECT record_json FROM batch_operations ORDER BY rowid"
        ).fetchall()
        repo.connection.execute("UPDATE batches SET remote_id='batch_conflicting'")
    invoke("collect", *sealed, exit_code=1)
    with Repository(store) as repo:
        repo.connection.execute(
            "UPDATE batches SET remote_id=?", ("batch_1" if projected else None,)
        )
    assert service.events() == before
    assert invoke("status", *selection)["batch"]["accepted_jobs"] == int(projected)

    service.set("keyring_case", "new_key")
    invoke("resume", *sealed, exit_code=2, error_category="validation")
    assert ("KEYRING", "GetSecret") in service.events()[len(before) :]
    assert all(method == "KEYRING" for method, _ in service.events()[len(before) :])
    service.set("keyring_case", "original")
    before = service.events()

    pending = invoke("collect", *sealed, exit_code=3)
    assert pending["source_manifest_sha256"] == seal
    assert pending["batch"]["accepted_jobs"] == 1
    assert pending["batch"]["missing_members"] == len(links)
    assert pending["batch"]["recovery_required"]
    assert all(method == "KEYRING" for method, _ in service.events()[len(before) :])

    before = service.events()
    receipt_path.rename(detached)
    invoke("collect", *sealed, exit_code=2, error_category="validation")
    detached.rename(receipt_path)
    assert service.events() == before

    waiting = invoke(
        "collect",
        *sealed,
        "--wait",
        "--wait-seconds",
        "34",
        "--poll-interval-seconds",
        "31",
        exit_code=3,
    )
    assert waiting["batch"] == pending["batch"]
    assert [
        event for event in service.events()[len(before) :] if event[0] != "KEYRING"
    ] == [
        ("GET", "/v1/batches/batch_1"),
        ("SLEEP", "31.0"),
        ("GET", "/v1/batches/batch_1"),
        ("SLEEP", "3.0"),
    ]

    output, _ = service.file("file-output_1")
    unsupported = links[6]["member_key"]
    unknown = links[-1]["member_key"]
    nonstrict = links[-2]["member_key"]
    committed_format = json.loads(upload.splitlines()[0])["body"]["text"]["format"]
    contradictions = {
        links[7]["member_key"]: {"text": {"format": {"type": "text"}}},
        nonstrict: {"text": {"format": committed_format | {"strict": False}}},
        links[9]["member_key"]: {"incomplete_details": {"reason": "max_output_tokens"}},
    }
    rows = [json.loads(line) for line in output.splitlines()]
    for row in rows:
        body = row["response"]["body"]
        body.update(contradictions.get(row["custom_id"], {}))
        if row["custom_id"] == links[10]["member_key"]:
            body.update(
                text={"format": {"type": "json_schema"}}, incomplete_details=None
            )
        if row["custom_id"] == unsupported:
            body["output"] = [{"type": "function_call"}]
        if row["custom_id"] == unknown:
            body["usage"] = None
    output = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    service.file("file-output_1", body=output, declared=len(output))
    with service.connect() as db:
        db.execute("UPDATE jobs SET body=json_set(body,'$.status','completed')")

    assert invoke("status", *sealed, "--refresh")["batch"]["accepted_jobs"] == 1
    row_limited = invoke("collect", *sealed, "--max-result-rows", "1", exit_code=3)
    assert row_limited["batch"]["missing_members"] == len(links) - 1
    partial = cli(root, "results", "provenance", *selection)
    partial_path = companion(partial, "results.jsonl")
    partial_bytes = partial_path.read_bytes()
    assert [row["pair_uid"] for row in records(partial_path)] == [repeat["pair_uid"]]
    invoke("resume", *sealed, exit_code=3)
    invoke("resume", *sealed, cut="after_batch_member_observation", exit_code=77)
    member_receipt = run / "batch" / "members" / f"{nonstrict}.json"
    interrupted_receipt = member_receipt.read_bytes()
    assert not invoke("resume", *sealed)["batch"]["recovery_required"]
    assert member_receipt.read_bytes() == interrupted_receipt
    final = cli(root, "results", "provenance", *selection)
    results = records(companion(final, "results.jsonl"))
    members = records(companion(final, "members.jsonl"))
    by_attempt = {row["attempt_id"]: row for row in results}
    by_key = {row["preparation"]["member_key"]: row["evidence"] for row in members}
    assert (
        len(by_attempt) == len(by_key) == len(results) == len(members) == len(schedule)
    )
    rejected = {
        link["member_key"]: by_attempt[link["attempt_id"]]
        for link in links
        if link["member_key"] in contradictions
    }
    assert {
        key: (row["status"], row["winner_id"]) for key, row in rejected.items()
    } == dict.fromkeys(contradictions, ("invalid", None))
    for link in links:
        row = by_attempt[link["attempt_id"]]
        key = link["member_key"]
        for field in (
            "pair_uid",
            "pair_id",
            "trait_id",
            "task_id",
            "request_uid",
            "original_order",
            "presented_order",
        ):
            assert row[field] == link[field]
        assert (row["run_id"], row["endpoint"], row["model"], row["mode"]) == (
            "001",
            "responses",
            model,
            "batch_native",
        )
        assert row["manifest_sha256"] == seal
        assert all(
            row[field] is None
            for field in ("p_left", "p_right", "p_tie", "confidence", "explanation")
        )
        assert row["tie"] is False
        if key == unsupported:
            assert row["status"] == "errored" and row["winner_id"] is None
        elif key in contradictions:
            assert row["error_kind"] == "invalid_output"
        elif key in invalid_keys:
            assert row["status"] == "invalid" and row["winner_id"] is None
            raw = json.loads((run / row["raw_response_path"]).read_bytes())
            assert (
                raw["response"]["body"]["output"][0]["content"][0]["text"] in malformed
            )
        else:
            assert row["status"] == "complete"
            assert row["winner_id"] == link["presented_order"][int(key == flipped)]
        usage = by_key[key]["usage"]
        assert (
            usage["invocation_kind"] == "native_batch"
            and usage["sdk_version"] == "3.42.1"
        )
        assert usage["reported_model"] == "synthetic-reported-model"
        assert usage["remote_response_id"] == "resp_offline"
        assert usage["total_tokens"] == (None if key == unknown else 30)
    assert by_attempt[links[-1]["attempt_id"]]["repetition_index"] == 1
    assert by_attempt[links[len(originals)]["attempt_id"]]["is_reversal"] is True
    assert len({row["identity"]["observation_id"] for row in by_key.values()}) == len(
        schedule
    )
    assert sum(row["usage"]["total_tokens"] or 0 for row in by_key.values()) == 30 * (
        len(schedule) - 1
    )

    settled = invoke("collect", *sealed, "--wait", "--wait-seconds", "2")
    assert settled["source_manifest_sha256"] == seal
    assert settled["batch"]["accepted_jobs"] == 1
    assert settled["batch"]["missing_members"] == 0
    replay = cli(root, "results", "provenance", *selection)
    assert records(companion(replay, "results.jsonl")) == results
    assert records(companion(replay, "members.jsonl")) == members
    assert partial_path.read_bytes() == partial_bytes
    assert receipt_path.read_bytes() == original_receipt
    assert approval_path.read_bytes() == original_approval
    with ReadOnlyRepository(store) as repo:
        assert (
            repo.connection.execute(
                "SELECT record_json FROM batch_operations ORDER BY rowid"
            ).fetchall()
            == operations
        )
    traffic = service.events()
    assert [event for event in traffic if event[0] == "POST"] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
    ]
    assert all(
        path == "/v1/batches/batch_1"
        or path.startswith(("/v1/files/file-output_1", "/v1/files/file-error_1"))
        for method, path in traffic
        if method == "GET"
    )
    with service.connect() as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("batch_1",)]
        assert db.execute(
            "SELECT body FROM files WHERE purpose='batch'"
        ).fetchall() == [(upload,)]

    def verify_saved_cut(report: dict[str, Any]) -> Path:
        bundle_id = report["manifest"]["bundle_id"]
        reopened = cli(
            root, "results", "provenance", *selection, "--bundle-id", bundle_id
        )
        assert reopened["manifest"] == report["manifest"]
        (job,) = records(companion(reopened, "jobs.jsonl"))
        uploaded, created = records(companion(reopened, "operations.jsonl"))
        assert uploaded["receipt"] == json.loads(upload_receipt.read_bytes())
        assert created["receipt"] == json.loads(original_receipt)
        assert job["remote_id"] == created["receipt"]["remote_id"] == "batch_1"
        assert job["submission_id"] == created["intent"]["instance_id"]
        assert job["preparation"]["shard_id"] == created["intent"]["shard_id"]
        descriptor = cli(
            root, "batch", "crosswalk", *selection, "--file", "--bundle-id", bundle_id
        )
        path = run / descriptor["file"]["relative_path"]
        assert descriptor["audit"]["bundle_id"] == bundle_id
        assert descriptor["audit"]["cut"] == report["manifest"]["cut"]
        assert descriptor["audit"]["manifest_sha256"] == bytes_digest(
            Path(report["manifest_path"]).read_bytes()
        )
        assert descriptor["source_manifest_sha256"] == seal
        assert descriptor["row_count"] == len(links)
        assert bytes_digest(path.read_bytes()) == descriptor["file"]["sha256"]
        assert records(path) == links
        return path

    verify_saved_cut(partial)
    final_crosswalk = verify_saved_cut(final)
    controls = companion(final, "controls.jsonl").read_bytes()
    for private in (
        grant["nonce"],
        grant["key_mac"],
        grant["item"]["path"],
        grant["comparative_budget_sha256"],
    ):
        assert private.encode() not in controls
    assert (root / "sdk.log").is_file()
    for path in root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            for secret in (b"synthetic-batch-key", b"synthetic-replacement-key"):
                assert secret not in data
                assert bytes_digest(secret).encode() not in data
    return final, final_crosswalk, partial, collection_envelopes


@pytest.mark.r_interop
@pytest.mark.skipif(
    sys.platform != "linux", reason="Private Linux study receipt controls"
)
def test_r_consumes_native_comparative_batch(
    tmp_path: Path, archived_previews: tuple[dict[str, Any], list[dict[str, Any]]]
) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    report, crosswalk, partial, envelopes = exercise_study(
        tmp_path, archived_previews[1], MODELS[0]
    )
    controls = tmp_path / "collection-envelopes.json"
    controls.write_text(json.dumps(envelopes), encoding="utf-8")
    code = """
args <- commandArgs(TRUE)
links <- jsonlite::stream_in(file(args[1]), verbose = FALSE)
canonical <- jsonlite::stream_in(file(args[2]), verbose = FALSE)
csv <- read.csv(args[3], colClasses = "character", na.strings = "NA",
                check.names = FALSE)
read_records <- function(path) lapply(readLines(path), jsonlite::fromJSON,
                                      simplifyVector = FALSE)
members <- read_records(args[4])
partial_members <- read_records(args[5])
partial_results <- read_records(args[6])
envelopes <- jsonlite::fromJSON(args[7], simplifyVector = FALSE)
seal <- canonical$manifest_sha256[[1L]]
stopifnot(identical(vapply(envelopes, `[[`, "", "command"),
                   c(rep("batch collect", 3), rep("batch resume", 2), "batch collect")),
          identical(vapply(envelopes, `[[`, "", "status"), c(rep("partial", 4), "ok", "ok")),
          all(vapply(envelopes, function(e) {
            identical(e$run_id, "001") && identical(e$artifacts$store, args[8]) &&
              identical(e$data$source_manifest_sha256, seal) && e$data$batch$accepted_jobs == 1L &&
              if (e$status == "partial") e$error$category == "partial_completion" else is.null(e$error)
          }, logical(1L))))
member_keys <- function(rows) vapply(rows, function(row) row$preparation$member_key, "")
member_idx <- match(links$member_key, member_keys(members))
partial_idx <- match(links$member_key, member_keys(partial_members))
seen <- !vapply(partial_members[partial_idx], function(row) is.null(row$evidence), logical(1L))
stopifnot(length(members) == 27, length(partial_members) == 27,
          !anyNA(member_idx), !anyNA(partial_idx),
          identical(links$attempt_id, vapply(members[member_idx], function(row) row$preparation$attempt_id, "")),
          identical(links$pair_uid[seen], "0001"), length(partial_results) == 1,
          identical(links$attempt_id[seen], partial_results[[1L]]$attempt_id),
          identical(partial_members[[partial_idx[seen]]]$evidence,
                    members[[member_idx[seen]]]$evidence))
idx <- match(links$attempt_id, canonical$attempt_id)
csv_idx <- match(links$attempt_id, csv$attempt_id)
stopifnot(nrow(links) == 27, nrow(canonical) == 27, nrow(csv) == 27,
          !anyNA(idx), !anyNA(csv_idx),
          all(csv$run_id == "001"), "0001" %in% csv$pair_uid,
          identical(links$pair_uid, canonical$pair_uid[idx]),
          identical(links$pair_uid, csv$pair_uid[csv_idx]),
          identical(links$task_id, canonical$task_id[idx]),
          identical(links$request_uid, canonical$request_uid[idx]),
          identical(links$original_order, canonical$original_order[idx]),
          identical(links$presented_order, canonical$presented_order[idx]),
          identical(csv$ID1[csv_idx], vapply(links$presented_order, `[[`, "", 1)),
          identical(csv$ID2[csv_idx], vapply(links$presented_order, `[[`, "", 2)),
          identical(csv$winner_id[csv_idx], canonical$winner_id[idx]),
          all(is.na(csv$p_left)), all(is.na(csv$p_right)),
          all(is.na(csv$p_first)), all(is.na(csv$p_second)), all(is.na(csv$confidence)),
          sum(canonical$status == "invalid") == 8,
          all(is.na(csv$result[csv$status == "invalid"])),
          all(is.na(csv$winner_pos[csv$status == "invalid"])),
          sum(canonical$status == "errored") == 1)
"""
    process = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            code,
            str(crosswalk),
            str(companion(report, "results.jsonl")),
            str(companion(report, "results_r.csv")),
            str(companion(report, "members.jsonl")),
            str(companion(partial, "members.jsonl")),
            str(companion(partial, "results.jsonl")),
            str(controls),
            str(tmp_path / "store"),
        ],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert process.returncode == 0, (process.stdout, process.stderr)
