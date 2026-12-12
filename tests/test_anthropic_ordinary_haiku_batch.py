"""Exercise ordinary Haiku against the existing independent synthetic ledger."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx2
import pytest
from test_anthropic_haiku_keyring import ITEM, KEY, TRAIT, haiku_case
from test_anthropic_study_batch_cli import (
    BATCH,
    HAIKU,
    assert_collection_session_mismatch,
    cli,
    read_create_proof,
    store_bytes,
)
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import archived_previews as archived_previews

from judgmentllm import (
    export_batch_provenance,
    get_batch_create_proof,
    get_batch_status,
    resume_batch,
    submit_batch,
)
from judgmentllm.batch_models import AnthropicBatchCreateReceiptV1
from judgmentllm.execution import anthropic_batch
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.repository import ReadOnlyRepository
from scripts.anthropic_batch_fixture import installed


def ordinary(root: Path, *args: str, **kwargs: Any) -> dict[str, Any]:
    return cli(root, *args, mode="ordinary", **kwargs)


def test_ordinary_haiku_recovers_original_receipt_and_collects(
    tmp_path: Path, archived_previews: tuple[dict[str, Any], list[dict[str, Any]]]
) -> None:
    service, sealed, _, run, _ = haiku_case(tmp_path)
    scope = sealed[:-2]
    ordinary(tmp_path, "batch", "status", *scope)
    ordinary(tmp_path, "batch", "cancel", *scope, code=2)
    ordinary(tmp_path, "batch", "resume", *scope, "--use-frozen-snapshot", code=2)
    ordinary(tmp_path, "batch", "submit", *scope, "--max-io-steps", "1", code=2)
    assert service.events() == []
    ordinary(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_batch_operation_receipt",
        code=77,
    )
    (receipt_path,) = (run / "batch/operations").glob("*.json")
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    assert (
        ordinary(tmp_path, "batch", "status", *scope)["data"]["batch"]["accepted_jobs"]
        == 0
    )
    proof = read_create_proof(tmp_path, scope, sealed[-1])
    assert proof["state"] == "accepted"
    assert proof["acceptance"]["create_receipt"] == receipt
    commitment = proof["create_proof_sha256"]
    # Repeat submit in a fresh process without any configured key.
    recovered = cli(tmp_path, "batch", "submit", *scope, mode="closed")["data"]
    assert recovered["create_receipt"] == receipt
    assert recovered["batch"]["accepted_jobs"] == 1
    body = service.body()
    (request,) = json.loads(body)["requests"]
    (original,) = [
        row["files"]["00.payload.json"]
        for row in archived_previews[1]
        if (row["model"], row["scenario"], row["tier"])
        == (HAIKU, "independent_scores", "standard_only")
        and f"Trait ID: `{TRAIT}`" in row["files"]["00.prompt.txt"]
    ]
    assert body == (
        b'{"requests":[{"custom_id":'
        + json.dumps(request["custom_id"]).encode()
        + b',"params":'
        + original.encode()
        + b"}]}"
    )

    before = store_bytes(tmp_path)
    cli(
        tmp_path,
        "batch",
        "status",
        *scope,
        "--refresh",
        mode="ordinary-replaced",
        code=2,
    )
    assert store_bytes(tmp_path) == before
    assert service.events() == [("POST", BATCH)]

    for action in ("collect", "resume"):
        assert_collection_session_mismatch(
            tmp_path, scope, action, commitment, "drift_create_proof_job"
        )
    assert service.events() == [("POST", BATCH)]
    partial = ordinary(
        tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", code=3
    )
    assert "create_proof_sha256" not in partial["data"]
    expected = ("--expected-create-proof-sha256", commitment)
    resumed = ordinary(
        tmp_path, "batch", "resume", *scope, *expected, "--max-result-rows", "1"
    )
    assert resumed["run_status"] == "completed"
    assert resumed["data"]["create_proof_sha256"] == commitment
    assert read_create_proof(tmp_path, scope, sealed[-1], *expected) == proof
    assert receipt_path.read_bytes() == receipt_bytes
    job_path = f"{BATCH}/{receipt['remote_id']}"
    assert [path for method, path in service.events() if method == "POST"] == [BATCH]
    reads = [path for method, path in service.events() if method == "GET"]
    assert set(reads) == {job_path, job_path + "/results"}
    assert reads.count(job_path + "/results") == 2
    assert not (run / "batch/anthropic-study-approval.json").exists()

    report = cli(tmp_path, "results", "provenance", *scope, mode="closed")
    audit = json.loads(Path(report["data"]["manifest_path"]).read_bytes())
    files = {
        row["name"]: run / row["artifact"]["relative_path"] for row in audit["files"]
    }
    result = json.loads(files["results.jsonl"].read_bytes())
    member = json.loads(files["members.jsonl"].read_bytes())
    assert (
        result["run_id"],
        result["item_id"],
        result["trait_id"],
        result["category_label"],
    ) == ("001", ITEM, TRAIT, "2")
    assert member["preparation"]["member_key"] == request["custom_id"]
    usage = member["evidence"]["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (
        7,
        3,
        None,
    )
    assert b"key_mac" not in files["controls.jsonl"].read_bytes()
    for raw in store_bytes(tmp_path).values():
        assert KEY not in raw and hashlib.sha256(KEY).hexdigest().encode() not in raw


def test_ordinary_haiku_precommit_interruption_can_submit(tmp_path: Path) -> None:
    service, sealed, _, _, _ = haiku_case(tmp_path)
    scope = sealed[:-2]
    ordinary(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="before_ordinary_create_commit",
        code=77,
    )
    assert service.events() == []
    pending = get_batch_status("001", store=tmp_path / "store")
    assert pending.batch.accepted_jobs == pending.batch.unresolved_operations == 0
    submitted = ordinary(tmp_path, "batch", "submit", *scope)
    assert submitted["data"]["create_receipt"]["outcome"] == "accepted"
    assert service.events() == [("POST", BATCH)]


@pytest.mark.parametrize(
    ("fault", "code", "posts"), [("after_batch_intent", 77, 0), ("lost_ack", 3, 1)]
)
def test_ordinary_haiku_never_sends_again_after_create_commit(
    tmp_path: Path, fault: str, code: int, posts: int
) -> None:
    service, sealed, _, run, _ = haiku_case(tmp_path)
    scope = sealed[:-2]
    ordinary(tmp_path, "batch", "submit", *scope, fault=fault, code=code)
    if fault == "lost_ack":
        proof = read_create_proof(tmp_path, scope, sealed[-1])
        assert proof["state"] == "unresolved" and proof["acceptance"] is None
    for verb in ("submit", "resume", "collect"):
        response = cli(tmp_path, "batch", verb, *scope, mode="closed", code=3)
        assert response["data"]["batch"]["unresolved_operations"] == 1
    assert service.events() == [("POST", BATCH)] * posts
    assert not list((run / "batch/operations").glob("*.json"))


def test_ordinary_haiku_recovery_requires_the_committed_acknowledgment(
    tmp_path: Path,
) -> None:
    service, sealed, _, run, _ = haiku_case(tmp_path)
    scope = sealed[:-2]
    ordinary(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_batch_operation_receipt",
        code=77,
    )
    (receipt,) = (run / "batch/operations").glob("*.json")
    proof_path = run / "batch/anthropic-ordinary-haiku-create.json"
    assert (
        json.loads(proof_path.read_bytes())["receipt_sha256"]
        == hashlib.sha256(receipt.read_bytes()).hexdigest()
    )
    read_reference = anthropic_batch.read_reference
    store = tmp_path / "store"

    for missing in (True, False):

        def read_binding(*args: Any, missing: bool = missing, **kwargs: Any) -> Any:
            proof = read_reference(*args, **kwargs)
            if args[2] == "batch/anthropic-ordinary-haiku-create.json":
                assert proof is not None
                return (
                    None
                    if missing
                    else proof.model_copy(update={"intent_sha256": "0" * 64})
                )
            return proof

        with (
            patch.object(anthropic_batch, "read_reference", side_effect=read_binding),
            patch.object(anthropic_batch, "_resolve_credentials") as resolver,
        ):
            for control in (submit_batch, resume_batch):
                with pytest.raises(LifecycleError, match="durable run integrity"):
                    control("001", store=store)
            resolver.assert_not_called()
        assert get_batch_status("001", store=store).batch.accepted_jobs == 0
    assert service.events() == [("POST", BATCH)]


def test_ordinary_haiku_recovers_committed_receipt_before_publication(
    tmp_path: Path,
) -> None:
    service, sealed, _, run, _ = haiku_case(tmp_path)
    scope = sealed[:-2]
    ordinary(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_ordinary_create_binding",
        code=77,
    )
    store = tmp_path / "store"
    assert get_batch_status("001", store=store).batch.accepted_jobs == 0
    assert not list((run / "batch/operations").glob("*.json"))
    assert service.events() == [("POST", BATCH)]
    binding = json.loads(
        (run / "batch/anthropic-ordinary-haiku-create.json").read_bytes()
    )
    with ReadOnlyRepository(store) as repository:
        artifact = repository.get_artifact("001", binding["receipt_sha256"])
        retained = ArtifactStore(run, create=False).read(artifact)

    # A committed acknowledgment can supply proof before publication or projection.
    before = store_bytes(tmp_path)
    seal = hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest()
    proof = get_batch_create_proof("001", store=store, manifest_sha256=seal)
    assert proof.state == "accepted" and proof.acceptance is not None
    assert proof.acceptance.create_receipt.model_dump(mode="json") == json.loads(
        retained
    )
    assert proof.create_proof_sha256 == proof.acceptance.sha256
    assert store_bytes(tmp_path) == before

    recovered = cli(tmp_path, "batch", "submit", *scope, mode="closed")["data"]
    assert recovered["create_receipt"] == json.loads(retained)
    assert recovered["batch"]["accepted_jobs"] == 1
    (published,) = (run / "batch/operations").glob("*.json")
    assert published.read_bytes() == retained
    assert service.events() == [("POST", BATCH)]


def test_ordinary_haiku_python_submit_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _, _, run, _ = haiku_case(tmp_path, capture="minimal")

    def transport(*, retries: int, trust_env: bool) -> httpx2.MockTransport:
        assert retries == 0 and not trust_env
        return httpx2.MockTransport(service.request)

    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY.decode())
    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", transport)
    with installed(service, admit_legacy=False):
        submitted = submit_batch("001", store=tmp_path / "store")
        assert isinstance(submitted.create_receipt, AnthropicBatchCreateReceiptV1)
        recovered = resume_batch("001", store=tmp_path / "store")
        assert recovered.outcome == "ok" and recovered.run_status == "completed"
    assert [path for method, path in service.events() if method == "POST"] == [BATCH]
    report = export_batch_provenance("001", store=tmp_path / "store")
    (results,) = [
        entry for entry in report.manifest.files if entry.name == "results.jsonl"
    ]
    relative_path = results.artifact.relative_path
    assert relative_path is not None
    row = json.loads((run / relative_path).read_bytes())
    assert row["raw_response_path"] is None


@pytest.mark.r_interop
def test_ordinary_haiku_original_exports_in_r(tmp_path: Path) -> None:
    service, sealed, _, _, _ = haiku_case(tmp_path)
    scope = sealed[:-2]
    receipt = ordinary(tmp_path, "batch", "submit", *scope)["data"]["create_receipt"]
    proof = read_create_proof(tmp_path, scope, sealed[-1])
    options = (
        "--expected-create-proof-sha256",
        proof["create_proof_sha256"],
        "--publish-settled-cut",
        "--wait",
        "--max-result-rows",
        "1",
    )
    partial = ordinary(tmp_path, "batch", "collect", *scope, *options, code=3)
    assert "settled_cut" not in partial["data"]
    historical = cli(tmp_path, "results", "provenance", *scope, mode="closed")["data"]
    settled = ordinary(tmp_path, "batch", "collect", *scope, *options)["data"][
        "settled_cut"
    ]
    assert settled["create_proof_sha256"] == proof["create_proof_sha256"]
    assert (
        settled["source_manifest_sha256"],
        settled["provider"],
        settled["model"],
    ) == (sealed[-1], "anthropic", HAIKU)
    named = (
        "--bundle-id",
        settled["bundle_id"],
        "--settled-audit-sha256",
        settled["audit_manifest_sha256"],
    )
    before, traffic = store_bytes(tmp_path), service.events()
    report = cli(tmp_path, "results", "provenance", *scope, *named, mode="closed")
    assert report["data"]["settled_cut"] == settled
    assert (
        hashlib.sha256(Path(report["data"]["manifest_path"]).read_bytes()).hexdigest()
        == named[-1]
    )
    cli(
        tmp_path,
        "results",
        "provenance",
        *scope,
        "--bundle-id",
        historical["manifest"]["bundle_id"],
        "--settled-audit-sha256",
        hashlib.sha256(Path(historical["manifest_path"]).read_bytes()).hexdigest(),
        mode="closed",
        code=1,
    )
    assert store_bytes(tmp_path) == before and service.events() == traffic
    copied = tmp_path / "copied-store"
    shutil.copytree(tmp_path / "store", copied)
    cli(
        tmp_path,
        "results",
        "provenance",
        "--run",
        "001",
        "--store",
        str(copied),
        *named,
        mode="closed",
        code=1,
    )
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    process = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
args <- commandArgs(trailingOnly=TRUE)
bundle <- jsonlite::fromJSON(args[[1]], simplifyVector=FALSE)
artifact <- function(name) {
  entry <- Filter(function(x) identical(x$name, name), bundle$files)
  stopifnot(length(entry) == 1L)
  file.path(dirname(dirname(dirname(args[[1]]))), entry[[1]]$artifact$relative_path)
}
read_row <- function(name) {
  rows <- readLines(artifact(name), warn=FALSE, encoding="UTF-8")
  stopifnot(length(rows) == 1L)
  jsonlite::fromJSON(rows[[1]], simplifyVector=FALSE)
}
row <- read_row("results.jsonl")
audit <- read.csv(artifact("results_r.csv"), colClasses="character", na.strings="NA")
member <- read_row("members.jsonl")
operation <- read_row("operations.jsonl")
usage <- member$evidence$usage
cut <- jsonlite::fromJSON(args[[5]])
stopifnot(identical(cut$bundle_id, bundle$bundle_id),
  identical(cut$source_manifest_sha256, bundle$cut$source_manifest_sha256),
  identical(cut$model, row$model))
stopifnot(nrow(audit) == 1L, identical(row$run_id, "001"),
  identical(audit$run_id, row$run_id), identical(audit$item_id, args[[3]]),
  identical(row$item_id, audit$item_id), identical(row$trait_id, args[[4]]),
  identical(audit$attempt_id, row$attempt_id),
  identical(row$attempt_id, member$preparation$attempt_id),
  operation$intent$sequence == 1L,
  row$status == "complete", row$category_label == "2", is.null(row$probabilities),
  is.null(row$expected_value), all(vapply(row$resolved_levels, function(x)
    !is.null(x$numeric_value), logical(1L))), row$provider == "anthropic",
  row$model == "claude-haiku-5-5", usage$invocation_kind == "native_batch",
  usage$input_tokens == 7L, usage$output_tokens == 3L, is.null(usage$total_tokens),
  is.null(usage$reported_cost), operation$receipt$remote_id == args[[2]])
""",
            report["data"]["manifest_path"],
            receipt["remote_id"],
            ITEM,
            TRAIT,
            json.dumps(settled),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
