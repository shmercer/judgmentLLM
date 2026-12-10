"""Exercise ordinary Haiku against the existing independent synthetic ledger."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx2
import pytest
from test_anthropic_haiku_keyring import ITEM, KEY, TRAIT, haiku_case
from test_anthropic_study_batch_cli import BATCH, HAIKU, cli, store_bytes
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import archived_previews as archived_previews

from judgmentllm import export_batch_provenance, resume_batch, submit_batch
from judgmentllm.batch_models import AnthropicBatchCreateReceiptV1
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

    ordinary(tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", code=3)
    resumed = ordinary(tmp_path, "batch", "resume", *scope, "--max-result-rows", "1")
    assert resumed["run_status"] == "completed"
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


def test_ordinary_haiku_never_sends_again_after_lost_create_ack(tmp_path: Path) -> None:
    service, sealed, _, run, _ = haiku_case(tmp_path)
    scope = sealed[:-2]
    ordinary(tmp_path, "batch", "submit", *scope, fault="lost_ack", code=3)
    for verb in ("submit", "resume", "collect"):
        response = cli(tmp_path, "batch", verb, *scope, mode="closed", code=3)
        assert response["data"]["batch"]["unresolved_operations"] == 1
    assert service.events() == [("POST", BATCH)]
    assert not list((run / "batch/operations").glob("*.json"))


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
    _, sealed, _, _, _ = haiku_case(tmp_path)
    scope = sealed[:-2]
    receipt = ordinary(tmp_path, "batch", "submit", *scope)["data"]["create_receipt"]
    ordinary(tmp_path, "batch", "collect", *scope, "--wait")
    report = cli(tmp_path, "results", "provenance", *scope, mode="closed")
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
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
