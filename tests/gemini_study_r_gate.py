"""Read a Gemini study audit with R and jsonlite."""

import shutil
import subprocess
from pathlib import Path

from judgmentllm.execution.batch_exports import BatchAuditReportV5
from judgmentllm.native_batch import export_batch_rubric_schedule
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes


def check_r_study_audit(audit: BatchAuditReportV5) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None
    run = Path(audit.manifest_path).parents[2]
    files = {file.name: file.artifact.relative_path for file in audit.manifest.files}
    arguments: list[str] = []
    for name in ("results.jsonl", "results_r.csv", "members.jsonl", "jobs.jsonl"):
        location = files[name]
        assert location is not None
        arguments.append(str(run / location))
    code = """
    args <- commandArgs(TRUE)
    records <- function(path) lapply(readLines(path, encoding = "UTF-8"),
      jsonlite::fromJSON, simplifyVector = FALSE)
    rows <- records(args[[1L]])
    view <- read.csv(args[[2L]], colClasses = "character", na.strings = "NA")
    members <- records(args[[3L]])
    jobs <- records(args[[4L]])
    as_str <- function(field) vapply(rows, function(row) row[[field]], character(1))
    stopifnot(length(rows) == nrow(view),
      identical(view$task_id, as_str("task_id")),
      identical(view$attempt_id, as_str("attempt_id")),
      identical(view$request_uid, as_str("request_uid")),
      length(unique(vapply(jobs, function(job) job$remote_id, character(1)))) == length(jobs))
    evidence <- lapply(members, function(member) member$evidence)
    attempt <- vapply(evidence, function(item) item$identity$attempt_id, character(1))
    request <- vapply(evidence, function(item) item$identity$request_uid, character(1))
    lineage <- match(view$attempt_id, attempt)
    stopifnot(!anyNA(lineage), identical(view$request_uid, request[lineage]),
      !anyDuplicated(attempt), anyDuplicated(request) > 0L)
    tokens <- vapply(evidence, function(item) {
      input <- item$usage$input_tokens
      if (is.null(input)) NA_real_ else as.numeric(input)
    }, numeric(1))
    stopifnot(sum(tokens, na.rm = TRUE) > 0, anyNA(tokens))
    if ("category_label" %in% names(view)) stopifnot("001" %in% view$category_label)
    """
    result = subprocess.run(
        [rscript, "--vanilla", "-e", code, *arguments],
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def check_gemini_study_schedule(audit: BatchAuditReportV5, destination: Path) -> None:
    store = audit.artifacts["store"]
    assert store is not None
    destination.mkdir()
    schedule = export_batch_rubric_schedule(
        audit.run_id,
        store=store,
        destination=destination,
        source_manifest_sha256=audit.manifest.cut.source_manifest_sha256,
        bundle_id=audit.manifest.bundle_id,
        audit_manifest_sha256=bytes_digest(canonical_bytes(audit.manifest)),
        include_retries=True,
        require_settled=True,
    )
    assert schedule.row_count == 6
