# Run this after scoring the rubric example. The CLI verifies and delivers
# results in one invocation, so R never opens private backend files.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, requireNamespace("jsonlite", quietly = TRUE))
cli <- args[[1L]]
store <- args[[2L]]
run <- args[[3L]]

call_backend <- function(...) {
  arguments <- c(..., "--run", run, "--store", store, "--json")
  output <- system2(cli, shQuote(arguments), stdout = TRUE, stderr = FALSE)
  stopifnot(is.null(attr(output, "status")), length(output) == 1L)
  parsed <- jsonlite::fromJSON(output, simplifyVector = FALSE)
  stopifnot(identical(parsed[["status"]], "ok"), is.null(parsed[["error"]]))
  parsed[["data"]]
}

reference <- call_backend("runs", "status")[["saved_run"]]
stopifnot(identical(reference[["run_id"]], run))
cut <- call_backend("results", "publish-decisions", "--snapshot")
digest <- cut[["handoff_sha256"]]

read_rows <- function(kind) {
  delivery <- call_backend(
    "results", "read-decisions", "--handoff-sha256", digest, "--kind", kind
  )
  stopifnot(
    identical(delivery[["handoff_sha256"]], digest),
    identical(delivery[["coverage"]], cut[["coverage"]])
  )
  connection <- textConnection(delivery[["jsonl"]])
  on.exit(close(connection))
  lines <- readLines(connection)
  lapply(lines[nzchar(lines)], jsonlite::fromJSON, simplifyVector = FALSE)
}

results <- read_rows("results")
physical <- read_rows("physical")
stopifnot(
  length(results) == 4L, length(physical) == 2L,
  identical(cut[["coverage"]][["admitted_assessments"]], 4L),
  all(vapply(results, function(row) row[["status"]] == "complete", logical(1L))),
  length(unique(vapply(physical, function(row) {
    row[["identity"]][["attempt_id"]]
  }, character(1L)))) == length(physical)
)
cat("Verified four assessments and two distinct physical requests.\n")
