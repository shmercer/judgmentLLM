stopifnot(requireNamespace("jsonlite", quietly = TRUE),
          is.na(Sys.getenv("GOOGLE_API_KEY", unset = NA_character_)))
args <- commandArgs(trailingOnly = TRUE)
seal <- args[[3]]
digest <- args[[4]]
reply <- system2(args[[1]], shQuote(c("results", "open-decisions", "--run", "001",
  "--store", args[[2]], "--handoff-sha256", digest, "--json")), stdout = TRUE)
stopifnot(is.null(attr(reply, "status")))
control <- jsonlite::fromJSON(reply, simplifyVector = FALSE)
stopifnot(control$run_id == "001", control$data$handoff_version == 2L,
          control$data$handoff_sha256 == digest)
path <- control$artifacts$handoff
run_dir <- dirname(dirname(dirname(path)))
receipt <- jsonlite::fromJSON(path, simplifyVector = FALSE)
bundle <- jsonlite::fromJSON(file.path(run_dir, receipt$provenance_manifest$relative_path),
                             simplifyVector = FALSE)
stopifnot(receipt$source_manifest_sha256 == seal, bundle$source_manifest_sha256 == seal,
          receipt$result_rows == 3L, receipt$usage_high_water_mark == 3L,
          bundle$provenance_manifest_version == 5L, bundle$physical_row_version == 4L,
          bundle$question_row_version == 1L)

read_rows <- function(descriptor) {
  lapply(readLines(file.path(run_dir, descriptor$relative_path), encoding = "UTF-8"),
         jsonlite::fromJSON, simplifyVector = FALSE)
}
files <- setNames(lapply(bundle$files, function(entry) entry$artifact),
                  vapply(bundle$files, function(entry) entry$name, character(1)))
occurrences <- read_rows(files[["occurrences.jsonl"]])
physical <- read_rows(files[["physical.jsonl"]])
results <- read_rows(receipt$results)
stopifnot(length(occurrences) == 4L, length(physical) == 4L, length(results) == 3L)
by_task <- setNames(results, vapply(results, function(row) row$task_id, character(1)))
by_attempt <- setNames(physical,
    vapply(physical, function(row) row$identity$attempt_id, character(1)))
tokens <- 0
for (i in seq_along(occurrences)) {
  occurrence <- occurrences[[i]]
  call <- by_attempt[[occurrence$identity$attempt_id]]
  result <- by_task[[occurrence$task_id]]
  pair <- occurrence$pair
  presented <- if (i %% 2L == 1L) list("002", "001") else list("001", "002")
  stopifnot(identical(pair$presented_order, presented),
            identical(pair$repetition_index, (i - 1L) %/% 2L),
            identical(call$identity, occurrence$identity),
            !is.null(call$reservation))
  usage <- call$selected_usage
  if (i == 1L) {
    stopifnot(is.null(result), is.null(usage), call$invocation_evidence == "unknown")
    next
  }
  stopifnot(result$run_id == "001", result$mode == "bulk_live",
            result$request_uid == call$identity$request_uid,
            result$attempt_id == call$identity$attempt_id,
            identical(result[names(pair)], pair),
            identical(result$original_order, list("001", "002")),
            is.null(result$input_tokens), is.null(result$output_tokens),
            usage$submission_id == call$identity$submission_id,
            usage$input_tokens == 120L, usage$output_tokens == 0L)
  tokens <- tokens + usage$input_tokens
  if (i == 4L) {
    stopifnot(result$status == "invalid", result$error_kind == "invalid_output",
              is.null(result$winner_id), is.null(result$p_left), is.null(result$p_right),
              is.null(result$confidence))
    next
  }
  probabilities <- c(0.5000004, 0.4999996)
  if (presented[[1]] == "002") probabilities <- rev(probabilities)
  stopifnot(result$status == "complete", result$winner_id == presented[[2]],
            identical(c(result$p_left, result$p_right), probabilities),
            result$confidence == 0.5000001)
}
stopifnot(tokens == 360L)
cat("Independent Gemini Choice interoperability passed\n")
