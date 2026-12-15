stopifnot(requireNamespace("jsonlite", quietly = TRUE),
          is.na(Sys.getenv("TYPESAFE_API_KEY", unset = NA_character_)))
args <- commandArgs(trailingOnly = TRUE)
grouped <- args[[5]] == "auto"
mode <- args[[6]]
physical_count <- if (grouped) 4L else 12L
reply <- system2(args[[1]], shQuote(c("results", "open-decisions", "--run", "001",
  "--store", file.path(args[[2]], "store"), "--handoff-sha256", args[[4]], "--json")),
  stdout = TRUE)
stopifnot(is.null(attr(reply, "status")))
control <- jsonlite::fromJSON(reply, simplifyVector = FALSE)
stopifnot(control$run_id == "001", control$data$handoff_version == 2L,
          control$data$handoff_sha256 == args[[4]])
path <- control$artifacts$handoff
run_dir <- dirname(dirname(dirname(path)))
receipt <- jsonlite::fromJSON(path, simplifyVector = FALSE)
bundle <- jsonlite::fromJSON(file.path(run_dir, receipt$provenance_manifest$relative_path),
                           simplifyVector = FALSE)
stopifnot(receipt$source_manifest_sha256 == args[[3]],
          bundle$source_manifest_sha256 == args[[3]],
          receipt$usage_high_water_mark == physical_count,
          bundle$provenance_manifest_version == 5L,
          bundle$physical_row_version == 3L, bundle$question_row_version == 1L)
for (name in c("run_id", "bundle_id", "result_high_water_mark",
               "usage_high_water_mark", "event_high_water_mark")) {
  stopifnot(identical(receipt[[name]], bundle[[name]]))
}
read_rows <- function(descriptor) {
  lapply(readLines(file.path(run_dir, descriptor$relative_path), encoding = "UTF-8"),
         jsonlite::fromJSON, simplifyVector = FALSE)
}
files <- setNames(lapply(bundle$files, function(entry) entry$artifact),
                  vapply(bundle$files, function(entry) entry$name, character(1)))
occurrences <- read_rows(files[["occurrences.jsonl"]])
questions <- read_rows(files[["questions.jsonl"]])
physical <- read_rows(files[["physical.jsonl"]])
results <- read_rows(receipt$results)
stopifnot(length(results) == 12L, length(occurrences) == 12L, length(questions) == 12L,
          length(physical) == physical_count)
by_task <- setNames(results, vapply(results, function(row) row$task_id, character(1)))
by_attempt <- setNames(physical, vapply(physical, function(row) row$identity$attempt_id,
                                      character(1)))
stopifnot(!anyDuplicated(names(by_task)), !anyDuplicated(names(by_attempt)))
original_first <- rep(c(TRUE, FALSE, FALSE, TRUE), each = 3L)
attempts <- character()
for (i in seq_along(occurrences)) {
  occurrence <- occurrences[[i]]
  question <- questions[[i]]
  result <- by_task[[occurrence$task_id]]
  call <- by_attempt[[occurrence$identity$attempt_id]]
  attempts <- c(attempts, result$attempt_id)
  presented <- unlist(result$presented_order, use.names = FALSE)
  stopifnot(identical(question$identity, occurrence$identity),
            identical(call$identity, occurrence$identity),
            result$attempt_id == call$identity$attempt_id,
            result$request_uid == call$identity$request_uid,
            result$provider == "typesafe", result$endpoint == "systemone",
            result$model == "jev-1.14.0", result$run_id == "001", result$mode == mode,
            identical(result$original_order, list("001", "002")),
            identical(presented, if (original_first[[i]]) c("001", "002") else c("002", "001")),
            identical(result$repetition_index, if (i <= 6L) 0L else 1L),
            identical(result$is_reversal, (i - 1L) %% 6L >= 3L),
            identical(question$question$pair, occurrence$pair),
            identical(result[names(occurrence$pair)], occurrence$pair),
            is.null(result$input_tokens), is.null(result$output_tokens))
  usage <- call$selected_usage
  stopifnot(usage$submission_id == call$identity$submission_id,
            usage$observation_id == question$observation_id,
            usage$input_tokens == 120L + (if (grouped) 6L else as.integer(result$trait_id)),
            is.null(usage$reported_cost),
            is.null(call$retained_response$relative_path),
            is.null(call$original_response$relative_path))
  if (result$trait_id == "03") {
    stopifnot(result$status == "complete", result$confidence == 0,
              result$winner_id == presented[[2]], usage$output_tokens == 0,
              identical(c(result$p_left, result$p_right),
                        if (original_first[[i]]) c(0.8, 0.2) else c(0.2, 0.8)))
  } else {
    evidence <- question$answer$choice_evidence
    omitted <- result$trait_id == "01"
    stopifnot(result$status == "invalid", result$error_kind == "invalid_output",
              is.null(result$winner_id), is.null(result$confidence),
              is.null(result$p_left), is.null(result$p_right),
              identical(usage$output_tokens, if (grouped) 0L else NULL),
              evidence$confidence_state == if (omitted) "omitted" else "null",
              evidence$winner_id == presented[[if (omitted) 2L else 1L]],
              is.null(evidence$confidence),
              identical(unlist(evidence$probabilities), if (omitted) c(0.8, 0.2) else c(0.3, 0.7)))
  }
}
stopifnot(setequal(attempts, names(by_attempt)),
          all(table(attempts) == if (grouped) 3L else 1L),
          length(unique(vapply(occurrences, function(row) row$presentation_id, ""))) == 4L,
          sum(vapply(physical, function(row) row$selected_usage$input_tokens, integer(1))) ==
            if (grouped) 504L else 1464L)
cat("Bound Jev Choice interoperability passed\n")
