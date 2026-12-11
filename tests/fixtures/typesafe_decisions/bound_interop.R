stopifnot(requireNamespace("jsonlite", quietly = TRUE))
stopifnot(Sys.getenv("TYPESAFE_API_KEY", unset = NA_character_) |> is.na())
args <- commandArgs(trailingOnly = TRUE)
read_jsonl <- function(path) {
  lapply(readLines(path, encoding = "UTF-8"), jsonlite::fromJSON, simplifyVector = FALSE)
}

for (case in jsonlite::fromJSON(args[[1]], simplifyVector = FALSE)) {
  Sys.setenv(JLLM_TYPESAFE_FIXTURE_ROOT = case$fixture_root)
  reply <- system2(args[[2]], shQuote(c("results", "open-decisions", "--run", "001",
    "--store", case$store, "--handoff-sha256", case$pin, "--json")), stdout = TRUE)
  stopifnot(is.null(attr(reply, "status")))
  control <- jsonlite::fromJSON(reply, simplifyVector = FALSE)
  stopifnot(control$run_id == "001", control$data$handoff_version == 4L,
            control$data$handoff_sha256 == case$pin)
  path <- control$artifacts$handoff
  run_dir <- dirname(dirname(dirname(path)))
  receipt <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  bundle <- jsonlite::fromJSON(file.path(run_dir, receipt$provenance_manifest$relative_path),
                              simplifyVector = FALSE)
  stopifnot(receipt$source_manifest_sha256 == case$seal, bundle$source_manifest_sha256 == case$seal,
            bundle$question_row_version == 1L, bundle$physical_row_version == 3L)
  read_companion <- function(name) {
    entry <- Filter(function(entry) entry$name == name, bundle$files)[[1]]
    read_jsonl(file.path(run_dir, entry$artifact$relative_path))
  }
  questions <- read_companion("questions.jsonl")
  physical <- read_companion("physical.jsonl")
  results <- read_jsonl(file.path(run_dir, receipt$results$relative_path))
  stopifnot(length(results) == 12L, length(questions) == 12L,
            length(physical) == if (case$grouped) 1L else 12L)
  stopifnot(sum(vapply(results, function(r) r$status == "complete", logical(1))) == case$complete)
  tasks <- vapply(questions, function(q) q$question$task_id, character(1))
  attempts <- vapply(physical, function(p) p$identity$attempt_id, character(1))
  stopifnot(!anyDuplicated(tasks), !anyDuplicated(attempts))
  for (result in results) {
    question <- questions[[match(result$task_id, tasks)]]
    call <- physical[[match(result$attempt_id, attempts)]]
    stopifnot(identical(question$identity, call$identity),
              result$run_id == "001", result$mode == case$mode,
              result$request_uid == question$identity$request_uid,
              result$item_id == question$source_record_id, result$item_id == "essay_demo_001",
              result$trait_id == question$question$trait_id,
              identical(vapply(result$resolved_levels, function(x) x$label, character(1)), c("0", "1", "2")),
              identical(vapply(result$resolved_levels, function(x) as.integer(x$numeric_value), integer(1)), 0:2),
              is.null(result$category_label), is.null(result$input_tokens), is.null(result$output_tokens))
    if (result$status == "complete") {
      rounded <- result$provider_expected_index == 1.95
      values <- if (rounded) c(0.01, 0.02, 0.97) else c(0.1, 0.25, 0.65)
      stopifnot(result$confidence == 0.8, result$modal_category_label == "2",
                result$modal_numeric_category_value == 2, result$primary_score_kind == "expected",
                result$provider_expected_index == if (rounded) 1.95 else 1.55,
                abs(result$expected_value - sum(values * 0:2)) < 1e-12,
                result$expected_value == result$primary_score,
                identical(vapply(result$probabilities, function(p) p$level_label, character(1)), c("0", "1", "2")),
                identical(vapply(result$probabilities, function(p) p$probability, numeric(1)), values))
    } else {
      stopifnot(result$status == "invalid", is.null(result$confidence),
                is.null(result$provider_expected_index), is.null(result$probabilities))
    }
  }
  for (call in physical) {
    usage <- call$selected_usage
    stopifnot(usage$submission_id == call$identity$submission_id,
              usage$observation_id == call$observation_id,
              usage$input_tokens == 120, is.null(usage$output_tokens),
              is.null(usage$reported_cost), is.null(usage$estimated_cost))
  }
}
cat("Bound Jev Decisions interoperability passed\n")
