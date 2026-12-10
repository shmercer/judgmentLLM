report <- jsonlite::fromJSON(commandArgs(TRUE)[[1]], simplifyVector = FALSE)

field <- function(record, name, nullable = FALSE) {
  if (!name %in% names(record)) stop("Missing field: ", name, call. = FALSE)
  value <- record[[name, exact = TRUE]]
  if (!nullable && is.null(value)) stop("Null field: ", name, call. = FALSE)
  value
}

expect_scalar <- function(record, name, expected, tolerance = 0) {
  value <- field(record, name, nullable = is.null(expected))
  matches <- if (is.numeric(expected)) {
    is.numeric(value) && length(value) == 1L &&
      isTRUE(abs(value - expected) <= tolerance)
  } else {
    identical(value, expected) && (is.null(value) || (is.atomic(value) && length(value) == 1L))
  }
  if (!matches) stop("Unexpected scalar: ", name, call. = FALSE)
}

study_probabilities <- field(report, "probabilities")
traits <- names(study_probabilities)
provider <- field(report, "provider")
endpoint <- field(report, "endpoint")
model <- field(report, "model")
output_tokens <- switch(provider, openai = 4L, gemini = 0L, typesafe = NULL)
cache_tokens <- if (provider == "openai") 0L else NULL
codes <- c(0, 1, 2)
labels <- as.character(codes)

read_jsonl <- function(path) {
  lapply(readLines(path, warn = FALSE, encoding = "UTF-8"),
         jsonlite::fromJSON, simplifyVector = FALSE)
}

read_evidence <- function(run, sizes) {
  provenance <- field(run, "provenance")
  manifest <- field(provenance, "manifest")
  root <- field(provenance, "run_directory")
  companion <- function(name) {
    entry <- Filter(function(file) identical(field(file, "name"), name), field(manifest, "files"))[[1]]
    rows <- read_jsonl(file.path(root, field(field(entry, "artifact"), "relative_path")))
    expect_scalar(entry, "rows", length(rows))
    rows
  }
  physical <- companion("physical.jsonl")
  questions <- companion("questions.jsonl")
  rows <- read_jsonl(field(field(field(run, "canonical"), "files")[[1]], "path"))
  n <- length(sizes)
  stopifnot(length(rows) == 12L, length(questions) == 12L, length(physical) == n,
            identical(vapply(rows, field, "", "trait_id"), traits))
  expect_scalar(manifest, "result_high_water_mark", 12L)
  expect_scalar(manifest, "usage_high_water_mark", n)
  totals <- field(manifest, "totals")
  expect_scalar(totals, "known_invocations", n)
  expect_scalar(totals, "input_tokens", 120L * n)
  expect_scalar(totals, "output_tokens", if (is.null(output_tokens)) NULL else output_tokens * n)
  expect_scalar(totals, "cost", NULL)

  attempt_id <- function(record) field(field(record, "identity"), "attempt_id")
  attempts <- vapply(physical, attempt_id, "")
  members <- vapply(questions, attempt_id, "")
  stopifnot(!anyDuplicated(attempts), setequal(attempts, members),
            identical(as.integer(table(factor(members, levels = attempts))), sizes))
  if (provider == "openai") {
    for (key in c("request_uid", "submission_id")) {
      stopifnot(!anyDuplicated(vapply(physical, function(p) field(field(p, "identity"), key), "")))
    }
    stopifnot(!anyDuplicated(vapply(physical, field, "", "observation_id")))
  }
  names(physical) <- attempts
  tasks <- vapply(questions, function(q) field(field(q, "question"), "task_id"), "")
  stopifnot(!anyDuplicated(tasks), setequal(tasks, vapply(rows, field, "", "task_id")))
  names(questions) <- tasks

  for (p in physical) {
    usage <- field(p, "selected_usage")
    expect_scalar(p, "invocation_evidence", "known")
    expect_scalar(field(field(p, "reservation"), "receipt"), "requests", 1L)
    expect_scalar(p, "shared_input_sha256", field(report, "shared_input_sha256"))
    expect_scalar(field(p, "original_response"), "sha256",
                  field(field(p, "complete_response_evidence"), "response_sha256"))
    expect_scalar(p, "retained_kind", "original")
    expect_scalar(usage, "invocation_kind", "managed_bulk_live")
    expect_scalar(usage, "input_tokens", 120L)
    expect_scalar(usage, "observation_id", field(p, "observation_id"))
    expect_scalar(usage, "usage_source", paste(provider, endpoint, "usage", sep = "."))
    expect_scalar(usage, "cache_read_tokens", cache_tokens)
    expect_scalar(usage, "cache_write_tokens", cache_tokens)
    expect_scalar(usage, "reported_model", if (provider == "gemini") NULL else model)
    expect_scalar(usage, "reported_cost", NULL)
    expect_scalar(usage, "estimated_cost", NULL)
    expect_scalar(usage, "output_tokens", output_tokens)
  }

  wire_keys <- field(run, "wire_keys")
  stopifnot(length(wire_keys) == length(rows))
  lapply(seq_along(rows), function(i) {
    row <- rows[[i]]
    member <- questions[[field(row, "task_id")]]
    question <- field(member, "question")
    p <- physical[[field(row, "attempt_id")]]
    identity <- field(p, "identity")
    trait <- field(row, "trait_id")
    probabilities <- unlist(field(study_probabilities, trait))
    expected <- sum(codes * probabilities)
    modal <- which.max(probabilities)
    levels <- field(row, "resolved_levels")
    mapped_probabilities <- field(row, "probabilities")
    stopifnot(identical(field(member, "identity"), identity),
              identical(levels, field(question, "scale_mapping")),
              identical(vapply(levels, field, "", "label"), labels),
              identical(vapply(levels, field, 0.0, "numeric_value"), codes),
              identical(vapply(mapped_probabilities, field, "", "level_label"), labels),
              identical(vapply(mapped_probabilities, field, 0.0, "probability"), probabilities))
    expect_scalar(row, "item_id", field(report, "item_id"))
    expect_scalar(member, "source_record_id", field(row, "item_id"))
    expect_scalar(row, "provider", provider)
    expect_scalar(row, "endpoint", endpoint)
    expect_scalar(row, "model", model)
    expect_scalar(row, "mode", "bulk_live")
    expect_scalar(row, "status", "complete")
    expect_scalar(member, "status", "complete")
    expect_scalar(member, "observation_id", field(p, "observation_id"))
    expect_scalar(member, "shared_input_sha256", field(p, "shared_input_sha256"))
    expect_scalar(row, "run_id", field(identity, "run_id"))
    expect_scalar(row, "request_uid", field(identity, "request_uid"))
    expect_scalar(row, "manifest_sha256", field(manifest, "source_manifest_sha256"))
    expect_scalar(question, "trait_id", trait)
    expect_scalar(question, "key", wire_keys[[i]])
    expect_scalar(field(member, "answer"), "key", field(question, "key"))
    expect_scalar(question, "ordinal", if (n == 1L) i - 1L else 0L)
    expect_scalar(row, "category_label", NULL)
    expect_scalar(row, "numeric_category_value", NULL)
    expect_scalar(row, "modal_category_label", labels[[modal]])
    expect_scalar(row, "modal_numeric_category_value", codes[[modal]])
    expect_scalar(row, "confidence", probabilities[[modal]])
    expect_scalar(row, "primary_score_kind", "expected")
    expect_scalar(row, "provider_expected_index", expected, tolerance = 1e-12)
    expect_scalar(row, "expected_value", expected, tolerance = 1e-12)
    expect_scalar(row, "primary_score", field(row, "expected_value"))
    expect_scalar(row, "explanation", NULL)
    expect_scalar(row, "input_tokens", NULL)
    expect_scalar(row, "output_tokens", NULL)
    question[["ordinal"]] <- NULL
    list(question = question, shared_input_sha256 = field(member, "shared_input_sha256"))
  })
}

runs <- field(report, "runs")
single <- read_evidence(field(runs, "single"), rep(1L, 12L))
grouped <- read_evidence(field(runs, "grouped"), 12L)
stopifnot(identical(single, grouped))
