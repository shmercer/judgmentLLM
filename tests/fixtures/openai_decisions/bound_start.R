# Consume artifacts and envelopes produced by independent installed CLI processes.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L, requireNamespace("jsonlite", quietly = TRUE))
read_json <- function(path) jsonlite::fromJSON(path, simplifyVector = FALSE)
read_envelope <- function(name, command, status = "ok") {
  envelope <- read_json(file.path(args[[1L]], paste0(name, ".json")))
  stopifnot(envelope$schema_version == 1L, envelope$command == command,
            envelope$status == status, identical(envelope$run_id, "001"))
  envelope
}
read_lines <- function(path) {
  lapply(readLines(path, encoding = "UTF-8"), jsonlite::fromJSON, simplifyVector = FALSE)
}
artifact <- function(bundle, name) {
  entry <- Filter(function(x) x$name == name, bundle$data$manifest$files)[[1L]]
  result <- file.path(dirname(dirname(bundle$data$manifest_path)), entry$artifact$relative_path)
  stopifnot(file.size(result) == entry$artifact$byte_length)
  result
}

prepared <- read_envelope("prepared", "runs prepare")
before <- read_envelope("before", "results provenance")
recovered <- read_envelope("recovered", "runs start", "partial")
after <- read_envelope("after", "results provenance")
seal <- prepared$data$preparation
stopifnot(seal$preparation_version == 1L,
          grepl("^[0-9a-f]{64}$", seal$source_manifest_sha256),
          identical(seal, recovered$data$preparation),
          identical(seal$source_manifest_sha256, before$data$manifest$source_manifest_sha256),
          identical(seal$source_manifest_sha256, after$data$manifest$source_manifest_sha256),
          before$data$manifest$provenance_manifest_version == 5L,
          before$data$manifest$result_high_water_mark == 0L,
          after$data$manifest$result_high_water_mark == 12L,
          recovered$data$attempts == 4L, recovered$data$retry_operations == 0L,
          recovered$data$unresolved_submissions == 0L)

schedule <- read_lines(artifact(before, "occurrences.jsonl"))
stopifnot(identical(schedule, read_lines(artifact(after, "occurrences.jsonl"))))
rows <- read_lines(read_envelope("result", "results export")$artifacts$export)
r_csv <- read.csv(read_envelope("csv", "results export")$artifacts$export,
                  colClasses = "character", na.strings = "NA")
physical <- read_lines(artifact(after, "physical.jsonl"))
questions <- read_lines(artifact(after, "questions.jsonl"))
forwarded <- read_lines(file.path(args[[1L]], "forwarding.jsonl"))
stopifnot(length(rows) == 12L, nrow(r_csv) == 12L,
          length(schedule) == 12L, length(questions) == 12L,
          length(physical) == 4L, length(forwarded) == 4L,
          all(r_csv$left_item_id == "001"), all(r_csv$right_item_id == "002"))
values <- function(xs, name) vapply(xs, `[[`, character(1), name)
result_index <- setNames(rows, values(rows, "task_id"))
question_index <- setNames(questions, vapply(questions, function(q) q$question$task_id, character(1)))
expected_orders <- list(list("002", "001"), list("001", "002"),
                        list("002", "001"), list("001", "002"))
for (index in seq_along(schedule)) {
  occurrence <- schedule[[index]]
  pair <- occurrence$pair
  group <- (index - 1L) %/% 3L + 1L
  trait <- sprintf("%02d", (index - 1L) %% 3L + 1L)
  row <- result_index[[occurrence$task_id]]
  question <- question_index[[occurrence$task_id]]
  stopifnot(occurrence$occurrence_version == 1L,
            identical(pair$trait_id, trait),
            identical(pair$source_pair_uid, paste0("criterion-", trait)),
            identical(pair$original_order, list("001", "002")),
            identical(pair$presented_order, expected_orders[[group]]),
            identical(pair$presented_order, row$presented_order),
            identical(pair$original_order, row$original_order),
            identical(occurrence$identity, question$identity),
            identical(occurrence$question_key, question$question$key),
            identical(occurrence$identity$attempt_id, row$attempt_id),
            identical(occurrence$identity$request_uid, row$request_uid),
            identical(pair$pair_uid, row$pair_uid),
            row$provider == "openai", row$endpoint == "decisions",
            is.null(row$input_tokens))
  if (trait == "02") {
    stopifnot(row$status == "invalid", is.null(row$winner_id),
              is.null(row$p_left), is.null(row$p_right), is.null(row$confidence))
  } else {
    stopifnot(row$status == "complete", row$winner_id == row$presented_order[[2L]],
              row$confidence == 0.7,
              identical(c(row$p_left, row$p_right),
                        if (row$presented_order[[1L]] == "001") c(0.2, 0.8) else c(0.8, 0.2)))
  }
}
planned_groups <- split(values(schedule, "question_key"), rep(seq_len(4L), each = 3L))
stopifnot(identical(unname(planned_groups), lapply(forwarded, function(x) unlist(x$question_keys))),
          all(values(forwarded, "path") == "/v1/decisions"),
          all(is.na(r_csv$winner_id[r_csv$status == "invalid"])),
          all(vapply(physical, function(p) is.null(p$provider_remote_id), logical(1))),
          sum(vapply(physical, function(p) p$selected_usage$input_tokens, numeric(1))) == 480)
cat("Bound Decisions preparation interoperability passed\n")
