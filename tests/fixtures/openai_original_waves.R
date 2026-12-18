args <- commandArgs(trailingOnly = TRUE)
read_rows <- function(path) {
  lapply(readLines(path, warn = FALSE), jsonlite::fromJSON, simplifyVector = FALSE)
}
status <- jsonlite::fromJSON(args[[1L]], simplifyVector = FALSE)
partial <- read_rows(args[[2L]])
final <- read_rows(args[[3L]])
csv <- read.csv(args[[4L]], colClasses = "character", na.strings = "NA")
members <- read_rows(args[[5L]])
comparative <- identical(args[[6L]], "comparative")
rows_per_attempt <- if (comparative) 1L else 2L

jobs <- status$original_jobs
if (length(args) > 6L && identical(args[[7L]], "study")) {
  capacity <- status$openai_capacity
  stopifnot(
    capacity$envelope_version == 3L, capacity$original_job_count == 2L,
    capacity$queue_source == "caller", capacity$queue_budget == 17600L,
    identical(vapply(jobs, function(x) x$split_reason, ""), c("queue_tokens", "end_of_run")),
    identical(vapply(jobs, function(x) x$collected_members, 0L), c(2L, 1L))
  )
}
creates <- lapply(jobs, function(x) x$acceptance)
submissions <- vapply(creates, function(x) x$submission_id, "")
stopifnot(
  length(partial) == 2L * rows_per_attempt, length(final) == 3L * rows_per_attempt,
  length(members) == 3L,
  identical(vapply(jobs, function(x) x$state, ""), rep("accepted", 2L)),
  identical(vapply(creates, function(x) x$run_id, ""), rep("001", 2L)),
  identical(vapply(creates, function(x) x$create_receipt$remote_id, ""), c("batch_1", "batch_2")),
  identical(vapply(final, function(x) x$task_id, ""), csv$task_id),
  all(csv$run_id == "001"), all(csv$status == "complete"),
  all(csv$provider == "openai"), all(csv$endpoint == "responses"),
  all(csv$manifest_sha256 == status$source_manifest_sha256)
)
if (comparative) {
  expected_ids <- sprintf("%03d", 1:3)
  positions <- match(expected_ids, csv$pair_uid)
  stopifnot(
    !anyNA(positions), identical(csv$winner_id, csv$ID1),
    identical(csv$ID1[positions], c("002", "001", "002")),
    identical(csv$ID2[positions], c("001", "002", "001")),
    all(is.na(csv$p_left)), all(is.na(csv$p_right)),
    all(is.na(csv$p_first)), all(is.na(csv$p_second))
  )
  for (result in final) {
    stopifnot(
      identical(unlist(result$original_order), c("001", "002")),
      result$winner_id == result$presented_order[[1L]], is.null(result$probabilities)
    )
  }
} else {
  stopifnot(
    setequal(unique(csv$response_id), c("000", "001", "002")),
    all(csv$primary_score_kind == "category_code"),
    all(is.na(csv$probabilities_json)), all(is.na(csv$expected_value)),
    all(is.na(csv$input_tokens)), all(is.na(csv$output_tokens))
  )
  for (result in final) {
    stopifnot(
      identical(vapply(result$resolved_levels, function(x) x$label, ""), c("low", "high")),
      identical(vapply(result$resolved_levels, function(x) x$numeric_value, 0.0), c(0, 1)),
      result$primary_score == 0, is.null(result$probabilities),
      is.null(result$error_kind), is.null(result$input_tokens)
    )
  }
}
for (result in partial) {
  match <- Filter(function(x) x$task_id == result$task_id, final)
  stopifnot(length(match) == 1L, identical(match[[1L]], result))
}
physical <- lapply(members, function(x) x$evidence)
attempts <- vapply(physical, function(x) x$identity$attempt_id, "")
observations <- vapply(physical, function(x) x$identity$observation_id, "")
stopifnot(
  length(unique(observations)) == 3L,
  all(vapply(attempts, function(id) sum(csv$attempt_id == id), 0L) == rows_per_attempt),
  identical(vapply(physical, function(x) x$identity$submission_id, ""), submissions[c(1L, 1L, 2L)]),
  sum(vapply(physical, function(x) x$usage$input_tokens, 0L)) == 60L,
  sum(vapply(physical, function(x) x$usage$output_tokens, 0L)) == 30L,
  all(vapply(physical, function(x) is.null(x$usage$reported_cost), FALSE))
)
