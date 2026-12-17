read_records <- function(path) {
  lapply(readLines(path, encoding = "UTF-8"), jsonlite::parse_json)
}
field <- function(rows, key) vapply(rows, `[[`, "", key)

read_cut <- function(path) {
  reply <- jsonlite::read_json(path)
  data <- reply$data
  audit <- data$audit_manifest
  run <- dirname(dirname(dirname(reply$artifacts$audit_manifest)))
  companion <- function(name) {
    entry <- Filter(function(row) identical(row$name, name), audit$files)[[1L]]
    file.path(run, entry$artifact$relative_path)
  }
  plan <- read_records(reply$artifacts$rubric_schedule)
  members <- read_records(companion("members.jsonl"))
  results <- read_records(companion("results.jsonl"))
  csv <- read.csv(companion("results_r.csv"), colClasses = "character", check.names = FALSE)
  prepared <- lapply(members, `[[`, "preparation")
  position <- match(field(results, "task_id"), field(plan, "task_id"))
  physical <- match(field(results, "attempt_id"), field(prepared, "attempt_id"))
  planned <- match(field(plan, "member_key"), field(prepared, "member_key"))
  observation <- lapply(Filter(Negate(is.null), lapply(members, `[[`, "evidence")), `[[`, "usage")
  admitted <- Filter(function(row) row$status == "complete" && !is.null(row$primary_score), results)
  tokens <- vapply(observation, function(row) {
    if (is.null(row$input_tokens)) NA_real_ else row$input_tokens
  }, numeric(1))
  stopifnot(
    identical(reply$run_id, "001"), identical(audit$schema_version, 3L),
    identical(audit$cut, data$audit$cut), identical(audit$bundle_id, data$audit$bundle_id),
    identical(field(plan, "item_id"), rep(sprintf("%03d", 1:4), each = 2)),
    identical(field(plan, "trait_id"), rep(c("01", "02"), 4)),
    length(unique(planned)) == 4L, !anyNA(planned), !anyNA(position), !anyNA(physical),
    identical(field(results, "request_uid"), field(plan, "request_uid")[position]),
    identical(field(results, "request_uid"), field(prepared, "request_uid")[physical]),
    identical(csv$task_id, field(results, "task_id")),
    identical(csv$item_id, field(results, "item_id")),
    !anyDuplicated(field(observation, "observation_id")),
    !anyDuplicated(field(admitted, "task_id")),
    all(vapply(admitted, function(row) {
      row$primary_score == 2 && is.null(row$probabilities)
    }, logical(1)))
  )
  list(plan = plan, admitted = length(admitted), tokens = tokens)
}

cuts <- lapply(commandArgs(trailingOnly = TRUE), read_cut)
stopifnot(
  all(vapply(cuts, function(cut) identical(cut$plan, cuts[[1L]]$plan), logical(1))),
  identical(vapply(cuts, `[[`, 0L, "admitted"), c(0L, 2L, 6L, 8L)),
  identical(vapply(cuts, function(cut) length(cut$tokens), 0L), c(2L, 4L, 6L, 7L)),
  identical(vapply(cuts, function(cut) sum(cut$tokens, na.rm = TRUE), 0), c(0, 7, 21, 28)),
  sum(is.na(cuts[[4L]]$tokens)) == 3L
)
