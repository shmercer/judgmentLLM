read_records <- function(path) {
  lapply(readLines(path, encoding = "UTF-8"), jsonlite::parse_json)
}

read_coverage <- function(path) {
  reply <- jsonlite::read_json(path)
  data <- reply$data
  audit <- data$audit_manifest
  run <- dirname(dirname(dirname(reply$artifacts$audit_manifest)))
  companion <- function(name) {
    file <- Filter(function(record) identical(record$name, name), audit$files)[[1L]]
    rows <- read_records(file.path(run, file$artifact$relative_path))
    stopifnot(length(rows) == file$rows)
    rows
  }
  plan <- read_records(reply$artifacts$rubric_schedule)
  results <- companion("results.jsonl")
  members <- companion("members.jsonl")
  field <- function(rows, key) vapply(rows, `[[`, "", key)
  observed <- Filter(function(row) !is.null(row$evidence), members)
  position <- match(field(results, "task_id"), field(plan, "task_id"))
  member <- match(field(plan, "member_key"), field(lapply(members, `[[`, "preparation"), "member_key"))
  stopifnot(
    identical(audit$schema_version, 4L), identical(audit$cut, data$audit$cut),
    identical(audit$bundle_id, data$audit$bundle_id), is.null(reply$run_status),
    length(plan) == data$row_count, !anyNA(position), !anyNA(member),
    identical(field(results, "request_uid"), field(plan, "request_uid")[position]),
    identical(field(results, "attempt_id"),
              field(lapply(members, `[[`, "preparation"), "attempt_id")[member[position]]),
    identical(field(plan, "item_id"), rep(c("001", "002", "003"), each = 2)),
    identical(field(plan, "trait_id"), rep(c("01", "02"), 3)),
    all(vapply(plan, `[[`, TRUE, "explanation_requested")),
    identical(data$requested_model, "gemini-3.8-flash"),
    length(unique(field(plan, "request_uid"))) == 3L,
    !anyDuplicated(field(lapply(lapply(observed, `[[`, "evidence"), `[[`, "identity"), "observation_id"))
  )
  admitted <- Filter(function(row) identical(row$status, "complete") && !is.null(row$primary_score), results)
  explained <- Filter(function(row) !is.null(row$explanation) && nzchar(trimws(row$explanation)), admitted)
  tokens <- vapply(observed, function(row) {
    value <- row$evidence$usage$total_tokens
    if (is.null(value)) NA_real_ else value
  }, numeric(1))
  list(planned = length(plan), admitted = length(admitted), explained = length(explained),
       essays = unique(field(admitted, "item_id")), tokens = tokens)
}

cuts <- lapply(commandArgs(trailingOnly = TRUE), read_coverage)
stopifnot(
  identical(vapply(cuts, `[[`, 0L, "planned"), rep(6L, 3)),
  identical(vapply(cuts, `[[`, 0L, "admitted"), c(0L, 2L, 4L)),
  identical(vapply(cuts, `[[`, 0L, "explained"), c(0L, 2L, 4L)),
  identical(cuts[[2L]]$essays, "003"),
  identical(cuts[[3L]]$essays, c("003", "001")),
  identical(cuts[[1L]]$tokens, numeric()),
  identical(cuts[[2L]]$tokens, 10),
  identical(cuts[[3L]]$tokens, c(0, NA_real_, 10)),
  sum(cuts[[3L]]$tokens, na.rm = TRUE) == 10,
  sum(!is.na(cuts[[3L]]$tokens)) == 2L
)
