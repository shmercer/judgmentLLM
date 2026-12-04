# Separate installed-console processes share only the store and synthetic service.
gemini_helper <- file.path(dirname(helper), "gemini_batch_fixture.py")
for (name in c("gemini-batch-grouped-full", "gemini-batch-pair-minimal")) {
  directory <- file.path(root, name)
  selection <- c("--run", "001", "--store", file.path(directory, "store"))
  gemini_cli <- function(arguments, expected = 0L) {
    value <- invoke(python, c(gemini_helper, "cli", directory, console, arguments, "--json"), expected)
    stopifnot(identical(names(value), c("schema_version", "command", "status", "run_id",
      "run_status", "artifacts", "data", "error")), value$schema_version == 1L,
      identical(value$run_id, "001"),
      identical(value$status, if (expected == 0L) "ok" else "partial"))
    stdout <- readLines(file.path(root, paste0("stdout-", sequence, ".json")),
      encoding = "UTF-8", warn = FALSE)
    stderr <- readLines(file.path(root, paste0("stderr-", sequence, ".jsonl")),
      encoding = "UTF-8", warn = FALSE)
    stopifnot(length(stdout) == 1L, !any(grepl(
      "synthetic-batch-fixture|private-session-marker|provider-error-private-sentinel",
      c(stdout, stderr))))
    for (line in stderr) {
      record <- jsonlite::fromJSON(line, simplifyVector = FALSE)
      stopifnot(record$schema_version == 1L, record$event %in% c("progress", "diagnostic"),
        is.character(record$category), is.character(record$message), "run_id" %in% names(record))
    }
    for (path in Filter(Negate(is.null), value$artifacts)) {
      stopifnot(grepl("^/|^[A-Za-z]:[/\\\\]", path), file.exists(path))
    }
    value
  }
  gemini_cli(c("batch", "prepare", "--enable-remote", "--config",
    file.path(directory, "config.json"), selection))
  stopifnot(gemini_cli(c("batch", "submit", selection))$data$batch$accepted_jobs == 1L)
  gemini_cli(c("batch", "status", selection, "--refresh"))
  gemini_cli(c("batch", "collect", selection, "--wait", "--max-result-rows", "1"), 3L)
  partial <- gemini_cli(c("results", "provenance", selection))$data
  path <- batch_companion(partial, "results.jsonl")
  old_bytes <- readBin(path, "raw", n = file.info(path)$size)
  gemini_cli(c("batch", "resume", selection))
  final <- gemini_cli(c("results", "provenance", selection))$data
  stopifnot(final$manifest$schema_version == 4L, identical(readBin(path, "raw",
    n = file.info(path)$size), old_bytes))
  results <- records(batch_companion(final, "results.jsonl"))
  members <- records(batch_companion(final, "members.jsonl"))
  physical <- lapply(Filter(function(x) !is.null(x$evidence), members), function(x) x$evidence)
  stopifnot(length(physical) == 2L,
    sum(vapply(physical, function(x) if (is.null(x$usage$input_tokens)) 0L else x$usage$input_tokens,
      integer(1L))) == 7L,
    sum(vapply(physical, function(x) if (is.null(x$usage$output_tokens)) 0L else x$usage$output_tokens,
      integer(1L))) == 3L,
    all(vapply(physical, function(x) is.null(x$usage$total_tokens) &&
      is.null(x$usage$reported_cost), logical(1L))),
    all(vapply(results, function(x) x$mode == "batch_native" && x$run_id == "001" &&
      sum(vapply(physical, function(m) m$identity$attempt_id == x$attempt_id, logical(1L))) == 1L,
      logical(1L))))
  tab <- read.csv(batch_companion(final, "results_r.csv"), colClasses = "character",
    na.strings = "NA", check.names = FALSE)
  stopifnot(nrow(tab) == length(results))
  if (name == "gemini-batch-grouped-full") {
    success <- Filter(function(x) x$status == "complete", results)
    failure <- Filter(function(x) x$status == "errored", results)
    stopifnot(length(success) == 2L, length(failure) == 2L,
      all(vapply(success, function(x) x$item_id == "002" && is.null(x$probabilities) &&
        identical(vapply(x$resolved_levels, function(y) y$numeric_value, numeric(1L)),
          c(1, 2, 7)), logical(1L))),
      all(vapply(failure, function(x) x$item_id == "001" && is.null(x$primary_score),
        logical(1L))), all(tab$item_id %in% c("001", "002")))
  } else {
    success <- one(results, function(x) x$status == "complete")
    stopifnot(identical(success$original_order, list("001", "002")),
      identical(success$presented_order, list("002", "001")),
      identical(success$winner_id, "002"), is.null(success$p_left),
      all(vapply(physical, function(x) is.null(x$retained$relative_path), logical(1L))))
  }
  gemini_cli(c("batch", "resume", selection))
  replay <- gemini_cli(c("results", "provenance", selection))$data
  stopifnot(identical(records(batch_companion(replay, "results.jsonl")), results),
    identical(records(batch_companion(replay, "members.jsonl")), members),
    length(Filter(function(x) x$intent$kind == "create",
      records(batch_companion(replay, "operations.jsonl")))) == 1L)
}
