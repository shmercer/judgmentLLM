report <- jsonlite::fromJSON(commandArgs(TRUE)[[1]], simplifyVector = FALSE)
traits <- names(report$probabilities)
codes <- c(0, 1, 2)
labels <- as.character(codes)

read_jsonl <- function(path) {
  lapply(readLines(path, warn = FALSE, encoding = "UTF-8"),
         jsonlite::fromJSON, simplifyVector = FALSE)
}

read_evidence <- function(run, sizes) {
  manifest <- run$provenance$manifest
  root <- dirname(dirname(run$provenance$manifest_path))
  companion <- function(name) {
    entry <- Filter(function(file) file$name == name, manifest$files)[[1]]
    rows <- read_jsonl(file.path(root, entry$artifact$relative_path))
    stopifnot(length(rows) == entry$rows)
    rows
  }
  physical <- companion("physical.jsonl")
  questions <- companion("questions.jsonl")
  rows <- read_jsonl(run$canonical$files[[1]]$path)
  n <- length(sizes)
  stopifnot(length(rows) == 12L, length(questions) == 12L, length(physical) == n,
            identical(vapply(rows, `[[`, "", "trait_id"), traits),
            manifest$result_high_water_mark == 12L, manifest$usage_high_water_mark == n,
            manifest$totals$known_invocations == n, manifest$totals$input_tokens == 120 * n,
            is.null(manifest$totals$cost))

  attempts <- vapply(physical, function(p) p$identity$attempt_id, "")
  members <- vapply(questions, function(q) q$identity$attempt_id, "")
  stopifnot(!anyDuplicated(attempts), setequal(attempts, members),
            identical(as.integer(table(factor(members, levels = attempts))), sizes))
  names(physical) <- attempts
  tasks <- vapply(questions, function(q) q$question$task_id, "")
  stopifnot(!anyDuplicated(tasks), setequal(tasks, vapply(rows, `[[`, "", "task_id")))
  names(questions) <- tasks

  for (p in physical) {
    usage <- p$selected_usage
    cache_tokens <- if (report$provider == "openai") 0L else NULL
    stopifnot(p$invocation_evidence == "known", p$reservation$receipt$requests == 1L,
              identical(p$shared_input_sha256, report$shared_input_sha256),
              identical(p$original_response$sha256, p$complete_response_evidence$response_sha256),
              p$retained_kind == "original",
              usage$invocation_kind == "managed_bulk_live", usage$input_tokens == 120L,
              identical(p$observation_id, usage$observation_id),
              usage$usage_source == paste(report$provider, report$endpoint, "usage", sep = "."),
              identical(usage$cache_read_tokens, cache_tokens),
              identical(usage$cache_write_tokens, cache_tokens),
              identical(usage$reported_model, if (report$provider == "gemini") NULL else report$model),
              is.null(usage$reported_cost), is.null(usage$estimated_cost),
              identical(usage$output_tokens, switch(report$provider, openai = 4L,
                                                    gemini = 0L, typesafe = NULL)))
  }

  lapply(seq_along(rows), function(i) {
    row <- rows[[i]]
    member <- questions[[row$task_id]]
    question <- member$question
    p <- physical[[row$attempt_id]]
    probabilities <- unlist(report$probabilities[[row$trait_id]])
    expected <- sum(codes * probabilities)
    modal <- which.max(probabilities)
    levels <- row$resolved_levels
    stopifnot(identical(row$item_id, report$item_id),
              identical(member$source_record_id, row$item_id),
              row$provider == report$provider, row$endpoint == report$endpoint,
              row$model == report$model, row$mode == "bulk_live",
              row$status == "complete", member$status == "complete",
              identical(member$identity, p$identity),
              identical(member$observation_id, p$observation_id),
              identical(member$shared_input_sha256, p$shared_input_sha256),
              identical(row$run_id, p$identity$run_id),
              identical(row$request_uid, p$identity$request_uid),
              identical(row$manifest_sha256, manifest$source_manifest_sha256),
              identical(row$trait_id, question$trait_id),
              identical(question$key, member$answer$key),
              identical(question$ordinal, if (n == 1L) i - 1L else 0L),
              identical(levels, question$scale_mapping),
              identical(vapply(levels, `[[`, "", "label"), labels),
              identical(vapply(levels, `[[`, 0.0, "numeric_value"), codes),
              identical(vapply(row$probabilities, `[[`, "", "level_label"), labels),
              identical(vapply(row$probabilities, `[[`, 0.0, "probability"), probabilities),
              is.null(row$category_label), is.null(row$numeric_category_value),
              identical(row$modal_category_label, labels[[modal]]),
              row$modal_numeric_category_value == codes[[modal]],
              row$confidence == probabilities[[modal]], row$primary_score_kind == "expected",
              abs(row$provider_expected_index - expected) < 1e-12,
              abs(row$expected_value - expected) < 1e-12,
              identical(row$primary_score, row$expected_value),
              is.null(row$explanation), is.null(row$input_tokens), is.null(row$output_tokens))
    question$ordinal <- NULL
    list(question = question, shared_input_sha256 = member$shared_input_sha256)
  })
}

single <- read_evidence(report$runs$single, rep(1L, 12L))
grouped <- read_evidence(report$runs$grouped, 12L)
stopifnot(identical(single, grouped))
