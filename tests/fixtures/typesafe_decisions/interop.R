stopifnot(requireNamespace("jsonlite", quietly = TRUE))
runs <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[[1]], simplifyVector = FALSE)
stopifnot(identical(names(runs), c("single", "grouped", "pairwise", "score_precision",
                                  "ten_level_score_precision", "choice_confidence")))
precision_cases <- c("score_precision", "ten_level_score_precision")

read_jsonl <- function(path) {
  lapply(readLines(path, warn = FALSE, encoding = "UTF-8"),
         jsonlite::fromJSON, simplifyVector = FALSE)
}

for (case in names(runs)) {
  run <- runs[[case]]
  rows <- read_jsonl(run$canonical$files[[1]]$path)
  expected <- c(single = 1L, grouped = 4L, pairwise = 8L, score_precision = 1L,
                ten_level_score_precision = 1L, choice_confidence = 36L)[[case]]
  calls <- c(single = 1L, grouped = 2L, pairwise = 4L, score_precision = 1L,
             ten_level_score_precision = 1L, choice_confidence = 36L)[[case]]
  r <- read.csv(run$r$files[[1]]$path, colClasses = "character")
  stopifnot(length(rows) == expected, nrow(r) == expected)
  stopifnot(nrow(read.csv(run$csv$files[[1]]$path, colClasses = "character")) == expected)
  if (case %in% precision_cases) stopifnot(rows[[1]]$status == "complete")
  for (row in rows) {
    stopifnot(row$provider == "typesafe", row$endpoint == "systemone",
              row$model == "jev-1.14.0", is.null(row$input_tokens))
    if (row$status != "complete") next
    if (case %in% c("pairwise", "choice_confidence")) {
      stopifnot(row$left_item_id == "001", row$right_item_id == "002",
                row$winner_id == row$presented_order[[2]], row$confidence == 0.7,
                row$p_left + row$p_right == 1)
      probabilities <- if (case == "pairwise") c(0.2, 0.8) else c(0.8, 0.2)
      left_position <- match("001", unlist(row$presented_order))
      stopifnot(row$p_left == probabilities[[left_position]])
    } else if (case == "score_precision") {
      stopifnot(row$item_id == "000", row$trait_id == "00",
                abs(row$primary_score - 6.84) < 1e-12,
                abs(row$expected_value - 6.84) < 1e-12,
                row$provider_expected_index == 1.95, row$confidence == 0.8,
                is.null(row$category_label), row$modal_category_label == "02",
                identical(vapply(row$probabilities, function(p) p$probability, numeric(1)), c(0.01, 0.02, 0.97)),
                identical(vapply(row$resolved_levels, function(level) level$numeric_value, numeric(1)), c(1, 2, 7)))
    } else if (case == "ten_level_score_precision") {
      stopifnot(row$item_id == "000", row$trait_id == "00",
                abs(row$primary_score - 28.5) < 1e-12,
                abs(row$expected_value - 28.5) < 1e-12,
                row$provider_expected_index == 4.63, row$confidence == 0.8,
                is.null(row$category_label),
                identical(vapply(row$probabilities, function(p) p$probability, numeric(1)), rep(0.1, 10)),
                identical(vapply(row$resolved_levels, function(level) level$numeric_value, numeric(1)), (0:9)^2))
    } else {
      stopifnot(row$item_id == "000", abs(row$expected_value - 5.15) < 1e-12,
                row$provider_expected_index == 1.55, row$confidence == 0.8,
                is.null(row$category_label), row$modal_category_label == "02",
                identical(vapply(row$probabilities, function(p) p$probability, numeric(1)), c(0.1, 0.25, 0.65)),
                identical(vapply(row$resolved_levels, function(level) level$numeric_value, numeric(1)), c(1, 2, 7)))
    }
  }
  if (case == "pairwise") {
    stopifnot(all(r$winner_pos == "2"), all(r$result == "0"),
              setequal(vapply(rows, function(x) x$p_left, numeric(1)), c(0.2, 0.8)))
  }
  bundle <- run$provenance$manifest
  root <- dirname(dirname(run$provenance$manifest_path))
  bundle_file <- function(name) {
    entry <- Filter(function(x) x$name == name, bundle$files)[[1]]
    file.path(root, entry$artifact$relative_path)
  }
  physical <- read_jsonl(bundle_file("physical.jsonl"))
  questions <- read_jsonl(bundle_file("questions.jsonl"))
  stopifnot(bundle$provenance_manifest_version == 3L, bundle$question_row_version == 1L,
            length(physical) == calls, length(questions) == expected)
  for (attempt in physical) {
    stopifnot(attempt$limits$request_context_fit == "unverified",
              attempt$limits$question_context_fit == "unverified",
              attempt$complete_response_evidence$response_sha256 == attempt$original_response$sha256,
              is.null(attempt$selected_usage$output_tokens), is.null(attempt$selected_usage$reported_cost))
    if (case == "choice_confidence" && "malformed_json" %in% attempt$validation$findings) {
      stopifnot(is.null(attempt$selected_usage$input_tokens))
    } else {
      stopifnot(attempt$selected_usage$input_tokens == 120L)
    }
    if (case == "single") stopifnot(is.null(attempt$retained_response$relative_path))
    if (case %in% precision_cases) stopifnot(attempt$retained_kind == "original")
  }
  csv <- read.csv(bundle_file("physical.csv"), colClasses = "character")
  stopifnot(nrow(csv) == calls, all(csv$physical_provenance_version == "3"))
  if (case == "grouped") {
    failed <- Filter(function(x) x$status == "invalid", questions)
    retried <- Filter(function(x) !is.null(x$parent_commitment_sha256), questions)
    stopifnot(length(failed) == 1L, length(retried) == 1L,
              failed[[1]]$question$key == retried[[1]]$question$key,
              failed[[1]]$identity$attempt_id != retried[[1]]$identity$attempt_id,
              any(vapply(physical, function(x) x$retained_kind == "filtered_replay", logical(1))))
  }
  if (case == "choice_confidence") {
    by_task <- setNames(rows, vapply(rows, function(x) x$task_id, character(1)))
    pair_uids <- vapply(questions, function(x) x$question$pair$pair_uid, character(1))
    stopifnot(length(unique(pair_uids)) == 36L)
    for (member in questions) {
      question <- member$question
      row <- by_task[[question$task_id]]
      pair <- question$pair
      trait <- question$trait_id
      answer <- member$answer
      stopifnot(row$pair_uid == pair$pair_uid, row$attempt_id == member$identity$attempt_id,
                row$request_uid == member$identity$request_uid, answer$key == question$key,
                identical(row$original_order, list("001", "002")),
                identical(row$presented_order, pair$presented_order))
      if (trait == "03") {
        stopifnot(row$status == "complete")
      } else {
        stopifnot(row$status == "invalid", row$error_kind == "invalid_output",
                  is.null(row$winner_id), is.null(row$p_left),
                  is.null(row$p_right), is.null(row$confidence))
      }
      if (trait %in% c("01", "02")) {
        evidence <- answer$choice_evidence
        stopifnot(evidence$choice_evidence_version == 1L,
                  "confidence" %in% names(evidence), is.null(evidence$confidence),
                  if (trait == "01") {
                    evidence$confidence_state == "omitted" &&
                      evidence$winner_id == pair$presented_order[[2]] &&
                      identical(evidence$probabilities, list(0.8, 0.2))
                  } else {
                    evidence$confidence_state == "null" &&
                      evidence$winner_id == pair$presented_order[[1]] &&
                      identical(evidence$probabilities, list(0.3, 0.7))
                  })
      } else {
        stopifnot(!"choice_evidence" %in% names(answer))
      }
    }
  }
}

cat("Jev Decisions interoperability passed\n")
