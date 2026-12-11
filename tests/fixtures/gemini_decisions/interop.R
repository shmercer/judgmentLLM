stopifnot(requireNamespace("jsonlite", quietly = TRUE))
runs <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[[1]], simplifyVector = FALSE)

read_jsonl <- function(path) {
  lapply(readLines(path, warn = FALSE, encoding = "UTF-8"),
         jsonlite::fromJSON, simplifyVector = FALSE)
}

for (name in names(runs)) {
  rejected <- name %in% c("rejection", "bound-rejection")
  run <- runs[[name]]
  rows <- read_jsonl(run$canonical$files[[1]]$path)
  r <- read.csv(run$r$files[[1]]$path, colClasses = "character")
  stopifnot(nrow(r) == length(rows),
            nrow(read.csv(run$csv$files[[1]]$path)) == length(rows))
  for (row in rows) {
    stopifnot(row$provider == "gemini", row$endpoint == "decisions",
              row$model == "gemini-decision-1", is.null(row$input_tokens))
    if (rejected) {
      stopifnot(row$status == "errored", row$error_kind == "transport_not_submitted",
                is.null(row$primary_score), is.null(row$probabilities), is.null(row$confidence))
    } else if (name == "oversized-integer") {
      if (row$status == "complete") {
        stopifnot(row$primary_score == 7, row$provider_expected_index == 2,
                  row$confidence == 1, row$trait_id == "00")
      } else {
        stopifnot(row$status == "invalid", row$error_kind == "invalid_output")
      }
    } else if (name == "bound-pairwise") {
      stopifnot(identical(unlist(row$original_order), c("001", "002")), !row$tie,
                is.null(row$p_tie), identical(row$manifest_sha256, run$proof$data$source_manifest_sha256))
    } else if (name == "pairwise") {
      stopifnot(row$status == "complete",
                identical(unlist(row$original_order), c("001", "002")),
                row$winner_id == row$presented_order[[2]], row$confidence == 0.8,
                row$p_left == if (row$presented_order[[1]] == "001") 0.2 else 0.8,
                row$p_right == if (row$presented_order[[1]] == "001") 0.8 else 0.2)
    } else if (row$status == "complete") {
      stopifnot(row$item_id == "000", grepl("^0[0-2]$", row$trait_id),
                is.null(row$category_label), row$modal_category_label == "02",
                abs(row$primary_score - 5.15) < 1e-12, row$confidence == 0.65,
                row$provider_expected_index %in% c(1.55, 1.550001),
                identical(vapply(row$probabilities, function(p) p$probability, numeric(1)), c(0.1, 0.25, 0.65)),
                identical(vapply(row$resolved_levels, function(level) level$numeric_value, numeric(1)), c(1, 2, 7)))
    }
  }
  bundle <- run$provenance$manifest
  root <- dirname(dirname(run$provenance$manifest_path))
  bundle_file <- function(name) {
    entry <- Filter(function(x) x$name == name, bundle$files)[[1]]
    file.path(root, entry$artifact$relative_path)
  }
  physical <- read_jsonl(bundle_file("physical.jsonl"))
  questions <- read_jsonl(bundle_file("questions.jsonl"))
  stopifnot(bundle$provenance_manifest_version == if (name == "bound-pairwise") 5L else 4L,
            length(questions) == length(rows),
            length(physical) == c(rubric = 2L, pairwise = 4L, rejection = 1L, refusal = 2L,
                                  "oversized-integer" = 1L, "bound-grouped" = 1L,
                                  "bound-independent" = 3L, "bound-rejection" = 1L,
                                  "bound-pairwise" = 4L)[[name]])
  for (attempt in physical) {
    stopifnot(attempt$limits$context_fit == "unverified",
              attempt$limits$max_context_tokens == 262144L,
              attempt$limits$local_body_bytes == 262144L)
    if (rejected) {
      stopifnot(attempt$rejection$reason == "max_tokens_exceeded",
                attempt$state == "confirmed_not_submitted",
                attempt$selected_usage$observation_kind == "invocation",
                is.null(attempt$observation_id),
                is.null(attempt$complete_response_evidence),
                is.null(attempt$selected_usage$input_tokens))
    } else if (name == "refusal" && attempt$selected_usage$observation_kind == "refusal") {
      stopifnot(attempt$complete_response_evidence$http_status == 200L,
                is.null(attempt$selected_usage$input_tokens), is.null(attempt$rejection))
    } else {
      stopifnot(attempt$complete_response_evidence$response_sha256 == attempt$original_response$sha256,
                attempt$selected_usage$input_tokens == 120L,
                attempt$selected_usage$output_tokens == 0L)
    }
  }
  if (name == "oversized-integer") {
    stopifnot(identical(vapply(rows, function(row) row$status, character(1)),
                        c("complete", "invalid")), physical[[1]]$retained_kind == "filtered_replay")
  } else if (name == "pairwise") {
    stopifnot(all(r$winner_pos == "2"), all(r$result == "0"),
              setequal(vapply(rows, function(x) x$p_left, numeric(1)), c(0.2, 0.8)))
  } else if (name == "bound-pairwise") {
    occurrences <- read_jsonl(bundle_file("occurrences.jsonl"))
    stopifnot(length(occurrences) == 12L, bundle$usage_high_water_mark == 4L,
              bundle$source_manifest_sha256 == run$proof$data$source_manifest_sha256,
              run$start$run_status == "partial", run$start$data$successful_results == 10L,
              run$start$data$decisions$input_tokens == 480L,
              length(unique(vapply(occurrences, function(x) x$presentation_id, character(1)))) == 4L)
    for (i in seq_along(occurrences)) {
      occurrence <- occurrences[[i]]
      criterion <- (i - 1L) %% 3L + 1L
      group <- (i - 1L) %/% 3L
      task <- occurrence$task_id
      row <- Filter(function(x) x$task_id == task, rows)[[1L]]
      csv <- r[r$task_id == task, ]
      question <- Filter(function(x) x$question$task_id == task, questions)[[1L]]
      presented <- if (group %% 2L == 0L) c("002", "001") else c("001", "002")
      stopifnot(row$run_id == "001", row$attempt_id == occurrence$identity$attempt_id,
                row$request_uid == occurrence$identity$request_uid, row$pair_uid == occurrence$pair$pair_uid,
                row$trait_id == sprintf("%02d", criterion), row$repetition_index == group %/% 2L,
                identical(unlist(row$presented_order), presented), identical(unlist(occurrence$pair$presented_order), presented),
                identical(question$identity, occurrence$identity),
                identical(c(csv$ID1, csv$ID2), presented))
      if (group >= 2L && criterion == 3L) {
        audit <- question$answer$choice_evidence
        stopifnot(row$status == "invalid", is.null(row$winner_id), is.null(row$confidence),
                  is.null(row$p_left), is.null(row$p_right), is.na(csv$result), is.na(csv$better_id),
                  audit$winner_id == presented[[1L]], is.null(audit$confidence),
                  identical(unlist(audit$probabilities), c(0.72, 0.28)),
                  audit$confidence_state == if (group == 2L) "omitted" else "null")
      } else {
        expected_p <- if (group >= 2L && criterion == 1L) c(0.5000004, 0.4999996) else
          if (criterion == 3L) c(0.72, 0.28) else c(0.5, 0.5)
        winner <- if (criterion == 2L || (group >= 2L && criterion == 1L)) 2L else 1L
        stopifnot(row$status == "complete", row$winner_id == presented[[winner]],
                  row$confidence == c(0.5, 0.5000002, 0.7200002)[[criterion]],
                  identical(c(row$p_left, row$p_right), expected_p[match(c("001", "002"), presented)]),
                  identical(as.numeric(c(csv$p_first, csv$p_second)), expected_p),
                  csv$winner_pos == as.character(winner), csv$result == as.character(2L - winner))
      }
    }
  } else if (name == "rubric") {
    failed <- Filter(function(x) x$status == "invalid", questions)
    retried <- Filter(function(x) !is.null(x$parent_commitment_sha256), questions)
    stopifnot(length(failed) == 1L, length(retried) == 1L,
              failed[[1]]$question$key == retried[[1]]$question$key,
              failed[[1]]$identity$attempt_id != retried[[1]]$identity$attempt_id)
  } else if (name == "refusal") {
    refused <- Filter(function(x) x$status == "refused", questions)
    retried <- Filter(function(x) !is.null(x$parent_commitment_sha256), questions)
    stopifnot(length(refused) == 3L, length(retried) == 1L, retried[[1]]$status == "complete",
              retried[[1]]$question$key %in% vapply(refused, function(x) x$question$key, character(1)))
  } else if (startsWith(name, "bound-")) {
    seal <- run$proof$data$source_manifest_sha256
    stopifnot(run$proof$command == "runs preparation-proof",
              identical(run$proof$data$preparation_proof_version, 1L),
              identical(run$identity$data$preparation_identity, run$proof$data$preparation_identity),
              identical(run$proof$run_id, "001"), identical(run$identity$run_id, "001"),
              identical(run$proof$artifacts$store, run$identity$artifacts$store),
              identical(bundle$source_manifest_sha256, seal),
              identical(r$trait_id, c("00", "01", "02")), all(r$item_id == "000"))
    for (reply in list(run$start, run$status)) {
      stopifnot(identical(reply$run_id, "001"),
                identical(reply$run_status, if (rejected) "partial" else "completed"),
                identical(reply$artifacts$store, run$proof$artifacts$store),
                identical(reply$data$preparation$source_manifest_sha256, seal),
                reply$data$successful_results == if (rejected) 0L else 3L,
                reply$data$decisions$known_invocations == length(physical))
      if (rejected) {
        stopifnot(is.null(reply$data$decisions$input_tokens))
      } else {
        stopifnot(reply$data$decisions$input_tokens == 120L * length(physical))
      }
    }
    for (row in rows) {
      question <- Filter(function(q) identical(q$identity$attempt_id, row$attempt_id) &&
                           identical(q$question$task_id, row$task_id), questions)
      attempt <- Filter(function(a) identical(a$identity$attempt_id, row$attempt_id), physical)
      stopifnot(identical(row$run_id, "001"), identical(row$manifest_sha256, seal),
                length(question) == 1L, length(attempt) == 1L)
      if (rejected) {
        stopifnot(identical(attempt[[1]]$rejection$request_uid, row$request_uid),
                  identical(question[[1]]$identity, attempt[[1]]$identity),
                  is.null(question[[1]]$observation_id), is.null(question[[1]]$answer))
      } else {
        stopifnot(identical(attempt[[1]]$complete_response_evidence$request_uid, row$request_uid))
      }
    }
    if (Sys.info()[["sysname"]] == "Linux") {
      receipt <- run$receipt
      stopifnot(run$handoff$schema_version == 1L,
                run$handoff$command == "results open-decisions",
                run$handoff$data$handoff_version == 3L, receipt$handoff_version == 3L,
                identical(receipt$run_id, "001"),
                identical(receipt$source_manifest_sha256, seal),
                receipt$result_rows == length(rows),
                receipt$usage_high_water_mark == length(physical))
      for (field in c("bundle_id", "result_high_water_mark", "usage_high_water_mark",
                      "event_high_water_mark")) {
        stopifnot(identical(receipt[[field]], bundle[[field]]))
      }
      reopened_rows <- read_jsonl(run$cut$results)
      reopened_questions <- read_jsonl(run$cut[["questions.jsonl"]])
      reopened_physical <- read_jsonl(run$cut[["physical.jsonl"]])
      stopifnot(identical(reopened_rows, rows), identical(reopened_questions, questions),
                identical(reopened_physical, physical),
                length(unique(vapply(reopened_physical, function(x) x$identity$submission_id,
                                     character(1)))) == length(reopened_physical),
                all(vapply(reopened_physical, function(x) is.null(x$selected_usage$reported_cost),
                           logical(1))))
      if (rejected) {
        stopifnot(all(vapply(reopened_physical, function(x) is.null(x$selected_usage$input_tokens),
                             logical(1))))
      } else {
        stopifnot(sum(vapply(reopened_physical, function(x) x$selected_usage$input_tokens,
                             numeric(1))) == length(physical) * 120L)
      }
    }
  }
}
cat("Gemini Decisions interoperability passed\n")
