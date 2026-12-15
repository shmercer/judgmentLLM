# Rscript anthropic_original_waves.R rubric|pairwise PARTIAL FINAL MISSING
# Each argument is the manifest path returned by results provenance.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4L, args[[1]] %in% c("rubric", "pairwise"))
kind <- args[[1]]
read_cut <- function(path) {
  manifest <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  companion <- function(name) {
    file <- Filter(function(f) identical(f$name, name), manifest$files)[[1]]
    sibling <- file.path(dirname(path), name)
    if (file.exists(sibling)) return(sibling)
    file.path(dirname(dirname(dirname(path))), file$artifact$relative_path)
  }
  rows <- function(name) lapply(readLines(companion(name)), jsonlite::fromJSON,
                                simplifyVector = FALSE)
  list(manifest = manifest, jobs = rows("jobs.jsonl"), members = rows("members.jsonl"),
       results = rows("results.jsonl"),
       r = read.csv(companion("results_r.csv"), colClasses = "character",
                    na.strings = c("", "NA"), check.names = FALSE))
}
partial <- read_cut(args[[2]])
final <- read_cut(args[[3]])
missing <- read_cut(args[[4]])
stopifnot(partial$manifest$cut$source_manifest_sha256 ==
            final$manifest$cut$source_manifest_sha256)
for (i in seq_along(list(partial, final, missing))) {
  cut <- list(partial, final, missing)[[i]]
  n <- c(2L, 4L, 1L)[[i]]
  filled <- Filter(function(m) !is.null(m$evidence), cut$members)
  keys <- vapply(cut$members, function(m) m$preparation$member_key, "")
  stopifnot(cut$manifest$schema_version == 3L, cut$manifest$run_id == "001",
            length(cut$jobs) == 2L, length(keys) == 4L, !anyDuplicated(keys),
            length(filled) == n, length(cut$results) == (if (kind == "rubric") 2L * n else n),
            nrow(cut$r) == length(cut$results), all(cut$r$run_id == "001"))
  attempts <- vapply(filled, function(m) m$preparation$attempt_id, "")
  observations <- vapply(filled, function(m) m$evidence$identity$observation_id, "")
  stopifnot(!anyDuplicated(attempts), !anyDuplicated(observations))
  for (member in filled) {
    evidence <- member$evidence
    job <- Filter(function(j) j$preparation$shard_id == member$preparation$shard_id,
                  cut$jobs)[[1]]
    stopifnot(evidence$member_key == member$preparation$member_key,
              evidence$identity$submission_id == job$submission_id,
              evidence$identity$request_uid == member$preparation$request_uid,
              evidence$identity$attempt_id == member$preparation$attempt_id)
  }
  success <- Filter(function(m) m$evidence$provider_result == "succeeded", filled)
  failed <- Filter(function(m) m$evidence$provider_result == "errored", filled)
  stopifnot(length(success) == c(1L, 3L, 1L)[[i]],
            length(failed) == c(1L, 1L, 0L)[[i]],
            sum(vapply(success, function(m) m$evidence$usage$input_tokens, 0)) ==
              7L * length(success),
            sum(vapply(success, function(m) m$evidence$usage$output_tokens, 0)) ==
              3L * length(success))
  for (member in failed) stopifnot(is.null(member$evidence$usage$input_tokens))
  for (result in cut$results) {
    member <- filled[[match(result$attempt_id, attempts)]]
    csv <- cut$r[cut$r$task_id == result$task_id, , drop = FALSE]
    stopifnot(nrow(csv) == 1L, csv$attempt_id == result$attempt_id,
              csv$request_uid == member$preparation$request_uid,
              result$manifest_sha256 == cut$manifest$cut$source_manifest_sha256)
    if (kind == "rubric") {
      stopifnot(grepl("^00[1-4]$", csv$item_id), csv$trait_id %in% c("01", "02"),
                identical(vapply(result$resolved_levels, function(x) x$label, ""),
                          c("001", "middle", "top")), is.null(result$probabilities))
      if (result$status == "complete") stopifnot(result$primary_score == 2)
      else stopifnot(is.null(result$primary_score))
    } else {
      stopifnot(identical(jsonlite::fromJSON(csv$original_order), unlist(result$original_order)),
                identical(c(csv$ID1, csv$ID2), unlist(result$presented_order)),
                identical(c(csv$A_id, csv$B_id), c(csv$ID1, csv$ID2)),
                is.null(result$p_left), is.null(result$p_right))
      if (result$status == "complete") stopifnot(csv$better_id == result$winner_id)
      else stopifnot(is.na(csv$better_id))
    }
  }
}
if (kind == "pairwise") {
  stopifnot(all(c("0001", "0002") %in% final$r$pair_uid),
            any(tolower(final$r$is_reversal) == "true"))
}
cat(kind, "partial, reconciled and missing-member cuts verified\n")
