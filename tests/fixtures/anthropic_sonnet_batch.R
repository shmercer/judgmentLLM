# Consume the original job and the final direct-rubric audit in R.
args <- commandArgs(trailingOnly = TRUE)
manifest <- args[[1L]]
job <- args[[2L]]
item <- args[[3L]]
model <- args[[4L]]
capture <- args[[5L]]
explanations <- identical(args[[6L]], "true")
output_tokens <- as.integer(args[[7L]])
traits <- args[-seq_len(7L)]
bundle <- jsonlite::fromJSON(manifest, simplifyVector = FALSE)
artifact <- function(name) {
  entry <- Filter(function(x) identical(x$name, name), bundle$files)
  stopifnot(length(entry) == 1L)
  file.path(dirname(dirname(dirname(manifest))), entry[[1L]]$artifact$relative_path)
}
records <- function(name) {
  lapply(readLines(artifact(name), warn = FALSE, encoding = "UTF-8"),
    jsonlite::fromJSON, simplifyVector = FALSE)
}
rows <- records("results.jsonl")
members <- records("members.jsonl")
ops <- records("operations.jsonl")
r <- read.csv(artifact("results_r.csv"), colClasses = "character", na.strings = "NA")
saved <- jsonlite::fromJSON("create-proof.json", simplifyVector = FALSE)
proof <- saved$proof
acceptance <- proof$acceptance
receipt_fields <- function(receipt) receipt[sort(names(receipt))]
stopifnot(proof$proof_version == 1L, identical(proof$state, "accepted"),
  identical(acceptance$run_id, "001"),
  identical(acceptance$source_manifest_sha256, bundle$cut$source_manifest_sha256),
  identical(acceptance$shard_id, ops[[1L]]$intent$shard_id),
  identical(acceptance$submission_id, ops[[1L]]$intent$instance_id),
  identical(receipt_fields(acceptance$create_receipt), receipt_fields(ops[[1L]]$receipt)),
  identical(saved$partial$status, "partial"), identical(saved$settled$status, "ok"),
  identical(saved$partial$data$create_proof_sha256, proof$create_proof_sha256),
  identical(saved$settled$data$create_proof_sha256, proof$create_proof_sha256))
stopifnot(bundle$schema_version == 3L, bundle$normalized_result_schema == 1L,
  length(members) == 1L, length(ops) == 1L, ops[[1L]]$intent$sequence == 1L,
  identical(ops[[1L]]$receipt$remote_id, job), nrow(r) == length(traits),
  identical(r$trait_id, vapply(rows, function(x) x$trait_id, "")),
  setequal(r$trait_id, traits))
member <- members[[1L]]
usage <- member$evidence$usage
stopifnot(identical(member$evidence$identity$submission_id, ops[[1L]]$receipt$instance_id),
  identical(usage$reported_model, model),
  identical(usage$invocation_kind, "native_batch"), usage$input_tokens == 7L,
  usage$output_tokens == output_tokens, is.null(usage$reasoning_tokens),
  is.null(usage$total_tokens), is.null(usage$reported_cost))
for (i in seq_along(rows)) {
  row <- rows[[i]]
  stopifnot(identical(row$run_id, "001"), identical(r$run_id[[i]], row$run_id),
    identical(row$item_id, item), identical(r$item_id[[i]], row$item_id),
    identical(r$attempt_id[[i]], row$attempt_id),
    identical(row$attempt_id, member$preparation$attempt_id),
    row$provider == "anthropic", row$endpoint == "messages", row$mode == "batch_native",
    row$model == model, row$status == "complete",
    identical(row$category_label, "2"), row$numeric_category_value == 2,
    identical(vapply(row$resolved_levels, function(x) x$numeric_value, numeric(1L)), c(0, 1, 2)),
    is.null(row$probabilities), is.null(row$expected_value),
    identical(is.null(row$raw_response_path), capture == "minimal"))
  if (explanations) {
    stopifnot(identical(row$explanation, paste0("Synthetic explanation for ", row$trait_id, ".")))
  } else {
    stopifnot(is.null(row$explanation))
  }
}
