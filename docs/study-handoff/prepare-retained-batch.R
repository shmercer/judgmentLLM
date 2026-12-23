# Prepare the archived default-control native Batch matrix through installed R.
# Usage: Rscript --vanilla prepare-retained-batch.R PROVIDER ROOT BACKEND STUDY
# ROOT must be new and local. Preparation, preview and status do not submit.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4L, args[[1L]] %in% c("openai", "anthropic", "gemini"))
provider <- args[[1L]]
backend <- normalizePath(args[[3L]], winslash = "/", mustWork = TRUE)
study <- normalizePath(args[[4L]], winslash = "/", mustWork = TRUE)
stopifnot(dir.create(args[[2L]], mode = "0700"))
root <- normalizePath(args[[2L]], winslash = "/", mustWork = TRUE)
route <- switch(provider,
  openai = list(endpoint = "responses", mechanism = "openai.responses.text.format",
                models = c("gpt-6-luna", "gpt-6.1-terra")),
  anthropic = list(endpoint = "messages", mechanism = "anthropic.messages.output_config.format",
                   models = c("claude-haiku-5-5", "claude-sonnet-5-5")),
  gemini = list(endpoint = "models.generate_content", mechanism = "gemini.generate_content.response_json_schema",
                models = c("gemini-3.5-flash-lite", "gemini-3.8-flash"))
)

manifest <- jsonlite::read_json(file.path(study, "original-manifests.json"))
archived_file <- function(package, relative) {
  path <- file.path(study, "sources", package, relative)
  stopifnot(identical(digest::digest(path, algo = "sha256", file = TRUE),
                      manifest[[package]]$files[[relative]]))
  path
}
rubric <- rubricLLM::read_rubric(archived_file("rubric", "rubric_12_traits.yaml"))
traits <- vapply(rubric$traits, `[[`, "", "trait_id")
criteria <- do.call(rbind, lapply(yaml::read_yaml(
  archived_file("cj", "criteria_13_traits.yaml"))$criteria, as.data.frame))
essays_file <- file.path(study, "package-g", "responses.jsonl")
stopifnot(identical(digest::digest(essays_file, algo = "sha256", file = TRUE),
                    "1d32cfd42d3d211a043c69fe15a7a05a6c0bfe385a2de10f86b8174cb820bef4"))
essays <- jsonlite::stream_in(file(essays_file), verbose = FALSE)[1:2, c("item_id", "text")]
stopifnot(length(traits) == 12L, nrow(criteria) == 13L,
          identical(essays$item_id, c("001", "002")))
pairs <- pairwiseLLM::make_pairwise_batch_schedule(
  data.frame(ID1 = "001", ID2 = "002"), criteria, repetitions = 2L, include_reversals = TRUE)
pairs <- pairs[pairs$repetition_index == 0L | !pairs$is_reversal, ]
stopifnot(nrow(pairs) == 39L, !anyDuplicated(pairs$pair_uid),
          sum(pairs$is_reversal) == 13L, sum(pairs$repetition_index > 0L) == 13L,
          identical(as.integer(table(pairs$trait_id)), rep(3L, 13L)))

layouts <- data.frame(
  case = c("G-S", "G-E", "I-S", "I-E"), grouping = rep(c("grouped", "independent"), each = 2L),
  explanations = c(FALSE, TRUE, FALSE, TRUE), cap = c(4096L, 8192L, 2048L, 4096L),
  template = c("all_12_score_only", "all_12_score_explanation", "one_trait_score_only", "one_trait_score_explanation")
)
write_json <- function(x, path) jsonlite::write_json(x, path, auto_unbox = TRUE, pretty = TRUE, null = "null")

run_case <- function(model, kind, layout = NULL) {
  label <- paste(model, kind, sep = "-")
  folder <- file.path(root, label)
  stopifnot(dir.create(folder, mode = "0700"))
  store <- file.path(folder, "store")
  cap <- if (kind == "CJ") 2048L else layout$cap
  requested <- if (kind == "CJ") nrow(pairs) else if (layout$grouping == "grouped") 1L else length(traits)
  source_path <- file.path(folder, "responses.jsonl")
  pairwiseLLM::write_pairwise_responses(essays[seq_len(if (kind == "CJ") 2L else 1L), ], source_path)
  if (kind == "CJ") {
    pair_path <- file.path(folder, "pairs.jsonl")
    pairwiseLLM::write_pairwise_pairs(pairs, pair_path)
    spec <- pairwiseLLM::pairwise_spec(provider, route$endpoint, model, source_path, criteria, pairs = pair_path,
      prompt = pairwiseLLM::pairwise_prompt(file = archived_file("cj", "prompts/cj_13_independent_score_only.txt"),
        structured_output = "native", native_mechanism = route$mechanism),
      generation = pairwiseLLM::pairwise_generation(max_output_tokens = cap),
      execution = pairwiseLLM::pairwise_execution("batch_native", grouping = "independent",
        explanations = FALSE, cache_policy = "off"), allow_ties = FALSE, capture = "full")
    prepared <- pairwiseLLM::prepare_pairwise_batch(spec, pairs, label, store, executable = backend, progress = FALSE)
    saveRDS(list(reference = prepared$reference, pairs = pairs), file.path(folder, "saved.rds"))
    status <- pairwiseLLM::pairwise_batch_status(prepared$reference, executable = backend)
    preview <- function() pairwiseLLM::preview_pairwise(spec, pairs$pair_uid[[1L]], executable = backend, prepared = TRUE)
    run_id <- prepared$reference$run_id
  } else {
    spec <- rubricLLM::scoring_spec(provider, route$endpoint, model,
      input = list(path = source_path, format = "jsonl"), rubric = rubric, capture = "full",
      generation = rubricLLM::generation_spec(max_output_tokens = cap),
      execution = rubricLLM::execution_spec("batch_native", grouping = layout$grouping,
        explanations = layout$explanations, cache_policy = "off"),
      prompt = rubricLLM::prompt_spec(file = archived_file("rubric", paste0("prompts/", layout$template, ".txt")),
        output_order = "together", structured_output = "native", native_mechanism = route$mechanism))
    prepared <- rubricLLM::prepare_scoring_batch(spec, store, backend = backend)
    status <- rubricLLM::scoring_status(store, backend = backend)
    preview <- function() rubricLLM::preview_scoring(spec, item_id = "001",
      trait = if (layout$grouping == "independent") traits[[1L]], backend = backend, prepared = TRUE)
    run_id <- prepared$run_id
  }
  stopifnot(status$data$batch$accepted_jobs == 0L, status$data$batch$unresolved_operations == 0L)
  write_json(status, file.path(folder, "status.json"))
  preview_state <- tryCatch({
    write_json(preview(), file.path(folder, "first-preview.json"))
    "returned"
  }, error = function(e) conditionMessage(e))
  list(case = label, provider = provider, endpoint = route$endpoint, model = model, condition = kind,
    requested_physical_members = requested, output_cap = cap, run_id = run_id,
    provider_jobs_before_execution = status$data$batch$accepted_jobs, preview = preview_state,
    store = normalizePath(store, winslash = "/", mustWork = TRUE), disposition = "prepared_offline")
}

cases <- list()
record_case <- function(model, kind, layout = NULL) {
  label <- paste(model, kind, sep = "-")
  result <- tryCatch(run_case(model, kind, layout), error = function(e)
    list(case = label, provider = provider, model = model, condition = kind,
         disposition = "preparation_stopped", diagnostic = conditionMessage(e)))
  cases[[label]] <<- result
  write_json(unname(cases), file.path(root, "cases.json"))
  cat(label, result$disposition, "\n")
}
for (model in route$models) {
  for (row in seq_len(nrow(layouts))) record_case(model, layouts$case[[row]], layouts[row, ])
  record_case(model, "CJ")
}
if (any(vapply(cases, function(case) case$disposition != "prepared_offline" ||
               case$preview != "returned", logical(1L)))) quit(status = 1L)
