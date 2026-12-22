# Stage the bounded synthetic generative cases using the installed public APIs.
# Usage: Rscript --vanilla prepare-generative-witnesses.R PLATFORM ROOT BACKEND
# ROOT is a new directory on the selected local V3 store volume.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, args[[1L]] %in% c("pop-os", "intel-macos", "windows"))
platform <- args[[1L]]
stopifnot(identical(unname(Sys.info()[["sysname"]]),
                    c("pop-os" = "Linux", "intel-macos" = "Darwin", windows = "Windows")[[platform]]))
if (platform == "intel-macos") stopifnot(grepl("x86_64", R.version$arch, fixed = TRUE))
backend <- normalizePath(args[[3L]], winslash = "/", mustWork = TRUE)
stopifnot(dir.create(args[[2L]], mode = "0700"))
root <- normalizePath(args[[2L]], winslash = "/", mustWork = TRUE)

routes <- list(
  openai = c(endpoint = "responses", model = "gpt-6-luna", schema = "openai.responses.text.format"),
  anthropic = c(endpoint = "messages", model = "claude-haiku-5-5", schema = "anthropic.messages.output_config.format"),
  gemini = c(endpoint = "models.generate_content", model = "gemini-3.5-flash-lite", schema = "gemini.generate_content.response_json_schema")
)
essays <- data.frame(item_id = c("001", "002", "003"), text = c(
  "Our town should keep the library open after school. Students without quiet rooms could study there. The council could try late hours twice a week and count visits.",
  "The public library is nice. It has books, tables, and a flag. I think people could go there more because the library is a good place.",
  "A late bus could stop at the public library. That would help students get home after tutoring. Start with Friday trips and ask riders which time works."
))
rubric <- rubricLLM::rubric_spec("library-proposal", "A proposal for the public library", list(
  rubricLLM::rubric_trait("claim", "Claim", "States a concrete proposal.", c(Absent = 0, Present = 2)),
  rubricLLM::rubric_trait("evidence", "Support", "Supports the proposal with a specific reason.", c(Absent = 0, Present = 3))
))
criteria <- data.frame(trait_id = "support", name = "Support for a proposal",
                       description = "Prefer the essay that offers the more specific and relevant support for a public library proposal.")
pair_schedule <- function(n) {
  tibble::tibble(
    pair_id = rep("library", n), pair_uid = sprintf("p%02d", seq_len(n)),
    left_item_id = rep("001", n), right_item_id = rep("002", n), trait_id = rep("support", n),
    presented_order = list(c("001", "002"), c("002", "001"), c("001", "002"))[seq_len(n)],
    source_pair_uid = c(NA_character_, "p01", "p01")[seq_len(n)],
    repetition_index = c(0L, 0L, 1L)[seq_len(n)], is_reversal = (seq_len(n) == 2L),
    reversal_group = rep("library-orientation", n)
  )
}

case <- function(provider, mode, task, n, concurrency, recovery = FALSE) {
  route <- routes[[provider]]
  name <- paste(c(provider, mode, task, if (recovery) "recovery"), collapse = "-")
  folder <- file.path(root, name)
  stopifnot(dir.create(folder, mode = "0700"))
  input <- file.path(folder, "responses.jsonl")
  pairwiseLLM::write_pairwise_responses(essays[seq_len(if (task == "direct") n else 2L), ], input)
  store <- file.path(folder, "store")
  cat("Preparing", name, "\n")
  if (task == "direct") {
    spec <- rubricLLM::scoring_spec(provider, route[["endpoint"]], route[["model"]],
      input = list(path = input, format = "jsonl"), rubric = rubric, capture = "full",
      execution = rubricLLM::execution_spec(mode, grouping = "grouped", explanations = FALSE,
                                             cache_policy = "off", concurrency = concurrency),
      prompt = rubricLLM::prompt_spec(structured_output = "native", native_mechanism = route[["schema"]]),
      generation = rubricLLM::generation_spec(max_output_tokens = 2048L))
    handle <- rubricLLM::prepare_scoring_live(spec, store, backend)
    status <- rubricLLM::scoring_status(handle, backend)
    previews <- lapply(essays$item_id[seq_len(n)], function(id) {
      rubricLLM::preview_scoring_live(handle, id, backend = backend)
    })
    reference <- file.path(store, "run-handle.json")
  } else {
    pairs <- pair_schedule(n)
    pair_path <- file.path(folder, "pairs.jsonl")
    pairwiseLLM::write_pairwise_pairs(pairs, pair_path)
    saveRDS(pairs, file.path(folder, "pairs.rds"))
    stopifnot(dir.create(store, mode = "0700"))
    spec <- pairwiseLLM::pairwise_spec(provider, route[["endpoint"]], route[["model"]], input,
      criteria, pairs = pair_path, capture = "full", allow_ties = FALSE,
      execution = pairwiseLLM::pairwise_execution(mode, explanations = FALSE, concurrency = concurrency,
                                                  cache_policy = "off"),
      prompt = pairwiseLLM::pairwise_prompt(structured_output = "native", native_mechanism = route[["schema"]]),
      generation = pairwiseLLM::pairwise_generation(max_output_tokens = 2048L))
    reference <- file.path(folder, "run-reference.json")
    status <- pairwiseLLM::prepare_pairwise_live(spec, name, store, reference, backend)
    previews <- lapply(pairs$pair_uid, function(uid) {
      pairwiseLLM::preview_pairwise_live(reference, uid, backend)
    })
  }
  stopifnot(status$data$planned_requests == n, status$data$untouched_original_requests == n)
  stopifnot(all(vapply(previews, function(report) {
    identical(report$availability, "exact") && length(report$requests) == 1L &&
      identical(report$requests[[1L]]$output_format, "native_json_schema")
  }, logical(1L))))
  jsonlite::write_json(previews, file.path(folder, "approved-payload-candidate.json"),
                       auto_unbox = TRUE, pretty = TRUE, null = "null")
  jsonlite::write_json(list(case = name, platform = platform, requests = n,
    concurrency = concurrency, task = task, recovery = recovery, reference = reference,
    source_manifest_sha256 = status$data$generative_run$source_manifest_sha256,
    exact_payloads = lapply(previews, function(report) report$requests[[1L]]$payload)),
    file.path(folder, "local-case.json"), auto_unbox = TRUE, pretty = TRUE)
}

record <- function(...) {
  tryCatch({ case(...); NULL }, error = function(e) {
    message(conditionMessage(e))
    conditionMessage(e)
  })
}
failures <- list()
for (provider in names(routes)) {
  for (mode in c("live", "bulk_live")) {
    for (task in c("direct", "comparative")) {
      count <- if (mode == "live") 1L else if (task == "direct") 2L else 3L
      name <- paste(provider, mode, task, sep = "-")
      failures[[name]] <- record(provider, mode, task, count, if (mode == "live") 1L else 2L)
    }
  }
}
recovery_route <- c("pop-os" = "openai", "intel-macos" = "anthropic", "windows" = "gemini")[[platform]]
failures[["recovery"]] <- record(recovery_route, "bulk_live", "direct", 3L, 1L, TRUE)
jsonlite::write_json(failures, file.path(root, "preparation-findings.json"), auto_unbox = TRUE)
if (length(failures)) quit(status = 1L)
