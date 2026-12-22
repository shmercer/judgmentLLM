# Stage the bounded synthetic generative cases using the installed public APIs.
# Usage: Rscript --vanilla prepare-generative-witnesses.R PLATFORM ROOT BACKEND STUDY
# ROOT is a new directory on the selected local V3 store volume.
# STUDY is the reviewed examples/study-native directory.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4L, args[[1L]] %in% c("pop-os", "intel-macos", "windows"))
platform <- args[[1L]]
stopifnot(identical(unname(Sys.info()[["sysname"]]),
                    c("pop-os" = "Linux", "intel-macos" = "Darwin", windows = "Windows")[[platform]]))
if (platform == "intel-macos") stopifnot(grepl("x86_64", R.version$arch, fixed = TRUE))
backend <- normalizePath(args[[3L]], winslash = "/", mustWork = TRUE)
study <- normalizePath(args[[4L]], winslash = "/", mustWork = TRUE)
inputs <- file.path(study, "sources", c(
  "rubric/rubric_12_traits.yaml", "rubric/prompts/all_12_score_only.txt",
  "cj/criteria_13_traits.yaml", "cj/prompts/cj_13_independent_score_only.txt"
))
expected <- c("ba14a2fbdf515fbba806ed484cbb0c7295f93cc656da3c78706b023ccc4b4d63",
              "df96a8dba0dd6f365451b68b5b41badab33ef78a709ab7a84f8f2daa6c85f3cc",
              "a921ce179d665fe3499b55afde61ddeb60daa2155bb4c634ca5986bcbd8409de",
              "25595fe19e4df9fb68d8a7869a97b64694714f327c1d25c4500cbe339e5aca77")
stopifnot(all(file.exists(inputs)), identical(vapply(inputs, digest::digest, "",
  algo = "sha256", file = TRUE, USE.NAMES = FALSE), expected))
stopifnot(dir.create(args[[2L]], mode = "0700"))
root <- normalizePath(args[[2L]], winslash = "/", mustWork = TRUE)

routes <- list(
  openai = c(endpoint = "responses", model = "gpt-6-luna", schema = "openai.responses.text.format"),
  anthropic = c(endpoint = "messages", model = "claude-haiku-5-5", schema = "anthropic.messages.output_config.format"),
  gemini = c(endpoint = "models.generate_content", model = "gemini-3.5-flash-lite", schema = "gemini.generate_content.response_json_schema")
)
essays <- data.frame(item_id = c("001", "002", "003"), text = c(
  paste("I can see a museum online before breakfast. Still, I do not think the internet makes traveling unnecessary.",
        "On a trip I have to use another language with real people. When I ordered food abroad, I learned more from a short conversation than from a list of words.",
        "Travel costs money and online tours are helpful, but a video cannot let me ask the same questions in the place itself.",
        "In short, the internet helps us prepare and learn from home. It should give us more reasons to travel when we can.", sep = "\n\n"),
  "Some people say the internet makes traveling unnecessary. I disagree. You can see a city on a screen, but you cannot climb its stairs or talk to people at its train station. Online travel is cheaper, and I use it to look up places. It still feels different. We can use both.",
  paste("For many journeys the internet is enough. A video call can save a long trip for a meeting, and virtual tours let students see places they cannot afford to visit.",
        "Of course a video cannot replace the food, weather or conversations on a holiday. That matters to tourists, though it matters less when the goal is simply to share information.",
        "So the best choice depends on the purpose of the trip. Meet online when you can and travel when being there adds something.", sep = "\n\n")
))
rubric <- rubricLLM::read_rubric(inputs[[1L]])
archived_criteria <- yaml::read_yaml(inputs[[3L]])$criteria
criteria <- do.call(rbind, lapply(Filter(function(entry) identical(entry$trait_id, "support"),
                                        archived_criteria), as.data.frame))
stopifnot(length(rubric$traits) == 12L, nrow(criteria) == 1L)
pair_schedule <- function(n) {
  tibble::tibble(
    pair_id = rep("travel", n), pair_uid = sprintf("p%02d", seq_len(n)),
    left_item_id = rep("001", n), right_item_id = rep("002", n), trait_id = rep("support", n),
    presented_order = list(c("001", "002"), c("002", "001"), c("001", "002"))[seq_len(n)],
    source_pair_uid = c(NA_character_, "p01", "p01")[seq_len(n)],
    repetition_index = c(0L, 0L, 1L)[seq_len(n)], is_reversal = (seq_len(n) == 2L),
    reversal_group = rep("travel-orientation", n)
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
      prompt = rubricLLM::prompt_spec(file = inputs[[2L]], output_order = "together",
                                     structured_output = "native", native_mechanism = route[["schema"]]),
      generation = rubricLLM::generation_spec(max_output_tokens = 4096L))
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
      prompt = pairwiseLLM::pairwise_prompt(file = inputs[[4L]], structured_output = "native",
                                           native_mechanism = route[["schema"]]),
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
recovery_task <- if (platform == "intel-macos") "comparative" else "direct"
failures[["recovery"]] <- record(recovery_route, "bulk_live", recovery_task, 3L, 1L, TRUE)
jsonlite::write_json(failures, file.path(root, "preparation-findings.json"), auto_unbox = TRUE)
if (length(failures)) quit(status = 1L)
