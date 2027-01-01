# Preview, run, and recover an assessment

## Before you send responses

Choose [rubric scoring or pairwise comparison](../README.md) and use a small set of invented responses to check your instructions. Choose the provider, model and mode from the [provider guide](provider-matrix.md). Plan to see how many judgments and provider requests the assessment needs. Preview the prepared request to check the text, instructions and settings. Planning, validation, preview, preparation and local status are offline.

Generative scoring can ask for category labels and explanations. Grouped rubric scoring can send several trait judgments in one physical request. Generative pairwise comparisons use independent requests. [Native Decisions](decisions-guide.md) has separate Score and Choice questions and its own grouping rules.

## Choose how to run

| Mode | When to use it | How requests are sent |
| --- | --- | --- |
| Live | A small pilot | Send requests through the provider's ordinary API. |
| Bulk-live | More responses, with local pacing and progress | JudgmentLLM manages ordinary API requests from your computer. The provider applies ordinary API pricing. |
| Provider Batch | Larger jobs when you can wait for results | The provider queues accepted jobs. Accepted work can continue after you close R. Check your provider's prices and limits. |

An explicit start, submission, or eligible continuation can send data and incur charges. Automatic retry is off by default. Leave caching off until you have checked the provider's retention terms and the settings supported by your route. A cost estimate and provider-reported token usage answer different questions. Keep unavailable usage and cost values missing.

## Check progress and reopen the original run

Save your work in a private folder on a writable local drive. Keep the original folder, run reference and source files. With project references, the visible reference points to a saved original on this computer. Export results when moving or sharing an analysis. After R closes or a call times out, reopen the same reference and read local status before continuing. Use the same provider credentials for continuing provider work.

For Batch, collect already accepted jobs first. The R collection functions default to `advance_waves = FALSE`. This can read from the provider without starting queued jobs. Set `advance_waves = TRUE` only when you intend to authorize further eligible work. One call can still leave jobs pending when its wait ends. If a submission might have been accepted and its confirmation is missing, retain the original and use the recovery instructions for that route. Recreating the run can duplicate submissions.

Use progress to follow a long call. In R, `progress = TRUE` shows progress in scripts and `FALSE` keeps the console quiet. The local wait, each provider request, and a caller-selected overall deadline have separate limits. A local stop prevents further eligible local work. Provider cancellation is a separate command for supported accepted jobs, and results or charges for completed work can still arrive. Retry only requests reported eligible by the saved-run retry tool. Eligibility depends on the route and verified outcome.

## Read and share results

Check which judgments are valid and which are pending, failed, unresolved, or unsubmitted. Keep a saved result snapshot (called a *cut* in the API) or export the tables you analyze. Count provider usage per actual request, including separate attempts. A grouped request can have multiple judgments and one usage record.

Review institutional and provider rules before sending student or other sensitive writing. Remove identifiers you do not need. Full local capture can retain prompts, text, responses and assessment explanations. Minimal capture reduces retained response evidence where supported. Both modes send the text required for the assessment when you execute. Review exports before sharing and keep credentials private.

If preparation reports low space, check the drive where the run is stored. Space estimates are advisory. If writing fails, keep the original files, free space on that drive, and reopen the original run before continuing.

See the [CLI execution reference](cli-spec.md), [storage details](project-run-storage.md), and [historical execution records](developer-guide.md#distribution-and-compatibility) for technical details.
