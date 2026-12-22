# R interoperability: explicit audit and analysis views

## Shared setup for R and RStudio

For the researcher walkthrough, see [Install JudgmentLLM for R](install-judgmentllm-for-r.md).

This guide is for researchers using `rubricLLM` for direct scores and
`pairwiseLLM` for comparisons. The coordinated study builds and a single
researcher installer are **not yet frozen**. Do not assume that installing the
usual stable pairwiseLLM release also supplies the study workflow. Use the
reviewed study builds and **one compatible JudgmentLLM installation** selected
for your intended workflow by the study maintainers. The R packages do not
install or update the backend for you. A backend that passes a setup check is
not necessarily compatible with every workflow.

For the existing package-specific instructions and offline examples, see the
[rubricLLM README](https://github.com/shmercer/rubricLLM#readme) and the
[pairwiseLLM README](https://github.com/shmercer/pairwiseLLM#readme). The
latter also describes the stable package; use the coordinated study build for
the study workflows. Follow the instructions supplied with the reviewed
artifacts; there is not yet a published shared, researcher-ready installation
path for Linux, macOS or Windows. Ask the study maintainers for the compatible
builds and their instructions rather than installing an arbitrary latest backend.

### Check a fresh session

After installing the reviewed builds, start a fresh R session and run these
public checks. The package names matter because both export `check_setup()`.

```r
rubricLLM::check_setup(quiet = FALSE)
pairwiseLLM::check_setup(quiet = FALSE)
```

If automatic discovery does not find the same reviewed backend for both
packages, ask the study maintainers which executable to use. In an interactive
R session, choose that executable once in the file dialog (on Windows, choose
the console `.exe`), then set both options to the selected path **before**
running the checks again:

```r
backend <- normalizePath(file.choose(), winslash = "/", mustWork = TRUE)
options(rubricllm.backend = backend, pairwisellm.backend = backend)
rubricLLM::check_setup(quiet = FALSE)
pairwiseLLM::check_setup(quiet = FALSE)
```

These options apply only to the current R session. Repeat this selection in a
new session when needed, including a fresh RStudio session. Selecting the same
file does not itself establish that it is compatible with your workflow.

Read both messages. If either backend is missing, unusable, incompatible or
unrecognized, follow that package's setup guidance or ask the study maintainers
for the reviewed build. A verified build is a local identity check, not approval
of every provider or study route. Maintainer acceptance must also confirm that
both packages discover the same installed backend and that the intended
workflows work with it; two successful messages or matching version numbers
alone do not establish this. Technical acceptance can use `details = TRUE` on
both checks to compare the resolved executable and installed payload.

Close R, open your project in RStudio, start a fresh R session there, and run
the same two checks again. R and RStudio can start with different environments;
a successful check in one does not establish that the other finds the same
installation. Restart after changing environment settings. Do not proceed with
a study route until its compatibility is confirmed.

### Provider credentials

For a provider that uses an environment variable, request the optional local
presence check, for example:

```r
rubricLLM::check_setup(provider = "openai", quiet = FALSE)
pairwiseLLM::check_setup(provider = "openai", quiet = FALSE)
```

Choose the provider named in your workflow. These checks do not send a request
or reveal a credential value. Presence only means a nonblank variable is
visible in that session; it does not establish that the credential is valid,
that the account can use a model, or that the route is authorized. Other
credential methods such as cloud identity or keyrings may not appear in this
check. Follow the package's credential guidance for the provider.

If a key is visible in standalone R but missing in RStudio, check that both
sessions opened the intended project. R reads a project-level `.Renviron` at
startup in preference to the user-level file; a project file can therefore
change which settings are loaded. Inspect the project file privately in a text
editor for the required **variable name**, without sharing its contents or
printing the key. Add the required setting securely according to your provider
and institution's instructions, save it outside version control, and restart R
or RStudio. A line has the form `OPENAI_API_KEY=<your-key>`; the placeholder is
not a credential. Run the presence check again. Never put real keys in scripts,
shared documents, issue reports or run artifacts.

### What has been verified

On Pop!_OS, installed public R workflows have used one backend in fresh
sessions for limited synthetic offline preparation, saved-result reopening and
usage inspection. Additional synthetic Anthropic Batch original-wave recovery
has been exercised on one shared backend. These are bounded examples, not a
complete installed researcher walkthrough, live-provider qualification or
study freeze. See [shared preparation](https://github.com/shmercer/judgmentLLM/issues/222#issuecomment-7675021080),
[saved-result and usage evidence](https://github.com/shmercer/judgmentLLM/issues/222#issuecomment-7675489239),
and [the original-wave record](https://github.com/shmercer/judgmentLLM/issues/222).

Linux, macOS and Windows are intended platforms, but the coordinated clean
installation and independent end-to-end researcher walkthrough have not yet
been established across them. Exact compatible artifacts, installation steps,
platform coverage and remaining limitations must be recorded at freeze; see
[compatibility tracking](https://github.com/shmercer/rubricLLM/issues/21).
No production study use is authorized by these checks; a separate maintainer
go/no-go is required.

## Managed bulk-live

Read bulk-live assessment exports through the existing normalized and R audit
views. The installed CLI lifecycle gate also exercises separate-process run,
status, cancel, resume and provenance export. It reads both the generative
physical-attempt companion and the Decisions physical and question companions.
Read the companion CSV columns as characters and decode each cell with
`jsonlite::fromJSON`. Reservations identify local debits. Usage belongs to
the physical attempt even when several assessment rows share it.

For ordinary generative rubric live with a sealed initial transport index,
`results provenance` publishes a `generative_live` bundle with the same
physical JSONL and CSV companions. Each attempt links to its trait results
and carries one usage value, with null for unavailable usage. Ordinary live
has no bulk reservation. Use the bundle's result high-water mark when
exporting its linked scientific results.

For original-only V3 rubric live or bulk-live, a verified provenance cut
also includes `assessments.jsonl`. Join its original response and trait
slots to physical attempts, including those with no result. The public
rubricLLM reader verifies both links and exposes the plan as assessments
and coverage. The reader can return the complete result data frame or
deliver verified chunks in canonical export order. Physical usage is
still counted once per attempt. [Assessment schedule fields](data-contracts.md#original-live-rubric-assessment-schedule)

For V3 comparative runs with an occurrence-enabled provenance bundle, read
the verified `occurrences.jsonl` and `physical.jsonl` paths from that manifest.
`jsonlite::fromJSON(line, simplifyVector = FALSE)` retains the opaque IDs as
character strings. Join each physical member using the enclosing
`request_uid` and the member's `task_id`, within the same bundle. Keep
`attempt_id` when joining to canonical results exported at the bundle's
result high-water mark. A null result link still carries an exact occurrence
and physical disposition. Preserve both orders and the occurrence's lineage
when joining back to the design. The same contract applies to ordinary live
with a sealed initial transport index. [Occurrence and cut fields](data-contracts.md#comparative-live-occurrence-crosswalk)

For V4 grouped Decisions, use `results provenance --include-occurrences`
and require manifest version 5. Read `occurrences.jsonl` with
`jsonlite::fromJSON(line, simplifyVector = FALSE)`. Join original questions by
physical identity, task ID and named question key, independent of file order.
For retries, keep their attempt identities and relate them to the original
schedule by run, request and task IDs. Use all schedule rows for the
completeness check, including when `result_high_water_mark` is zero. Match
against the consumer's own run-bound scientific mapping before selecting
attempts for analysis. [Grouped Decisions occurrence contract](data-contracts.md#grouped-decisions-occurrence-crosswalk)

To create a separate grouped comparative Decisions cut, call
`results publish-decisions --destination` with an explicit new directory
outside the original store and `--source-quiescent` with the selected run and
its artifacts stable. SQLite can read committed WAL frames during publication.
Keep `data$handoff_sha256` with the run ID,
original store, source manifest seal, and destination. For a previously
published cut, use its saved selection. In a fresh R process, pass the digest
and the same destination, when applicable, to `results open-decisions` and require
`data$handoff_version == 2L`. Verify the receipt bytes against the saved digest
and match its run ID and seal to the original handle. Use `provenance_manifest`
and `results` from that receipt and the companion descriptors from its V5
manifest. The descriptors are relative to the publication directory, three
levels up from `artifacts$handoff`. Check the bytes that R reads against those descriptors.
The same join applies to a zero-result or partial historical cut on a read-only
store. Preserve the original orientation, supplied confidence, and full
probabilities. Count usage once per physical attempt.
[Comparative handoff contract](data-contracts.md#comparative-decisions-result-handoff-v2)

For a bound grouped OpenAI Decisions comparative run, choose and persist the string run
ID and absolute store before calling `runs prepare`. Check envelope version 1
and `data$preparation$preparation_version == 1L` and retain the manifest digest.
Match that digest and run ID in the occurrence bundle and compare the entire
ordered schedule with the submitted design before `runs start`. Keep the
original and presented pairs, criterion order and physical attempt IDs in the
comparison. If the start process loses its envelope, query `runs status` and
check the same seal. Reissuing bound start can recover the same attempts;
unknown submissions remain unresolved. Export and join only the outcomes
present at the bundle's cut. [Bound CLI lifecycle](cli-spec.md#grouped-openai-decisions-preparation-and-start)

To reconcile a lost prepare reply, save the pre-prepare identity as a character
string and pass it to the original prepare invocation. Decode the
`runs preparation-proof` reply with `jsonlite::fromJSON(..., simplifyVector = FALSE)`.
Check exit status, command, envelope and proof versions, then use `identical()`
to compare the saved run ID, resolved store and identity. Read the seal from
`data$source_manifest_sha256` only after those checks. A status reply alone
cannot prove prepare acceptance. [Lost prepare reply](cli-spec.md#recovering-a-lost-prepare-reply)

## PR E Gemini Decisions

For a bound `gemini-decision-1` rubric run, use the same preparation proof and
seal checks in either grouping mode, and pass the verified digest to
`runs start --preparation-seal` for initial execution and recovery. Match the
original run ID, store, preparation identity and seal as character strings.
Read usage from physical attempts and match canonical score rows by original
run, task and attempt IDs. Installed R wrappers must explicitly adopt the
route before advertising this lifecycle.
[Bound Gemini CLI lifecycle](cli-spec.md#gemini-decisions-bound-rubric-start-and-recovery)

The strict local Gemini test reads installed CLI JSONL, lossless CSV,
R audit CSV and versioned provenance through R/jsonlite. It covers leading-zero
IDs, score and confidence values, independent grouped retry ancestry, unequal
Choice probabilities in both orientations, context rejection, explicit retry
of an acknowledged refusal, and physical usage. [Gemini Decisions](gemini-decisions.md)

For bound independent Gemini comparative runs in `live` or `bulk_live`,
save the V2 in-store handoff digest with the original run ID, store and seal.
Reopen with `results open-decisions` and use provenance V5 and physical rows
V4. Join the complete occurrence schedule to the available results by run,
request, attempt and task. An uncertain attempt can have a physical row
without a result or usage. Use both original-order probabilities and the
supplied winner and confidence from the result. Sum reported usage from the
physical rows, once per attempt.
[Comparative handoff](data-contracts.md#comparative-decisions-result-handoff-v2)

## PR D TypeSafe Decisions

The strict local Jev test reopens installed CLI runs to export single and
grouped rubric scores and grouped CJ choices. R/jsonlite checks canonical JSONL,
lossless CSV, R audit CSV, and question and physical provenance. The test verifies
leading-zero IDs, grouped retry ancestry, reversal orientation, native and
mapped scores, missing values, and usage once per physical attempt.
For independent comparative Choices with omitted or null confidence, it also
reads the optional `answer.choice_evidence` from the sealed question rows.
The check matches each repeated occurrence and attempt to its canonical
`invalid_output` row and verifies the supplied winner, presentation-ordered
probabilities and confidence state.
See the [Jev contract](typesafe-decisions.md).

For bound direct Jev rubric results, require handoff version 4, provenance
manifest version 3, and question V1 and physical V3 rows. Keep the original
run ID, preparation proof and source manifest digest across processes. Match
the cut's run ID, seal and three high-water marks, then join by task and
physical identity. Read the supplied native index and confidence, mapped
expected value, modal label and value, and the ordered probabilities from
their respective fields. Keep unavailable usage counters and cost null and
sum tokens once per physical observation. The local R/jsonlite gate reopens
the installed backend's cuts for grouped and independent live and managed
bulk-live. The installed rubricLLM wrapper has its own backend pin and reader
acceptance. [Jev rubric handoff](data-contracts.md#typesafe-jev-rubric-result-handoff-v4)

For the bound Jev comparative route, save the preparation
identity, executable seal, ordered occurrence schedule and settled V2 handoff
digest with the run ID and original store. Reopen from a fresh process using
`results open-decisions`. Require provenance V5, question rows V1 and physical
rows V3. Match the occurrence and question on physical identity, task and
question key. Join canonical results by run, request, attempt and task, and
read usage once per physical attempt, including when several grouped questions
share it. Supplied zero confidence remains numeric
zero. Invalid rows caused by omitted or null confidence remain in the cut.
Their otherwise valid Choice evidence stays in the named question companion
for audit. The installed pairwiseLLM wrapper needs its own reviewed backend pin
and public route dispatch before it can prepare and start these runs.
[Comparative handoff](data-contracts.md#comparative-decisions-result-handoff-v2)

## PR C production Decisions addition

[Native OpenAI Decisions](openai-decisions.md) now uses the ordinary V4 installed
Python/CLI lifecycle with official SDK 3.42.1 and offline synthetic acceptance.
Production acceptance, privacy-filtered replay and physical provenance have
additive versions; historical synthetic contracts remain exact. Normalized/R
schema 1, SQLite3 and the existing R assertions remain unchanged. Live
qualification, Jev/Gemini integration and release remain deferred.

For OpenAI comparative Choices with omitted or null confidence, read
`answer.choice_evidence` in the question companion after decoding the JSONL row
or JSON-valued CSV cell. Its two probabilities follow `question.pair.presented_order`.
Join by physical attempt and task ID to the canonical result, which remains
invalid. See the [OpenAI Decisions contract](openai-decisions.md#production-evidence-and-privacy-filtered-recovery).

The OpenAI Decisions fixture also decodes the installed CLI's
`retry_account_unverified` rejection after a change of synthetic credential
selection in a fresh process. R checks the rejected retry against the exported
original attempts for full and minimal capture, with physical usage counted
once per original submission. [CLI retry contract](cli-spec.md#explicit-subset-retries)

For a mixed OpenAI Decisions run with legacy unsent retries, read the optional
`data$decisions$held_account_unverified_retries` count from resume or status.
The physical companion retains the original attempt and submission IDs with
`invocation_evidence = "not_started"` for held retries. Keep these distinct
from uncertain invocations and select normalized results by attempt ID.


## PR B implementation

The existing grouped-lifecycle local gate now additionally consumes actual
Python-generated V4 full/minimal, retry, refusal, reversed-CJ and unknown-evidence
exports with strict R/jsonlite. The seven required named gates remain intact.
`examples/decisions_interoperability.R` independently checks complete probability
and coding vectors, mapped 5.15 versus native 1.55, nullable selected category,
confidence, both source-ID layers, all attempts and once-per-submission usage.
Canonical/R normalized result schema 1 is unchanged. The narrow companion CSV
uses JSON in every cell; read columns as character, then decode each cell with
jsonlite. Null, literal strings and leading-zero IDs are preserved. Its immutable
bundle manifest is published after complete artifacts. See
[the implemented export contract](decisions-lifecycle.md#inspection-and-companion-exports).
Vendor SDK/response fixtures and R acceptance for native providers belong to C–E.


## Issue #61 PR A: native multi-question acceptance plan

The [proposed native contracts](native-decisions-design.md#5-accounting-results-and-r)
preserve canonical JSONL, lossless CSV and R all-attempt audit schema 1. PR A
changes no exporter, R script, fixture or executed gate. PRs B–F must verify at
least one actual Python/SDK-generated multi-trait rubric request and one explicit
multi-criterion CJ presentation **for each of OpenAI Decisions, Jev and Gemini
Decisions**, using synthetic intercepted HTTP and separate persist/reopen/export
processes followed by real strict R/jsonlite consumption.

The versioned grouped crosswalk companion must retain task/question/order,
request/attempt/submission/observation, nullable real remote/model identity,
presentation/reversal/repetition and retry-parent links. Keep IDs as character
(including `001`, `01`), complete per-level/choice probabilities and nonuniform
coding, mapped expectation versus native zero-based index, actually supplied
selected labels versus derived modes, confidence, failed/missing/unknown fields
and explicit analysis-attempt selection. A reversed presented pair must retain
both original and presented probabilities and the observed winner; no inferred
winner/tie or automatic orientation collapse.

R aggregates one selected usage/cost revision per physical submission before
joining its many question rows. Failed observations and no-result/uncertain
submissions remain accountable; retries add their own physical fact and replay
adds none. Never sum duplicated joined counters, infer missing costs as zero or
silently allocate the complete shared-input usage to every criterion. The
[fixture table](native-decisions-design.md#8-acceptance-fixture-specification-and-pr-ownership)
specifies exact score/orientation/retry assertions. Run affected strict R tests
against actual Python-generated outputs. Offline fixture results establish the
tested export contract.

Issue #56 extends the existing execution gate's four diagnostic observations with
reported OpenAI cache-write counts under usage semantics 2: full capture reports
zero and minimal reports seven. R consumes reopened SDK-produced evidence and
checks those values, observation/attempt joins, parent counts and missing costs.
The original six physical usage rows retain missing writes and semantics 1.
The normalized JSONL/CSV/R schemas are unchanged.

JudgmentLLM is a standalone Python library and CLI. Its primary R integration
uses the installed CLI, normally through `processx`, and exchanges canonical
JSONL or documented R-compatible CSV files. `reticulate` is an optional secondary
interface; an embedded Python runtime is not required for the ordinary R
workflow. Statistical estimation remains in R.

Milestone 1 supplies provider-independent CSV views through
`judgmentllm.r_exports.export_pairwise_r_csv` and `export_rubric_r_csv`, needing
neither R nor pandas in the Python installation. The functional thin `rubricLLM`
R wrapper is a Milestone 6 deliverable. FastAPI remains committed for Milestone 7
as an optional local service; ordinary R use does not require that server.
The strict R lane covers the implemented mock lifecycle through independent
installed-CLI processes, plus synthetic provider exports. Run it for changed
R-facing contracts and in Extended CI. Missing Rscript/jsonlite or failed
assertions fail the lane. The separate Subphase 6 bounded-read checker remains
part of [scale qualification](scale-qualification.md). See the
[verification policy](ci-optimization.md) and [testing guide](testing-guide.md).

The Python export example and its CSV assertions remain an unmarked hosted test.
A separate `r_interop` test consumes the generated files in R; both readers use
the shared immutable export fixture.

These exports are **all-attempts audit views**: every supplied record remains,
including failures, observed ties, reversals, repeated judgments, and multiple
attempts for the same task. They perform no implicit success filter, retry
selection, aggregation, or winner inference. The canonical normalized JSONL and
lossless normalized CSV remain authoritative and keep their existing formats.

## Milestone 3 Phase 1 contract acceptance

The existing export gate (`examples/export_r.py` followed by
`examples/r_interoperability.R`) also creates separate
`assessment_contract_rubric_r.csv`, `assessment_contract_pairwise_r.csv` and
`assessment_contract_results.jsonl` fixtures. Historical baseline files and their
row counts remain unchanged. The new files use existing result models and
exporters; they add no columns or R-side scoring logic.

Python validates complete raw responses and invokes explicit contract-based
member interpretation offline, without provider submission or durable v2
execution. R checks equivalent categorical results/explanations for `together`,
`scores_first` and `explanations_first`, mixed score/explanation array order,
nonuniform numeric mappings, distinct grouped tasks, incomplete-member failure,
missing expected values/probabilities and character IDs with leading zeros.
Winner-only, historical explicit-false, allowed ties and reversed-presentation
outputs retain existing pairwise outcome semantics. Existing fixtures continue
checking genuine probabilities, expected/modal scores and original-orientation
probability mappings.

This extends the strict R lane. Missing R/jsonlite or failed assertions fail
that lane. Phase 2 v2 rendering/preparation and mock execution now extend the existing
installed-CLI lifecycle gate described below. Real provider adapters and
usage/reasoning/order-evidence sidecars remain later work.

## Milestone 3 Phase 2 installed-CLI acceptance

The seventh gate (`scripts/cli_lifecycle_r_gate.py` and
`examples/cli_lifecycle_interoperability.R`) executes actual explicit v2
configurations using the installed `judgmentllm` console, then reopens durable
results and immutable exports through independent processes. The fixture helper
writes synthetic sources/scenarios and reads evidence; it does not score or
construct normalized outputs. The original v1 fixtures and assertions remain.

R checks equivalent normalized categorical scores/explanations for all three
layouts, trait-ID explanation joins after reordered wire arrays, scores without
explanations, incomplete-explanation failures and valid sibling salvage,
nonuniform category mappings, absent fabricated expectations/probabilities,
character IDs with leading zeros, winner-only `tie=false`, allowed ties and
original/presented reversal orientation. Explicit failed-member retries retain
every prior attempt and immutable old exports. Acceptance evidence verifies one
accepted request per original group and no explanation-stage request.

The gate covers full and minimal capture and uses the same strict jsonlite,
installed-console and timeout requirements. Missing dependencies or failed
assertions fail the strict R lane. No second R assessment engine, R wrapper package or HTTP server
is introduced. Runnable installed-package commands and a base-R importer are in
[examples/v2](../examples/v2/README.md).

## Approved R architecture and delivery boundaries

| Component | Role |
|---|---|
| JudgmentLLM Python library and CLI | Own validation, prompt preparation, provider execution, scheduling, persistence, and durable identities as their milestones are implemented. |
| Canonical JSONL / R-compatible CSV | Stable file exchange between Python and R, with original audit records retained. |
| `rubricLLM` R wrapper, Milestone 6 | Provide a functional thin CLI client for configure, validate, plan, submit, status, resume, and collect operations. |
| `pairwiseLLM` | Consume result files for comparative-judgment statistical analysis in this integration, without embedding Python or duplicating JudgmentLLM execution. |
| `reticulate`, optional | Secondary direct-Python route for users deliberately choosing embedding. |
| FastAPI, Milestone 7 | Committed optional local HTTP interface for applications needing it, separate from ordinary R use. |

The wrapper must perform the complete listed run lifecycle, not merely document
manual invocations. It will use shared Python/CLI contracts rather than recreate
provider adapters, scheduling, persistence, or result normalization in R. These
are future wrapper requirements; no `rubricLLM` package is implemented in this milestone. Subphase 5 exposes
execution through the shared public Python services and the installed CLI;
Milestone 1 template behavior remains unchanged.

Generation settings use the same optional `RunSpec.generation` through Python,
the installed lifecycle CLI configuration, and the future Milestone 6 wrapper. Preserve omitted
controls and explicit zeros; do not add R-side provider defaults, merge them into
execution controls, or reinterpret the pairing `seed` as a generation seed.
Capability support and qualification evidence remain separate from requested
settings. Changing requested generation settings requires a new frozen run;
current capability restrictions must still be checked before resume.

Call Python once per run operation, file, or appropriately sized group/batch of
tasks. Do not spawn a new Python process for every judgment. Request-level
concurrency and durable submission belong to the Python service, while model
fitting, rubric calibration, and comparative statistics remain in R. The user
chooses attempts and downstream analysis policies explicitly as shown below.

For example, when `processx` and the standalone CLI are installed, this already
supported command lists templates without embedding Python:

```r
command <- Sys.which("judgmentllm")
if (!nzchar(command)) stop("Install JudgmentLLM and put its executable on PATH")
result <- processx::run(command, c("templates", "list"), error_on_status = FALSE)
if (result$status != 0L) stop(result$stderr)
cat(result$stdout)
```

`processx` is an R-side integration dependency, not a Python-core dependency.
The base-R CSV examples below require neither `processx` nor `reticulate` once
files have been produced. The future wrapper should report process failures and
reuse durable run IDs; it must not confuse a process restart with permission to
submit changed content under an old submission identity. See the Milestone 2
content-hash acceptance requirements in the [implementation plan](implementation-plan.md).

## Generate and read synthetic results

From the repository checkout:

```bash
uv run --offline --no-sync python examples/export_r.py --output /tmp/judgmentllm-r
Rscript --vanilla examples/r_interoperability.R /tmp/judgmentllm-r
```

The Python example writes `pairwise_r.csv` and `rubric_r.csv`. It uses synthetic
provider observations and does not call an API. The R script uses base R for
import, numeric/logical type conversion, attempt selection, and verification. It additionally
checks pairwiseLLM adapters and JSON recovery when `pairwiseLLM` and `jsonlite`
are installed. It performs no statistical fitting and installs no packages.

For arbitrary normalized result streams:

```python
from judgmentllm.io import read_results
from judgmentllm.r_exports import export_pairwise_r_csv, export_rubric_r_csv
from judgmentllm.results import PairwiseResult, RubricResult

export_pairwise_r_csv(
    "pairwise_r.csv",
    (row for row in read_results("results.jsonl") if isinstance(row, PairwiseResult)),
)
export_rubric_r_csv(
    "rubric_r.csv",
    (row for row in read_results("results.jsonl") if isinstance(row, RubricResult)),
)
```

Both functions have signature `(path, records, *, na_string="NA") -> int`, consume
iterators one record at a time, revalidate the current complete result data, and
return the number of records written. They do not buffer the dataset or create
parent directories. As with canonical writers, a late invalid record can leave
a partial file; these are not transactional execution journals.

Missing cells use the literal `NA`, booleans use `TRUE`/`FALSE`, and nested cells
contain JSON. A literal value equal to the missing marker is rejected rather
than conflated with missing data; choose another `na_string` and the same R
`na.strings` value if needed. Empty strings stay empty. Quoting CSV identifiers
alone does not protect their types, so import every column as character first:

```r
pair_audit <- read.csv("pairwise_r.csv",
  colClasses = "character", stringsAsFactors = FALSE, check.names = FALSE,
  na.strings = "NA", fileEncoding = "UTF-8", comment.char = ""
)
pair_audit$result <- as.numeric(pair_audit$result)
pair_audit$p_first <- as.numeric(pair_audit$p_first)
pair_audit$is_reversal <- as.logical(pair_audit$is_reversal)
# Convert other named numeric columns explicitly; never convert IDs wholesale.
stopifnot(is.character(pair_audit$ID1)) # "001" stays "001"
```

Base R numeric values are doubles. The exporter preserves Python float values
without intentional rounding; it does not turn ordinal category strings into
numbers or equate categorical assignments with expected scores.

## Pairwise export schema and presentation orientation

The pairwise view contains all scalar/nested fields of `PairwiseResult`, plus:

| Column | Meaning |
|---|---|
| `ID1`, `ID2` | First and second **presented** response IDs. |
| `A_id`, `B_id` | Aliases of `ID1`, `ID2`, respectively. |
| `better_id` | Observed `winner_id`, when available; never inferred from probabilities. |
| `result` | For a complete observation: `1` if `ID1` wins, `0` if `ID2` wins, or `0.5` for a permitted observed tie. Missing for unsuccessful records. |
| `winner_pos` | `1` or `2` for a complete observed win; missing for ties/unsuccessful records. |
| `p_first`, `p_second` | Optional probabilities mapped to first/second presented IDs. |

Original `left_item_id`, `right_item_id`, `original_order`, `presented_order`,
`p_left`, `p_right`, and `p_tie` remain. `p_left`/`p_right` always refer to original
orientation. When presentation reverses, `p_first=p_right` and
`p_second=p_left`. A probability mode never becomes an observed winner or tie.
An unsuccessful record can retain observed evidence, such as a winner or
probabilities; its missing `result` still prevents treating it as a completed
judgment. Always filter status explicitly for analysis.

The view also retains `pair_uid`, `pair_id`, `trait_id`, `source_pair_uid`,
`repetition_index`, `is_reversal`, `reversal_group`, run/task/request/attempt IDs,
status/errors, provider/endpoint/model/tier/mode, confidence/explanation, reported
usage, probability tolerance, and available prompt/raw/manifest references.
Nested original/presented orders are JSON cells. No adapter regenerates these
JudgmentLLM IDs during export.

A compact projection of the synthetic output is:

```csv
ID1,ID2,better_id,result,winner_pos,pair_uid,attempt_id,status,p_left,p_right,p_first,p_second,p_tie
001,002,001,1,1,pair-001,attempt-1,complete,0.8,0.2,0.8,0.2,NA
001,002,002,0,2,pair-001,attempt-2,complete,0.4,0.6,0.4,0.6,NA
002,001,001,0,2,pair-002,attempt-1,complete,0.7,0.3,0.3,0.7,NA
001,002,NA,0.5,NA,pair-003,attempt-1,complete,0.25,0.25,0.25,0.25,0.5
001,002,NA,NA,NA,pair-004,attempt-1,errored,0.9,0.1,0.9,0.1,NA
001,002,002,0,2,pair-005,attempt-1,complete,NA,NA,NA,NA,NA
```

The duplicate `pair-001` rows are two attempts of one logical judgment, not two
independent scheduled judgments. `pair-002` is a distinct reversal occurrence;
`pair-005` is a distinct scheduled judgment. Preserve all rows in the audit file.

Built-in pairwise prompts and examples prefer `first_response` and
`second_response`. Legacy `left_response`/`right_response` aliases retain their
existing presentation-position behavior; they do not mean original left/right
orientation. The render arguments `left`/`right` and original IDs continue to use
original orientation. See [prompt guidance](prompt-guidance.md).

## Choose an analysis dataset explicitly

The runnable R example declares a specific set of `(run_id, task_id, attempt_id)`
triples, requires each to match one row, and rejects selecting more than one
attempt per `(run_id, task_id)`. It chooses `attempt-1` for `pair-task-001` despite
another successful attempt. There is no generally correct automatic “latest” or
“first successful” policy, so callers must make and retain their choice.

The example selects four complete pairwise observations: three binary wins and
one permitted tie. It retains all six audit rows separately. It never drops
reversed or repeated occurrences merely because their two item IDs match.
Different traits must also be analyzed separately unless an explicit model
supports their combination.

Once `pair_analysis` has been selected using that policy:

```r
binary <- pair_analysis[
  pair_analysis$status == "complete" & !is.na(pair_analysis$result) &
    pair_analysis$result %in% c(0, 1) & !is.na(pair_analysis$better_id),
  , drop = FALSE
]
observed_ties <- pair_analysis[pair_analysis$result == 0.5, , drop = FALSE]
bt_binary <- data.frame(
  object1 = binary$ID1, object2 = binary$ID2, result = binary$result,
  stringsAsFactors = FALSE
)
bt_with_ties <- data.frame(
  object1 = pair_analysis$ID1, object2 = pair_analysis$ID2,
  result = pair_analysis$result, stringsAsFactors = FALSE
)
```

Keep the original selected rows or a parallel provenance table: three-column
model inputs cannot carry JudgmentLLM's task/occurrence/attempt identities.

## Verified pairwiseLLM source contracts

The following behavior was checked against published repository commit
`3cf49a9a2559f341e30f2e77e8df2ad4883ab7f5` on 2026-11-02. These are adapter
contracts, not a claim that all future versions behave identically.

- [`build_bt_data()`](https://github.com/shmercer/pairwiseLLM/blob/3cf49a9a2559f341e30f2e77e8df2ad4883ab7f5/R/bt_model.R#L65) accepts either `ID1/ID2/better_id` or `A_id/B_id/better_id`, preferring the former when both are present. It creates numeric `1`/`0` from the observed winner and **drops every unmatched/missing winner**, including observed ties. It returns only `object1`, `object2`, `result`; source IDs/provenance are not preserved in that table.
- [`fit_bt_model()`](https://github.com/shmercer/pairwiseLLM/blob/3cf49a9a2559f341e30f2e77e8df2ad4883ab7f5/R/bt_model.R#L454) requires exactly three columns in object1/object2/result order. Direct sirt input permits `0.5` ties, while the BradleyTerry2 wrapper rejects ties. A binary-winner adapter dropping ties and a direct tie-capable model are different workflows. Choose an engine and treatment of ties deliberately; do not use automatic engine fallback as a tie policy.
- Other explicit engines also require binary outcomes at this source revision: [`alpha`](https://github.com/shmercer/pairwiseLLM/blob/3cf49a9a2559f341e30f2e77e8df2ad4883ab7f5/R/bt_alpha.R#L147), [`brglm2`](https://github.com/shmercer/pairwiseLLM/blob/3cf49a9a2559f341e30f2e77e8df2ad4883ab7f5/R/bt_firth.R#L46), and [`lapse`](https://github.com/shmercer/pairwiseLLM/blob/3cf49a9a2559f341e30f2e77e8df2ad4883ab7f5/R/bt_lapse.R#L151) each reject `0.5`. Do not assume all BT engines support ties merely because the common input validator accepts them.
- [`build_btl_results_data()`](https://github.com/shmercer/pairwiseLLM/blob/3cf49a9a2559f341e30f2e77e8df2ad4883ab7f5/R/bayes_btl_mcmc.R#L98) requires `ID1/ID2/better_id` with an observed winner on every row. It maps presented IDs into `A_id/B_id` and positions into `winner_pos`, but creates **new** `pair_uid` values from unordered pair keys plus row occurrences. It also creates sequential `iter` and **synthetic** `received_at` values, defaulting to the Unix epoch plus one-second increments. It does not preserve original JudgmentLLM occurrence IDs or event times.
- The [pairwise result normalizer](https://github.com/shmercer/pairwiseLLM/blob/3cf49a9a2559f341e30f2e77e8df2ad4883ab7f5/R/normalize_results.R) likewise maps `ID1/ID2` into first/second `A_id/B_id`, and can preserve explicitly supplied occurrence IDs in its own collection workflow. This does not change the behavior of `build_btl_results_data()`.

```r
if (requireNamespace("pairwiseLLM", quietly = TRUE)) {
  bt_from_adapter <- pairwiseLLM::build_bt_data(binary)
  stopifnot(nrow(bt_from_adapter) == nrow(binary))
  # Optional downstream fitting, not performed by the interoperability smoke:
  # fit_binary <- pairwiseLLM::fit_bt_model(bt_binary, engine = "BradleyTerry2")
  # fit_ties <- pairwiseLLM::fit_bt_model(bt_with_ties, engine = "sirt", ignore.ties = FALSE)
}
```

For `build_btl_results_data()`, retain an explicit row crosswalk between original
run/task/request/attempt/pair IDs and the generated pairwiseLLM `pair_uid`. The
runnable script constructs that crosswalk and verifies the synthetic timestamps.
Keep the canonical audit export alongside it; do not overwrite JudgmentLLM's
identities with generated adapter identities or interpret fabricated times as
provider receipt times. Current JudgmentLLM result records have no event-time
field; any future event timestamps require their own preserved provenance.

## Rubric long-form view and probability recovery

The rubric view has one row per supplied item/trait/attempt. `response_id` aliases
`item_id`; every normalized scalar field remains, including selected label/code,
modal label/code, expected value, `primary_score`, `primary_score_kind`, provider
expected index, status, identities, and provenance. Two nested names change only
in this derived view:

- `probabilities_json`: complete ordered `{level_label, probability}` array, or missing when no probabilities exist.
- `resolved_levels_json`: complete ordered `{label, numeric_value}` mapping, including nonuniform mappings.

The example rubric audit contains three rows. Explicitly select one attempt for
each logical rubric task before analysis; the example keeps the probability
attempt for Evidence and leaves the alternate categorical attempt in the audit.
Then keep score kinds distinct:

```r
rubric_audit <- read.csv("rubric_r.csv", colClasses = "character",
  stringsAsFactors = FALSE, check.names = FALSE, na.strings = "NA"
)
# After explicit run/task/attempt selection:
expected <- rubric_analysis[rubric_analysis$primary_score_kind == "expected", ]
categorical <- rubric_analysis[rubric_analysis$primary_score_kind == "category_code", ]
expected$expected_value <- as.numeric(expected$expected_value)
categorical$numeric_category_value <- as.numeric(categorical$numeric_category_value)
by_item_trait <- split(rubric_analysis,
  list(rubric_analysis$item_id, rubric_analysis$trait_id), drop = TRUE
)
if (requireNamespace("jsonlite", quietly = TRUE)) {
  probabilities <- jsonlite::fromJSON(expected$probabilities_json[[1L]])
  coding <- jsonlite::fromJSON(expected$resolved_levels_json[[1L]])
  recovered <- sum(probabilities$probability * coding$numeric_value)
  stopifnot(recovered == expected$expected_value[[1L]])
}
```

For the synthetic Evidence mapping `[1,3,8]` and probabilities `[0.1,0.25,0.65]`,
the expectation is `6.05`. The selected category is `"2"`, the mode is `"3"`, and
any provider-reported index remains separate. The Organization categorical
assignment `Proficient` has numeric code `2`, no invented probabilities, and no
expected value. Do not average these two score kinds as if they were the same
measurement, and do not silently round expected scores.

## Standing R acceptance requirements

Schema, export, and CLI changes in every subsequent milestone must continue to
pass the Python-to-R file round trip. Preserve character IDs and leading zeros;
original and presented orientation; repeated occurrences and every attempt;
observed wins/ties versus unsuccessful records; exact category labels and
mappings; complete probabilities; and categorical versus expected-score kinds.
Analysis examples must select attempts explicitly and retain the audit source.
Compatibility work cannot be postponed entirely until the Milestone 6 wrapper.

The initial Subphase 2 generation foundation extends offline provenance checks
to actual Python-generated generation commitments consumed with `jsonlite` in R.
Verify exact requested values, unset-member omission and separate evidence/
requested-settings identity without changing normalized result columns. These
generation-only fixtures are not complete executable manifests: they do not
replace source freezing, full preflight or the later installed-CLI lifecycle
checks. Milestone 6 additionally tests that `rubricLLM` supplies this same run
configuration without silently changing generation settings.

Run the generation-only provenance check independently of the later lifecycle CLI:

```bash
uv run --offline --no-sync python scripts/generation_r_fixture.py --phase persist --output /tmp/judgmentllm-generation-r
uv run --offline --no-sync python scripts/generation_r_fixture.py --phase export --output /tmp/judgmentllm-generation-r
JUDGMENTLLM_R_STRICT=1 Rscript --vanilla examples/generation_interoperability.R /tmp/judgmentllm-generation-r
```

Subphase 2 additionally tests complete source preparation through separate Python
freeze and reopen/export processes followed by R/jsonlite. The fixture uses actual
full/minimal rubric and pairwise manifests, exact source commitments, multiline
CSV and JSONL indexes, character IDs with leading zeros, original and presented
pair orientation, and permitted missing retention/evidence fields. It creates no
provider judgments or attempts and does not require lifecycle CLI commands.

```bash
uv run --offline --no-sync python scripts/source_preparation_r_fixture.py --phase persist --output /tmp/judgmentllm-source-preparation-r
uv run --offline --no-sync python scripts/source_preparation_r_fixture.py --phase export --output /tmp/judgmentllm-source-preparation-r
JUDGMENTLLM_R_STRICT=1 Rscript --vanilla examples/source_preparation_interoperability.R /tmp/judgmentllm-source-preparation-r
```

All three existing export/persistence/generation gates remain mandatory alongside
this fourth required source-preparation gate.

Required steps in the existing Ubuntu/Python 3.11 matrix job generate the
synthetic exports, import them in R, and require `jsonlite` to recover complete
distributions and mappings. CI installs R 4.6.2 and pinned `jsonlite` 2.0.0 and
sets `JUDGMENTLLM_R_STRICT=1`. Missing R or `jsonlite` is a failure of that check,
not a skipped success. Optional pairwiseLLM adapter checks remain useful but are
not prerequisites for the mandatory file-contract test; CI does not install
pairwiseLLM or Stan. The existing cross-platform Python/coverage workflow remains
in place.

Run the strict file-contract check locally after generating the synthetic files:

```bash
JUDGMENTLLM_R_STRICT=1 Rscript --vanilla examples/r_interoperability.R /tmp/judgmentllm-r
```

The strict flag requires `jsonlite`; it does not require the optional
pairwiseLLM adapters or enable statistical fitting.

## Verification and limits

The Python suite verifies export columns, reversal mappings, all-attempt
retention, failed outcomes, ties, absent probabilities, leading-zero IDs, lossless
nested data, mutation rejection, and iterator consumption. The runnable R script
verifies the same synthetic import without fitting a model. The verification record
includes exact local R/package versions and command results in the
[Milestone 1 verification report](milestone-1-verification.md).

For a local exploratory run, missing optional packages are reported separately;
JSON recovery remains pending without `jsonlite`, and pairwiseLLM adapter checks
remain pending without that package. This does not satisfy the required CI gate,
which installs R/`jsonlite` and fails if full JSON verification cannot run. Python
tests remain required. No R package becomes a core Python dependency, and no
network/provider request is made by the examples.

Subphase 3 adds a fifth strict offline execution gate without introducing the
Subphase 5 lifecycle CLI. One Python process executes four full/minimal rubric/
pairwise runs; another reopens them, resumes committed results, and exports actual
normalized results plus an evidence sidecar. Base R/jsonlite checks the joins to
immutable attempts/submissions/observations and independent acceptance counts,
character IDs, reversed orientation, explanations, nonuniform coding, complete
probabilities, score kinds and missing retained paths. No v1 result or R-export
column changes are required.

```bash
uv run --offline --no-sync python scripts/execution_r_fixture.py --phase persist --output /tmp/judgmentllm-execution-r
uv run --offline --no-sync python scripts/execution_r_fixture.py --phase export --output /tmp/judgmentllm-execution-r
JUDGMENTLLM_R_STRICT=1 Rscript --vanilla examples/execution_interoperability.R /tmp/judgmentllm-execution-r
```

Missing Rscript/jsonlite fails the required Ubuntu/Python 3.11 step. This gate
uses neither processx nor an installed rubricLLM wrapper. CLI lifecycle and
failed-member retry acceptance remain in their assigned later subphases.

The execution gate also joins synthetic explicit-cache Responses evidence to
grouped rubric rows, a changed subset retry, and reverse-presented pairwise
output. It verifies once-per-physical-request accounting, leading zeros, missing
versus zero cache writes, and the existing CSV shapes.

Subphase 4 adds a sixth required offline gate. Its first Python process executes
grouped rubric observations with two successful members and one invalid member,
publishes an incomplete export, and authorizes an exact failed-member retry.
Another Python process reopens the durable history and publishes canonical JSONL,
canonical CSV and R-compatible CSV through the internal immutable export service.
Base R/jsonlite verifies original and retry membership, all result/attempt/
submission/observation links, independent acceptance counts, complete nonuniform
category mappings and distributions, selected versus expected scores, leading-zero
IDs, unsuccessful null fields and minimal-capture paths. Original unsuccessful
rows and earlier immutable export snapshots remain available after retry.

```bash
uv run --offline --no-sync python scripts/grouped_lifecycle_r_fixture.py --phase persist --output /tmp/judgmentllm-grouped-lifecycle-r
uv run --offline --no-sync python scripts/grouped_lifecycle_r_fixture.py --phase export --output /tmp/judgmentllm-grouped-lifecycle-r
JUDGMENTLLM_R_STRICT=1 Rscript --vanilla examples/grouped_lifecycle_interoperability.R /tmp/judgmentllm-grouped-lifecycle-r
```

The default grouped producer includes the historical, synthetic Decisions and
OpenAI Decisions fixtures; this three-command pipeline remains complete. Only
the pytest generator uses `--historical-only`, composing historical persist,
OpenAI persist under `openai-decisions/`, historical export, and OpenAI export as
four separate processes with the existing 60-second phase limits. The OpenAI
inner CLI calls retain their 30-second limits. Both readers share the complete
byte-immutable tree, and the combined R consumer retains its 30-second limit and
all assertions, including exactly four OpenAI rubric/pairwise full/minimal variants.

All five earlier strict gates remain required. This sixth gate uses only base R
and jsonlite. At this stage installed-CLI lifecycle testing was assigned to
Subphase 5; the next section documents that implemented seventh gate.


## Subphase 5: installed-CLI lifecycle acceptance

A seventh required gate launches the installed `judgmentllm` console executable
for validation, planning, execution, status/listing, recovery, explicit subset
retry and immutable export. Preserve all six earlier strict gates. The fixture
uses independent processes for whole run operations and requires only base R
and jsonlite; it does not install processx, rubricLLM, pairwiseLLM or Stan.

```bash
uv run --offline --no-sync python scripts/cli_lifecycle_r_gate.py --output /tmp/judgmentllm-cli-lifecycle-r
```

Use a fresh output directory. The wrapper resolves the installed console beside
its Python interpreter and passes explicit absolute paths to R. It gives the
entire Rscript invocation 300 seconds. The equivalent R invocation takes the
output directory, installed executable, fixture Python, and helper path:

```bash
Rscript --vanilla examples/cli_lifecycle_interoperability.R OUT ABS_CONSOLE ABS_PYTHON ABS_HELPER
```

Each synchronous base-R `system2()` invocation writes stdout and stderr to
separate files. R independently validates one version-1 stdout control object,
every stderr diagnostic/progress JSONL record, and the process exit status.
This avoids platform-dependent stdout/stderr merging, especially on Windows.
Execution and export data are read from returned durable artifacts, not from
stdout result streams.

Small full/minimal independent/grouped rubric and pairwise fixtures retain
leading-zero character IDs, original/reversed presentations, nonuniform category
mappings, complete probabilities, selected/modal/expected distinctions, missing
values and all attempts. Grouped failed-member retries retain unsuccessful
originals and use one durable retry operation per original request. Reusing an
operation cannot create another attempt; conflicting reuse and unapproved
completed-task selection fail. Independent ledger reads verify acceptance counts
rather than infer duplicate safety from result counts.

The accepted-but-unavailable fixture recovers the original observation when
retrieval becomes available. A separate real-process termination fixture waits
for one committed result and a later durable submitting boundary, terminates
the actual owner, then inspects/resumes/exports in new processes. Authoritative
nonacceptance does not fabricate a result or create missing retry authority.
Hard termination need not emit a final control envelope. POSIX graceful SIGINT
and portable cancellation-boundary tests cover handled exit 130 separately.

The helper writes synthetic fixture inputs and inspects independent SQLite
records. It does not perform lifecycle operations in place of the executable.
Expensive fault-window matrices and scale tests remain Python regressions;
the R gate does not wait out synthetic long delays or run scale qualification.
Missing executable/Rscript/jsonlite or failed assertions fail required acceptance.
Run the installed CLI lifecycle with the strict R lane on Linux/Python 3.11
and on affected platforms when the process contract changes.


## Proposed Milestone 3 usage and evidence joins (proposed, not implemented)

See the [consolidated assessment output design](assessment-output-design.md)
for explicit future version-2 RunSpec/renderer controls, unchanged normalized
result schema 1, linked request/submission/observation usage and authorized
reasoning records, streaming companion exports and R join/aggregation rules.
Existing columns, frozen records, identities and missing-value semantics in
this document remain implemented contracts. New sidecars require their own
typed versions and deterministic offline Python/CLI-to-R acceptance; grouped
requests cannot multiply token usage or duplicate reasoning by trait. Any
internal persistence revision requires deliberate compatibility handling, not
implicit mutation/migration of an existing registry. Credential diagnostics
never add credential values or private identities to assessment evidence.


The proposed `ProviderObservationMetadata` sidecar version 1 is exported once
per provider observation, including observations with null usage. Usage exports
include this canonical JSONL/CSV or R-compatible audit companion and identify it
through nullable `EvidenceManifest.observation_file` (`ExportFile` path/hash/
length); absent legacy metadata remains unavailable. Retain `requested_order`
(`together|scores_first|explanations_first|null`, null for pairwise),
`observed_key_order` (original emitted root key list or null), `member_key_orders`
(a list of `{array, index, trait_id|null, keys|null}` records for per-entry order),
`order_adherence` (`adherent|mismatch|unknown`), `order_evidence`
(`raw_output_text|raw_tokens|reassembled_stream|unavailable`) and nullable safe
`unknown_reason`.

CSV root/member key lists use JSON cells, and unavailable order uses explicit
missing values rather than an empty list or inferred sorted order. Import IDs
as character and recover nested values with `jsonlite`. Use the existing
run/request/attempt/submission/observation bridge for joins to assessment rows,
without duplicating observation metadata across grouped traits. Deterministic R
acceptance covers adherent, mismatched and unknown root/member order under
full/minimal capture; minimal retains only safely observable nonsensitive fields
under the authoritative retention policy. Public metadata retains only
allowlisted contract key names and known trait IDs. Unsafe keys produce a null
affected sequence, unknown adherence and `unknown_reason: unsafe_key_names`;
unknown trait IDs become null with stable indices and content-free counts. R
fixtures must verify those nulls and codes without retaining arbitrary names.
Order mismatch remains diagnostic and does not alter valid scores, retry authority or normalized-result/R outcome
semantics. Visible order is not evidence of internal model reasoning order.


## Phase 5A OpenAI adapter acceptance

Required deterministic fixtures exercise actual pinned-SDK HTTP transports through
production preparation and durable execution for both OpenAI generative endpoints.
Existing result exports and evidence readers feed R assertions for character IDs,
category mappings, original/presented pair orientation, unsuccessful attempts,
nullable usage, and grouped result-to-physical-usage joins. Companion usage and
reasoning export interfaces remain Phase 6. None of these tests contacts OpenAI.


The same required execution gate also consumes additive assessment diagnostics
from new OpenAI receipts and separately reopened read-only inspections. It checks
identity joins, fixed parser codes, exact text hash/length, full versus minimal
retention, missing historical metadata, and exclusion of text from serialized
inspection metadata. Synthetic malformed assessments remain invalid; their
protected text is retained only for full capture. Existing result rows, complete
category coding, leading-zero IDs, pair orientation, missing values and physical
usage aggregation remain independently asserted. These fixture sidecars are test
artifacts, not Phase 6 companion export interfaces or live qualification evidence.


## Phase 5B Anthropic adapter acceptance

The existing required execution gate now also generates Anthropic rubric and
pairwise outputs through the actual pinned SDK with a simulated HTTP response.
R/jsonlite checks full and minimal capture, character IDs with leading zeros,
multiple traits, selected categorical scores with null expected scores and
distributions, original/presented orientation, unsuccessful grouped siblings,
explicit retry attempts, physical observations and durable diagnostic links.
Known uncached/cache creation/read counters and missing usage remain distinct;
totals stay null. Read-only reopened diagnostics retain their original identity
and never expose assessment text in serialized metadata. The R checks use the
existing pipeline and synthetic provider outputs.

## Phase 5C Gemini Developer adapter acceptance

The same execution gate adds actual pinned google-genai SDK execution through
synthetic HTTP. Python creates full/minimal rubric and reversed pairwise records,
an invalid grouped sibling and an explicit subset retry, then reopens immutable
evidence and exports. R checks character IDs, all attempts, category mappings,
null probabilities/expected values, original/presented order and observation
joins. Usage preserves prompt/candidate/thinking/cache/total classes once per
physical observation and missing counters as null. Diagnostic 3 keeps safe finish
reasons and full versus hash-only assessment capture; thought text has no retained
artifact. No result/export columns or Phase 6 APIs change. Run the strict R
lane for these exports.


## Phase 5D1 Vertex adapter acceptance

The existing strict execution gate adds actual pinned Vertex SDK transport with
synthetic authorization and blocked sockets. Python persists/reopens full/minimal
rubric/pairwise runs, grouped invalid siblings and authorized subset retries.
R checks character IDs, mappings, every attempt, original/presented orientation,
null probabilities/expected scores, once-per-observation Vertex usage and
independent diagnostic4 identity/retention joins. No result/export column or
Phase6 interface changes. Missing dependencies fail the strict R lane. The
fixtures use synthetic credentials and offline transport.


## Phase 5D3 Vertex production promotion acceptance

The same strict execution gate now adds eight actual pinned-SDK synthetic
production runs: ADC/API-key × full/minimal × rubric/forced-choice. Private test
copies of the two reviewed profiles use distinct synthetic project/mode route
hashes; no real project identifier or credential is read. `auto` selects native
JSON Schema, one physical call is retained per run, and recovery makes no new
call. R consumes reopened Python results, receipts, frozen transport and
inspection metadata. It checks both original qualification-source/report
identities, route separation, leading-zero IDs, nonuniform mappings, categorical
score semantics, reversed presentation, null probabilities/usage and full/minimal
retention without serialized assessment or reasoning text. Keep the historical
fixtures in scope.

## Issue #38 positional CJ wire acceptance

The existing export gate now also generates the exact offline presentation
examples and imports `presentation/presentation_pairwise_r.csv`. Python validates
revision-2 aliases before normalizing; R independently checks leading-zero
original IDs, all three occurrence/attempt identities, forward/reversed presented
orders, original winner `001`, winner position, explanation missingness and absent
probabilities. No columns or score/probability semantics change. Historical
original-ID wire contracts remain covered by the original fixtures and genuine
pre-change recovery store. Missing R/jsonlite fails the strict R lane. See [revision compatibility](renderer-revision-2.md).

The execution gate also checks that historical Vertex promotion profiles retain
their original 2.34.0 SDK scope, feature sets and qualification evidence. Newly
prepared revision-2 requests on SDK 3.5.0 use unqualified text with unknown
native support across both synthetic authentication modes. R checks the exact
SDK and wire revision, requested native mechanism and text selection separately
from the historical profile metadata. Historical native execution uses the
original SDK in its own compatibility checks.

## Issue #39 PR1 service-policy acceptance

The strict R lane includes the new provider fixture exports, which
retain requested `tier` and unchanged result/CSV schemas; companion service-tier
observations remain once per physical response and preserve declared account,
requested/wire/reported tier, unknowns and policy version. R consumes actual
Python/SDK-generated evidence after independent reopening. No tier inference
from model families, account labels, or Standard native qualification is allowed.
See [service-policy compatibility](service-tiers.md).

## Issue #39 PR2-A reasoning provenance

The existing generation gate additionally reopens three separately persisted
V3 Python-generated records: omitted effort, explicit effort `none`, and `none`
with `temperature: 0.2`. R/jsonlite checks sparse controls, unchanged output
limits, distinct requested-setting/request identities and fixture-versus-live
evidence. The six historical generation records and normalized CSV columns are
unchanged. The strict R fixtures make no live provider call or
private reasoning text enters these fixtures.

## Issue #39 PR2-B original study

The serial
`tests/test_study_r.py` check executes guarded synthetic requests through the
actual pinned OpenAI SDK and shared engine, then consumes Python-generated
JSONL, canonical CSV and R-compatible CSV in
`examples/study-native/check_exports.R`. Its 26 rows cover grouped explanations,
terminal invalid grouped assessments, forward/reversed holistic CJ, exact
category mappings, original attempt identities and missing probabilities.
Four physical receipts remain four usage records despite grouped trait rows.
The generation gate retains explicit-control and omission provenance; the study
fixture verifies omission of optional controls. Existing gates still cover
leading-zero IDs, complete probabilities and mappings. No normalized/result/R
column or schema version changes. Missing Rscript/jsonlite fails the strict R lane.

## Issue #39 PR2-C control acceptance

The additional serial study test generates actual guarded SDK observations for
omitted/explicit effort and omitted/explicit temperature, then checks 27 rows and
five physical receipts in `examples/study-native/check_control_exports.R`. Invalid
grouped results, exact category mappings, missing probabilities/expectations,
attempt identity joins, full/minimal capture and both CJ orientations remain
explicit. Requested controls and frozen reasoning policies stay safe provenance;
grouped assessment rows do not multiply physical usage. The original study R
checker retains the leading-zero IDs and complete probability fixtures. No normalized export column is added.

The operational launch additionally executes a bounded synthetic SDK handoff,
exports its paused run through the existing exporters and imports those actual
files in strict R/jsonlite. The fixture checks 12 grouped trait rows against one
physical reservation, original request/attempt identities, complete category
mappings and absent fabricated probabilities. No normalized CSV/JSONL/R schema changes.

## M5 PR2 native batch

Before verifying a named Batch audit, query the selected executable with
`installed-identity --json`. Require exit `0`, the expected versions in the
control envelope and identity record, the reviewed package payload digest, and
support for the saved audit's schema under the named-verification protocol.
Then invoke `results provenance --bundle-id` on that same executable and check
its outcome for the original store and bundle. Keep the distribution audit
with the reviewed wheel to link the payload digest to its source commit and
wheel SHA-256. [Installed backend identity](cli-spec.md#installed-backend-identity)

The existing seventh strict gate sources `examples/batch_cli_interoperability.R`.
R launches installed separate CLI processes outside the checkout for prepare,
submit, status, partial collect, resume/recovery and export. It checks envelopes,
artifact bytes and JSON-cell companions, leading-zero IDs, pair orientations,
missing values and exactly-once physical usage. The terminal two-row fixture
proves a success with 7 input/3 output tokens and an explicitly cancelled sibling
after late cancellation; missing sibling evidence stays unresolved. Full/minimal
and error-only fixtures remain synthetic and offline. The wrapper deadline was
180 seconds during PR2. Run the installed lifecycle as part of the strict R
lane and exercise source-process correctness on affected native platforms.
[Native-batch contracts and qualification boundaries](native-batch.md)

For prepared pairwise runs, read `batch crosswalk --json` with jsonlite before
submission. Keep `pair_uid` and `trait_id` as character keys in the R schedule.
Use `presented_order` for position aliases and the returned `attempt_id` or
`member_key` to join later results or Batch audit evidence. Several committed
attempts can refer to the same occurrence. The focused installed-console check
reads the version-1 crosswalk at zero results with minimal capture.

Save the crosswalk's `data.source_manifest_sha256` as a character string. On
each plain `batch status --json` read, compare that saved value with the
response's `data.source_manifest_sha256` as well as checking `run_id`. Pending
and locally stopped observations carry the same seal for the same preparation.
A missing seal in an older response leaves the preparation identity unverified.

Use `batch crosswalk --file --json` when reading membership through a bounded
control channel. Check the run ID, the original seal and the
[file and row versions](data-contracts.md#file-backed-batch-occurrence-crosswalk),
then verify exact file bytes and stream rows with `jsonlite::stream_in()`.
When importing a saved Batch audit, pass its `--bundle-id` and compare the
returned audit identity and cut before joining results by attempt ID.
The installed regression streams an oversized synthetic crosswalk (over 8 MiB
across at least three R pages) at a saved zero-result cut with source files
removed. It checks the file-backed contract, not large-run preparation speed.


### Streaming Batch collection progress

A client launching `batch collect --json --progress-jsonl` on POSIX can
drain its stderr pipe while the process runs and consume the single stdout
envelope separately. Recognize `schema_version == 1` and
`event == "batch_progress"`, then check the exact field names, allowed enum
values and numeric bounds in the [CLI contract](cli-spec.md#batch-collection-progress)
before displaying a frame. Treat the process invocation as the correlation
scope. Use the final control envelope for the run ID, store, outcome and
durable recovery information.

`batch prepare --json --progress-jsonl` uses the same framing with
`mode == "prepare"` and the [preparation stage values](cli-spec.md#batch-preparation-progress).
Use `prepared` to display locally sealed preparation. Provider dispatch is
a separate invocation. Collect-only consumers may ignore the new mode.

`run --json --progress-jsonl` also uses this framing for ordinary OpenAI
Decisions rubric live and grouped managed bulk-live execution. Recognize
`event == "live_progress"` and `mode == "live"`, then validate the
[live fields and stages](cli-spec.md#decisions-live-progress).
Use the first `executing` to show entry to local execution after durable
preparation. Later `executing` frames can update grouped bulk-live counts.
Use the final stdout envelope and exit for the outcome and original run
identity. To opt in alongside a scoring receipt, run the same executable with
`--capabilities` first. On exit 0, require a JSON array containing
`openai-decisions-grouped-rubric-scoring-receipt-progress-v1` and an ordinary
V4 OpenAI Decisions rubric configuration with automatic request grouping in
`live` or `bulk_live`. Then pass both `--scoring-receipt` and
`--progress-jsonl`. Without the capability, use the quiet receipt invocation.

For a bound OpenAI Decisions rubric prepared with automatic request grouping in
`live` or `bulk_live`, look for
`openai-decisions-grouped-rubric-bound-start-progress-v1` in the same executable's
successful capability probe. Add `--progress-jsonl` to the existing
`runs start --json` invocation with the saved run ID and store and, if supplied,
the original seal. Display the same validated `live_progress` frames. Use the
stdout envelope and exit status for the outcome and the existing bound recovery
procedure if the envelope is lost. When the capability is absent, use the same
start invocation with `--json` alone.

Stderr must be a POSIX pipe for these advisory frames. A launcher can expose
a socket pair as captured stderr. If it does, route stderr through a POSIX
pipe and keep stdout and the command's exit status separate.

Read bounded chunks and keep at most 511 bytes of a candidate line before
its LF. Discard overlong lines through their delimiter, and ignore malformed,
unknown or other event types for progress rendering. Render from the validated
fields and keep only the latest displayed snapshot. Never display subprocess
stderr verbatim. A missing frame needs no extra poll or retry. Drain both
streams and check the original process exit.

## M5 PR3 OpenAI Batch acceptance

The optional protocol ID `openai-responses-original-wave-wait-v1` advertises
advancing original OpenAI waves in one installed CLI invocation.
Use `batch collect --wait --advance-waves --json` only when starting or continuing
work is intended. Keep the saved run and store across subprocesses. The final
JSON stdout envelope, exit codes, per-job original receipts, and saved audit
companions use the existing contracts. Treat exit 3 as recoverable/incomplete
and read current state with local `batch status`. The existing `--wait`
continues to collect accepted jobs only.

For the expanded ordinary Responses envelope, require
`openai-responses-study-batch-capacity-v1` from the same installed executable
used for prepare, submit, collect, retry and offline export. Pin a build that
has passed the package's installed workflow checks. Pass optional
`--max-job-requests`, `--max-job-input-bytes`, `--queue-input-tokens` and
`--queue-utilization-percent` at preparation. When a user requests a long
collect-only operation, pass `--wait --wait-seconds` and allow the subprocess
deadline to cover that operation and its cleanup. Use `--advance-waves`
only with intent to submit eligible original jobs.

Read `data.openai_capacity` for the effective job envelope and quota source.
The `original_jobs` page reports submitted and locally recorded member evidence.
For another page use the returned `next_job_ordinal` with
`batch status --original-job-offset`. Consume the named audit for the full
scientific cut. Keep the original run, store, named bundle and retry ID in
the R handle. A V3 retry can register and advance under `--wait-seconds`;
keep the same request UID set across invocations. Portable selections can
span more than one original job and exceed the old 16,384-UID file limit on
these seals. Preserve the historical backend compatibility entries and use
the existing contracts when the new capability is absent.

Verify installed rubricLLM grouped scores and explanations, per-assessment
coverage, and the original and cumulative named cuts. Verify installed
pairwiseLLM fixed judgments, original/presented order and repeated occurrences,
and the same two cut types. Both packages must reconcile usage by physical
observation, preserve attempt lineage, and reopen saved cuts without a
credential. These are downstream adoption checks for the selected backend build.

For a saved V2 audit, invoke `results provenance --bundle-id BUNDLE_ID --json`
with the original run and store, then use the returned manifest after a
successful exit. The backend verifies original identities at the saved cut.
R can read the same manifest and companions with jsonlite, including null
evidence for unresolved members. Ordinary result exports remain available
through `results export`. [Saved audit verification](native-batch.md#verify-a-saved-openai-batch-audit)

OpenAI audit/report 2 preserves normalized JSONL/CSV/R schema 1, original/presented IDs, nonuniform ordinal mappings, null unreported probabilities/costs and usage once per physical member. PR3 extended the seventh installed R-driven CLI gate with small Responses/full/grouped-rubric and Chat/minimal/reversed-pair cases, retaining all seven gates, PR2 probability fixtures and the then-current 180-second wrapper deadline. Heavy restart/pressure campaigns remain Python tests. [Acceptance contract](native-batch.md#acceptance-and-later-gates).

The Responses study regression uses the installed CLI approval and receipt-backed
controls with synthetic transport. The same R consumer reads the resulting
grouped scores and explanations. The private approval and sender records stay
in the store, and the audit and normalized export schemas retain their existing
versions. [Installed CLI contract](cli-spec.md#openai-responses-study-admission)

For pairwiseLLM P4, explicitly submit the prepared comparative run through
ordinary `batch submit` with the configured credential. Save the version-1
envelope's `data.create_receipt` and `data.source_manifest_sha256`. Match the
receipt's `instance_id` and `remote_id` to `operations.jsonl` and `jobs.jsonl`
when consuming a saved audit. Call `batch collect` (optionally with bounded
wait) or `batch resume` on the same ordinary run with the original credential.
For a historical sealed job, use the original `--openai-keyring-seal` for remote
reads. Ordinary submit can recover its original create receipt locally.
Check the version-1 envelope, expected command, run ID, store and
`data.source_manifest_sha256`. Exit 3 with `partial_completion` is a recoverable
outcome. Retain the original reference and use the CLI's wait controls within
the caller's subprocess deadline.
[Ordinary submit and receipt](cli-spec.md#ordinary-openai-responses-comparative-submit)

At a partial or settled cut, verify the published V2
`results provenance` bundle and its existing crosswalk together with
[`batch result-cut`](cli-spec.md#verify-a-comparative-batch-result-cut).
Save that result-cut reference separately from the preparation or submission
reference. Pin the same verified installed payload and exact manifest digest
when reopening it. If the crosswalk needs to be exported, use
`batch crosswalk --file --bundle-id` with an explicit separate `--destination`.
Join `results.jsonl`
and `results_r.csv` to the crosswalk by run and attempt ID. Join `members.jsonl`
by run and `preparation.member_key` to retain physical member provenance and null
evidence for unread members. The `jobs.jsonl` and `operations.jsonl` companions
carry the accepted job ID and screened upload and create receipts. Keep IDs as
character strings. The crosswalk
includes every committed comparison, including reversals and intentional
repeats. Canonical and R results include the explicit winner for complete rows.
The #39 winner-only schema leaves probability and confidence fields missing.
The installed synthetic fixture verifies the ordinary submit receipt and
result joins with R/jsonlite. The sealed qualification fixture also checks
pending and row-limited collection, fresh-process recovery from the original
receipt and replay of the partial audit after settlement.
[OpenAI comparative Batch scope](native-batch.md#receipt-backed-comparative-collection)

### Ordinary Responses direct rubric acceptance

The [installed CLI/R gate](../tests/test_openai_direct_batch_cli.py) covers
grouped Luna with medium reasoning and explanations first, and independent
Terra with high/pro reasoning and scores first. Both use strict native output,
cache OFF and two scored exemplars. R/jsonlite consumes the returned create
receipt and the canonical and CSV companions from an explicitly verified V2
cut. It joins the original job, attempt and request IDs and checks categorical
scores, explanations, missing probabilities and one physical usage record.

Save the original store, run ID, manifest seal and create proof together.
Call `batch create-proof` without credentials, then pass the saved
`create_proof_sha256` as an expected proof on collection. Verify the digest
echo before attaching a locally saved receipt to a collection outcome.
Named V2 audit verification selects a result cut.
[Original OpenAI create proof](cli-spec.md#original-openai-batch-create-proof)

### Ordinary Responses multi-job result acceptance

The installed CLI exposes the original per-job acceptance identities under
`data.original_jobs`. Save the run ID, original store, manifest seal and a
named provenance audit ID. Use that audit's result, job and member companions
for one consistent cut. A partial cut can have prepared members with no
receipt or result. Join by attempt and member identity across jobs. Sum usage
from physical member receipts once per observation. Normalized results can
contain several rubric traits for one physical request.

The [R/jsonlite smoke](../tests/fixtures/openai_original_waves.R) reads actual
partial and final installed-CLI exports in a fresh R process. It checks
leading-zero IDs, complete score maps and null probabilities, outcome lineage
and once-only usage across both original jobs.

### Retry eligible OpenAI Responses Batch requests

Keep the store, run, original manifest seal and the original settled audit
bundle. Use `batch retry --inspect --json` to read eligibility. Keep
`request_uid`, `task_ids`, `original_attempt_id` and `member_key` as
character values. Record one retry ID before invoking the same command with
`--retry-id` and your explicit UID selection, if any. On exit 3, retain the
same retry ID, original bundle and selection for reconciliation.
Check `judgmentllm --capabilities` for `openai-responses-wave-retry-v1` before
dispatching retry for an original wave run. Save the named audit after all
original jobs settle.
One retry ID can select eligible requests across original jobs. A selection
that exceeds a single job's saved limits is split into ordered jobs. On each
wave, collect accepted jobs on the same run, then repeat the original retry
command to advance. Preserve the retry ID and selection until collection
settles. Exit 2 with `retry_account_unverified` requires the original
credential. The provenance bundle retains the individual accepted job receipts.
[Installed retry command](cli-spec.md#retry-eligible-openai-responses-batch-failures)

Read a newly published named V2 bundle to get both scientific attempts.
Join results by run and attempt ID. Join retry members to the original
physical request by `request_uid` and preserve `parent_receipt_sha256`.
The comparative file crosswalk retains both attempts with the same pair
and presentation order. Count provider-reported usage once per
`evidence.identity.observation_id` in `members.jsonl`. Keep unavailable
usage and cost as missing values. Derive the analysis dataset using an
explicit outcome and attempt policy. The original named audit remains
available to reconstruct the pre-retry results.

### Pass explicit Batch retry selections from R

Both `pairwiseLLM` and `rubricLLM` can use one selector argument pair for
ordinary Responses or Messages Batch. Check the chosen executable for
`batch-retry-request-uid-file-v1` in `--capabilities` in addition to the
applicable provider capability. Write the eligible original `request_uid`
character vector to a private temporary file with `writeLines(uids, path,
useBytes = TRUE)`. Pass `c("--request-uid-file", path)` as two elements of
the launcher argument vector. Apply the same [file grammar and bounds](cli-spec.md#select-batch-retry-requests-from-a-file)
on every platform. This also works with offline `batch retry --inspect`.

Keep the original bundle, retry ID, and selected character vector for explicit
replay. The launcher can remove its temporary file when the process exits
and recreate it from the same UIDs for another invocation. Omit both selectors
only when all eligible original requests are intended. For a backend without
the file capability, use repeated `--request-uid` only for a selection that
fits the platform's launch limit, or require an updated backend for that
explicit selection.

## M5 PR4 Anthropic Batch acceptance

The existing seventh installed gate also exercises a full-capture grouped
rubric and a minimal-capture pair through separate offline Anthropic CLI
processes. R reads partial and final audit 3 exports, verifies stable string
IDs, outcome and usage provenance, capture differences and the immutable
earlier cut. The installed gate retains the current 240-second wrapper deadline. The independent R consumer also reads the same Python-generated
exports in focused tests. [Anthropic acceptance contract](native-batch.md#anthropic-messages-batch-m5-pr4).

The Anthropic study admission regression also feeds audit 3 exports from
fresh installed CLI approval, submit and wait processes into this R consumer.
It checks full-capture Haiku 5.5 and minimal-capture Sonnet 5.5 using the
synthetic study policy and pinned SDK transport.

The ordinary Haiku fixture runs prepare, submit, collect and audit export in
fresh installed processes with a configured synthetic key. R/jsonlite reads
the original job receipt, one #39 rubric result and its R CSV and physical
usage companion. It verifies the leading-zero run ID, original item and trait,
attempt, category, missing probabilities and once-per-member usage.
[Ordinary Haiku fixture](../tests/test_anthropic_ordinary_haiku_batch.py)

The bounded Haiku direct rubric fixture also covers grouped and independent
scoring, every explanation order, and omitted and explicit reasoning. The
shared R/jsonlite consumer verifies the original receipt and proof echo across
partial collection and fresh-process resume. It checks the named audit's
canonical and R CSV rows, including categorical mappings, explanation text,
missing probabilities and one physical usage record for each request.
[Bounded direct rubric fixture](../tests/test_anthropic_ordinary_sonnet_batch.py)

The ordinary Sonnet fixture uses the same installed process boundary for a
grouped 12-trait direct rubric and an independent score-only rubric. It reopens
the original receipt offline after submit interruption and verifies its
commitment through a bounded partial collect and a fresh resume. R/jsonlite
checks that both outcomes echo the saved commitment, joins the exact receipt,
shard and submission IDs to the named audit, and verifies string IDs, scores,
explanations, missingness and one usage record per physical request in the
resulting canonical JSONL, R CSV and audit evidence.
[Ordinary Sonnet fixture](../tests/test_anthropic_ordinary_sonnet_batch.py)

The Anthropic native comparative check uses the original #39 criteria with
both presentations and an intentional repeat. After a bounded partial wait
and fresh-process recovery, R/jsonlite streams the saved audit's file-backed
crosswalk and joins it to schema-1 JSONL, R CSV and audit 3 member usage.
The joins preserve leading-zero IDs, explicit winners, missing probabilities
and confidence, and unsuccessful attempts with missing scores.
[Comparative fixture](../tests/test_anthropic_comparative_batch_cli.py)

The ordinary public comparative fixture uses separate CLI processes on
both exact Messages models with a configured synthetic key. With a
non-editable wheel, it pins the installed reader and reopens named partial
and final cuts with `batch result-cut`. If the submission reply is lost, use
the original preparation seal with `batch create-proof --json`. Read
`data.acceptance.create_receipt` and save `data.create_proof_sha256` when
`data.state` is `accepted`. The fixture does this offline before projection
and binds collection and resume to the saved commitment.
R/jsonlite checks the echoed commitment and original receipt, then joins the
verified crosswalk, canonical JSONL, R CSV and member usage by their original IDs.
The R CSV supplies presented `ID1` and `ID2` and the observed `better_id`
for `pairwiseLLM::build_bt_data()`. Keep the cut and crosswalk alongside
that derived table. Installed public R adoption and live qualification
have separate acceptance gates.
[Ordinary comparative fixture](../tests/test_anthropic_ordinary_comparative_batch.py)

### Read original Messages Batch waves

Save the manifest seal, per-shard create proofs and each named V3 provenance
cut for the original run. Join `members.jsonl` to `jobs.jsonl` by shard and
check the submission ID. Join normalized rows by run, request and attempt.
Prepared members without a receipt remain missing. Sum reported counters
once per physical observation, retaining null counters on failures and null
probabilities where Anthropic does not report them. For comparisons, keep
both original and presented order.

The [R/jsonlite fixture](../tests/fixtures/anthropic_original_waves.R) reads
the actual partial, reconciled and missing-member cuts. Pass the scoring kind
(`rubric` or `pairwise`) followed by the three audit manifest paths.

For original-only wave execution, require
`anthropic-messages-original-only-v1` in `judgmentllm --capabilities`.
Include `--original-only` on every `batch collect` and `batch resume`
argument vector, including advancing waits and fresh invocations after
interruption. An offline status read is a snapshot. The option checks for
registered retries under ownership on each pass and reports the last pass's
status from under that ownership. Treat exit 2 and its
`validation` envelope as a failed operation and keep the run and store.
[CLI contract](cli-spec.md#run-and-collect-original-anthropic-messages-waves)

For publication from that response, also require
`anthropic-messages-original-audit-v1`. Read the version-1
`data.original_audit`, reopen the V3 bundle by its exact `bundle_id`, and
verify the manifest file's SHA-256 against `audit_manifest_sha256` and
its source seal against the response. A prepared run with no accepted
job supplies no audit reference. Stop publication if the reference is
absent or verification fails. A partial cut can have zero result rows.
When `data.collection.codes` includes `original_wave_create_recovery_required`,
the partial response carries the verified acceptance proof for recovery.
Wait for a later guarded response with a named audit before publishing results.

### Read a verified Messages Batch rubric schedule

Pass the saved original seal, audit bundle ID and audit manifest digest to
`batch rubric-schedule`. Use `--include-retries` when the saved V3 wave audit
includes retry jobs. Read the schedule JSONL from `artifacts.rubric_schedule`
and the named companions from `data.audit_manifest`. The exported schedule
keeps every original assessment, including assessments whose entire job is
missing at the cut. Join results on `task_id` and `request_uid`, and join each
result's `attempt_id` to its physical audit member. Count original planned
requests by distinct schedule `request_uid`. Sum reported usage once per
observation from `members.jsonl`, retaining null counts on failures. The
[installed fixture](../tests/test_anthropic_wave_rubric_schedule.py) checks
these joins in R/jsonlite for partial and settled original and combined cuts.

### Read Anthropic Messages Batch retry evidence

Check for `anthropic-messages-study-capacity-v1` in an installed backend
that supports the expanded contract. Follow `data.anthropic_capacity.next_job_ordinal`
with `batch status --original-job-offset` and keep the aggregate counts
from the status envelope. Reuse the original named cut and any selection file
when restarting a study retry wait. `verified_expiration` and
`verified_server_error` are eligible on study seals. The latter requires a
screened, attributable provider server error.
Check for `anthropic-messages-expiration-retry-v1` when reading older seals. The CLI retry workflow uses the original run and original
V3 audit bundle, a stable retry ID, and an optional physical request UID
[selection](#pass-explicit-batch-retry-selections-from-r). Ordinary collection
reads the accepted follow-up job on that
run. When capabilities include `anthropic-messages-wave-retry-wait-v1`,
repeat the exact registered multi-job retry with `--wait-seconds` to
collect and advance it. On expanded wave seals (over 4 MiB encoded input
per job), an explicitly selected and registered one-job retry can use the
same wait. A partial exit can include the last accepted
receipt while results remain pending. Use a newly named V3 bundle for
both attempts. Preserve string IDs,
join results by run and attempt IDs, and count usage from `members.jsonl`
once per physical observation ID. Comparative crosswalks preserve both
attempts and the original presentation. The named original audit can
still be opened using its original bundle ID.
[Installed retry command](cli-spec.md#retry-eligible-anthropic-messages-batch-expirations)

### Join screened original Batch terminal outcomes

Call [`batch terminal-outcomes`](cli-spec.md#export-original-batch-terminal-outcomes)
with the same run, original seal, bundle ID and named manifest SHA-256 as the
saved audit. Supply an existing destination outside the execution store.
Check the successful command result, the saved cut identity, and
`data$terminal_outcomes_version`. Verify the bytes at
`artifacts$terminal_outcomes` against `data$file$byte_length` and
`data$file$sha256` before parsing JSONL. Use `tools::sha256sum()` where
available or another SHA-256 file reader. Parse each line with
`jsonlite::fromJSON(..., simplifyVector = FALSE)` and check `data$row_count`.
An empty file has a row count of zero.

Join by character request and attempt IDs. Keep provider fields nullable.
Provider codes are strings for OpenAI and Anthropic and integers for Gemini
Developer. Present `judgmentllm_diagnostic` as a local label alongside the
provider's structured code. Use the schedule or crosswalk for planned
unresolved members and the retry inspector for eligibility.

## Reopen a settled direct rubric Batch audit from R

For ordinary OpenAI Responses or Anthropic Messages rubric Batch, pass
`--publish-settled-cut` and the original `--expected-create-proof-sha256`
on collection. When `data.settled_cut` appears, save it with the original
run and store. In a fresh process, call `results provenance` with the saved
`bundle_id` as `--bundle-id` and `audit_manifest_sha256` as
`--settled-audit-sha256`. Compare the returned `data.settled_cut` with the
saved identity and use the verified manifest to read the existing result and
usage companions. Use an explicit `--bundle-id` alone for a historical read.

The installed Terra and Haiku fixtures consume these verified companions
with R/jsonlite. They exercise a partial collection before publication and
reopen the settled audit without provider credentials.
[CLI contract](cli-spec.md#settled-direct-rubric-batch-audit)

## Gemini Developer Batch synthetic acceptance

For one accepted configured direct rubric job sealed as V16, V18 or V19,
use the [verified rubric schedule](cli-spec.md#verify-an-original-rubric-batch-schedule)
to reopen a selected V4 cut. Pass the original preparation seal and the
exact bundle ID and manifest digest from the saved cut. The response gives
the schedule and the verified V4 manifest for that same cut. The R reader
can consume the existing audit reader's normalized results and member
usage in the same operation, checking the consumed files against the
manifest. For a saved final named Gemini cut, pass `--require-settled`.
Reopening a historical cut uses only local evidence and leaves its
planned denominator available even when the cut contains zero results.

The installed CLI/R lifecycle check includes grouped full-capture and
reversed-pair minimal-capture V16 cases. Separate installed-console processes
exercise the private synthetic fixture. R reads partial and completed audit V4
exports and checks stable IDs, original and presented order, mappings, missing
values, once-per-member usage and the earlier immutable cut. Run this check for
affected contracts through the [R verification lane](testing-guide.md#verify-affected-contracts).
The installed lifecycle check retains its 240-second deadline.

The focused Issue #39 Gemini Batch test also reads actual native-schema
grouped explanation exports from the installed console fixture with explicit
`medium` thinking and `explanations_first` on `gemini-3.8-flash`. R/jsonlite
checks ordered character labels, separate numeric codes, one physical usage
record for twelve trait rows, reported zero thinking tokens, attempt and request
joins, and missing probabilities and expected scores. The synthetic fixture
returns the explanation array in reverse trait order to exercise matching by
ID. Provider-returned order remains unverified.

The installed Gemini comparative fixture uses all 13 original #39 criteria in
both orientations plus a repeat, including a run with explicit `minimal`
thinking on `gemini-3.5-flash-lite`. R/jsonlite joins the crosswalk, canonical
JSONL, lossless CSV and member evidence by attempt. It checks stable IDs,
presented winners, invalid and errored outcomes, missing probabilities and
confidence, and usage once per physical member across both jobs.
[Comparative fixture](../tests/test_gemini_comparative_batch_cli.py)

The configured-credential check uses an installed CLI for one sealed V16
job per run. Its single-job comparison includes all 13 original criteria and
two reversed presentations. R reads canonical JSONL, the R CSV and member
evidence. The fixture exercises explicit thinking for winner-only comparisons
and grouped rubric scoring with explanations first. A keyed provider error
retains its outcome and missing usage. Grouped rubric scoring joins explanations
by trait ID and records usage once for the physical member. Audit reopen and
export use the same credential-free interface.

## Checking a Decisions route before prepare

Use the same installed executable for `plan --config FILE --preparation-binding
--json` and `runs prepare`. Require exit 0, envelope version 1, command `plan`,
status `ok`, and `data$preparation_binding$binding_version` equal to `1L` when
decoded with `jsonlite::fromJSON(..., simplifyVector = FALSE)`. Compare the
binding's provider and endpoint strings to the intended route before saving
caller-side preparation intent. For Gemini comparative work, the
values must be `gemini` and `decisions`. Require a 64-character lowercase
hexadecimal `config_sha256` and pass it together with those expected route
strings as the three `runs prepare` expectation options.

Keep the run ID as a string. If the initial capture differs from the expected
route or digest, prepare returns exit 2 with category `validation` before
reserving the run ID. After this refusal, use a corrected plan and the same
unused run ID, store, and preparation identity.

A later source-integrity error returns exit 1 with category `execution` and
can leave a reserved run in `created` without a seal. Keep the original record
and query `runs status` on the original store.
If the reply is lost or the outcome is uncertain, reconcile via
`runs preparation-proof` with the saved identity. A reserved ID remains taken
when the proof reports a missing seal. Require the existing proof and match the
occurrence schedule before start. The installed CLI test passes the public
plan, error, and proof envelopes through an actual R/jsonlite process.
[CLI commands](cli-spec.md#verify-the-route-before-preparing)

## Prepared-request inspection from installed R clients

Read `templates preview --prepared --json` with
`jsonlite::fromJSON(stdout, simplifyVector = FALSE)`. Check the envelope and
`prepared_request_preview_version` before inspecting `availability`. Use
`payload_text` for byte comparison. Parse it separately for display of the
provider request and native schema or questions. Keep IDs and category labels
as character strings, preserve ordered arrays, and use Decisions' committed
scale mappings and presented orientation. Decisions' `prompt_text`, when
present, is the retained display for each partition. UTF-8 encoding it
reproduces the bytes committed by `prompt`. Use `payload_text` for the
provider body, where shared input and question instructions are separate.
For OpenAI Responses native Batch
on `gpt-6.1-terra` or `gpt-6-luna`, `prompt_text` is the committed prompt and
the parsed body contains `text$format$schema`. Keep its property order, the
ordered traits and exemplar IDs. Compare the framed row commitment using run
ID `preview` and verify actual job/shard binding from the sealed preparation.
For Anthropic Messages, inspect `output_config$format$schema`. For Gemini
Developer native Batch, read the rubric or winner schema from
`generationConfig$responseJsonSchema` in the parsed body. Keep
`batch_choice$original_order` and `batch_choice$presented_order` in their
supplied order and map the aliases in `batch_choice$choice_aliases` by
presented position. The exact `pair_uid` identifies the scheduled occurrence.
[CLI contract](cli-spec.md#offline-prepared-request-preview)

For explicit OpenAI Responses or Anthropic Messages Batch preview, read the
optional request `cache` object only after checking its version and exact
preview availability. Preserve the character cohort and prefix digests and
keep missing token estimates as null. `matching_requests` counts physical
requests in this bounded preview. Use only the actual usage records for
cache read, write or inferred cost interpretation. Comparative native
preview keeps the original and presented choice positions distinct. See
[the cache preview contract](data-contracts.md#prepared-request-preview-v1).

## RubricLLM M6A study handoff (2026-12-04)

R scripts use the same explicit scoring, start, submit and eligible resume
commands as other installed CLI callers. For grouped OpenAI Decisions rubric
scoring, pass the original run ID and store to `runs start` or `runs resume`.
The grouped #39 bulk-live fixture exercises offline preparation and installed
start, then reads the canonical and physical evidence with R/jsonlite.
[Public execution and remaining adoption work](public-execution.md)

Offline R0 then R1 in the rubricLLM authoring/parity specification can proceed
alongside backend qualification. Gate A pins the reviewed merged wheel, source
commit, and supported CLI, JSON control, export and schema versions.
The [study qualification specification](study-qualification.md) defines Gate B,
including exact native previews, applicable parity and a bounded synthetic
pilot using the installed wheel and R package. The pilot exercises native
Batch with native structured outputs for the six generative models and live
Decisions scoring in both grouping forms, including managed `bulk_live` where
supported. Preserve mode, grouping, missing probability vectors and physical
usage and cost provenance. Continue applying the standing cross-language
acceptance tests and broader parity roadmap.
[Study handoff](rubricllm-study-handoff.md) ·
[R-package #115](https://github.com/shmercer/judgmentllm/issues/115)

### Reading the original scoring receipt

With a pinned backend that supports `run --json --scoring-receipt`, capture
the original exit status, stdout and stderr separately. Check the exit code
against the validated command outcome with `0` for `ok`, `3` for `partial`,
and `1`, `2`, or `130` for `error`. Preserve a valid exit-3 receipt and its
original run ID. Use the caller's original store and configuration alongside
the receipt. Reject a missing, malformed, incompatible or unsafe receipt with
a local protocol signal. A subsequent status query can recover current durable
state while the original invocation's outcome remains unknown.

Require one JSON object with unique keys, the exact field sets, supported
versions, types, bounds and outcome relationships in the
[receipt schema](data-contracts.md#original-scoring-receipt-v1). Treat fixed
values as protocol tokens only in their validated fields. A matching token in
a variable value or unrecognized output still goes through the credential
echo guard. Keep the credential environment isolated and raw streams private.
Use the typed command outcome for the saved handle and handle stderr
independently of scoring success.

<a id="reading-a-published-grouped-decisions-cut"></a>

### Reading a published Decisions cut

Use `results publish-decisions` as an explicit export step with the original run
ID and store. For independent scoring, prepare the run with an explicit
`execution.request_grouping.mode: single`. Save the returned
`data$handoff_sha256` with the handle. In a
fresh session, use `results open-decisions --handoff-sha256` with the saved
digest and check the exit status, command, schema versions and exact run ID.
The control envelope identifies the receipt file. Verify its SHA-256 against
the saved digest before decoding it. Then verify the exact provenance manifest
bytes against the SHA-256 and byte length in `receipt$provenance_manifest`
before parsing the manifest or using its file descriptors. Verify the exact
JSONL bytes against the result descriptor in the receipt and the question and
physical descriptors in the verified manifest. Parse those same verified bytes
with `jsonlite::fromJSON(..., simplifyVector = FALSE)`.

Keep all canonical rubric outcomes and each labeled probability distribution.
Use the question companion's task ID and physical identity to join results
with usage. Count `selected_usage` once per physical submission, preserving
null counters and cost. An independent run has one physical submission per
original question. The saved cut remains usable after the scoring process
exits. [Handoff contract](data-contracts.md#grouped-decisions-result-handoff-v1)

For a bound Gemini Developer rubric cut, require handoff version 3 and provenance
manifest version 4 with physical row version 4. Match the receipt's
`source_manifest_sha256` to the saved preparation seal and match all three
high-water marks in the receipt and manifest. Join by task and physical attempt
identity. Read `provider_expected_index`, `expected_value`,
`modal_category_label`, `modal_numeric_category_value` and `confidence`
individually. A provider's per-question confidence is a reported value.
Gemini's physical usage companion preserves reported values, with missing
counters and cost left null. For a definitive rejection, join the terminal
`errored` results using the physical attempt identity. The provider
observation and named answer are null. This contract is exercised by the installed
CLI and an R/jsonlite file consumer. The installed rubricLLM wrapper has
its own backend pin and reader acceptance.
[Gemini handoff contract](data-contracts.md#gemini-decisions-rubric-result-handoff-v3)
