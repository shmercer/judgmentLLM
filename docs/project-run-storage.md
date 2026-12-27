# Choose a run folder and reopen an original

With matching R packages and a JudgmentLLM backend that supports project
references, select a writable run location in your project. You can keep
authoring rubrics, criteria, responses and prompts in RStudio. Preparing a run
saves the exact requests and opens a local preview. Preparation and local
status make no provider requests.

## What is saved

JudgmentLLM writes a small reference and protective markers in the selected run
folder. It keeps the original request, results, usage and execution records in
private local storage for your account. The exact material retained depends on
the run’s capture settings. The project reference contains no assessment
content or credentials. It is useful on the computer where you prepared the
run. Copying it to another computer does not copy the original.

Keep the reference and reopen from the same folder during ordinary work. Use
`rubricLLM::list_scoring_runs()` or `pairwiseLLM::list_pairwise_runs()` to find
saved originals. In the CLI, `judgmentllm runs project-list` lists the local
bindings, including pending publications and retired originals. For versions
that used a direct run store, keep its original location and matching
installation.

## Recover the same run

If the folder is read-only, out of space, or has a conflicting reference, the
backend can report a saved preparation whose reference is still pending.
Check the local run list before repeating preparation. A same-input repeat
uses the same reserved original. For a moved folder, select the existing
original in local inventory. The CLI can attach another reference to an
explicitly selected original:

```sh
judgmentllm runs project-attach --store /path/to/new-view --run original-run-id --original saved-local-id
```

Use the actual run ID and local original identifier from the run list.
This only publishes a locator. An unavailable private original cannot be
reconstructed from its project reference.

Starting, submitting, advancing unsent jobs, or retrying may send data and incur
charges. Reading status, reopening locally, or recovering results from an
accepted Batch job with collect-only does not submit replacement work. If
acceptance is uncertain, keep the original and use its existing recovery
operation.

## Retain and share evidence

Private storage persists until deliberate deletion. Export the results and
verification receipt you intend to share. A verified detached export can be
opened separately and does not carry permission to continue execution. A
project reference is not a backup. If private records disappear, retain any
surviving reference while diagnosing the loss.

To delete private captured evidence deliberately, first verify the original run
and its seal. The CLI `runs project-delete` accepts the saved local original
identifier and expected seal. It checks for unresolved work and leaves a local
retirement record so the location cannot accidentally recreate the old run.
Deleting the project folder alone leaves the private evidence in place.
