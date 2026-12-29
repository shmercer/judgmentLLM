# Choose a run folder and reopen an original

Install the current verified JudgmentLLM backend for new managed runs from R.
When opening an earlier original, use the backend recorded with its saved
reference. An upgrade does not reseal the original or authorize another send.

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

Keep the reference and reopen from the same folder during ordinary work.
The selected project can have a group-writable parent. Its filesystem must
allow the application to create and verify local reference files. Sync tools
and shared or network volumes can change or remove references between calls.
The original remains in verified private local storage. For earlier versions
that used a direct run store, keep its recorded location and matching
installation.

An ordinary backend without managed execution support can still prepare an
eligible ordinary run in a fresh location. A registered or unavailable project
continues to require its original private storage. A failed lookup or a missing
reference cannot turn it into a new direct run.

After a folder is deleted, its filesystem number can be reused. On local
Linux ext4, JudgmentLLM records the folder creation time privately when
available so that an unrelated new location can be distinguished from a
move. Older records may lack that information. If the location is ambiguous,
check your saved runs before proceeding. Deleting a folder does not free
its saved run ID at that location.

Use `rubricLLM::list_scoring_runs()` or `pairwiseLLM::list_pairwise_runs()`
to find originals, including ones outside the default study folder. An
explicit `path` can select the former location of a missing project. The
list reports the backend `run_id`, the local `saved_original` identifier,
and a `recovery_path` when the original is available. Use that path with
`read_scoring_run()`, `pairwise_live_status()`, `pairwise_decisions_status()`,
or `pairwise_batch_status()`, as appropriate. In the CLI, `judgmentllm runs
project-list --json` lists private originals and their reference states.
Use `--limit` and the returned `next_cursor` for more pages.

## Recover the same run

If the folder is read-only, out of space, or has a conflicting reference, the
backend can report a saved preparation whose reference is still pending.
Check the local run list before repeating preparation. A same-input repeat
uses the same reserved original when the folder is unchanged. For a moved
folder, use the recovery path or select the original explicitly before
attaching the moved folder. The CLI can attach another reference to an
explicitly selected original:

```sh
judgmentllm runs project-attach --store /path/to/new-view --run original-run-id --original saved-local-id
```

Use the actual run ID and local original identifier from the run list.
This only publishes a locator. An unavailable private original cannot be
reconstructed from its project reference.
If a sealed original is unavailable, repeating preparation or requesting a
preparation identity leaves its private location untouched. Use the saved
original once its catalog is available.

Starting, submitting, advancing unsent jobs, or retrying may send data and incur
charges. Reading status, reopening locally, or recovering results from an
accepted Batch job with collect-only does not submit replacement work. If
acceptance is uncertain, keep the original and use its existing recovery
operation.

## Retain and share evidence

Private storage persists until deliberate deletion. Normally it is below the
operating system account's home folder on Linux and macOS, or LocalAppData
on Windows. The run list reports the private recovery path. The command
`runs storage --store PATH --run RUN_ID --json` reports free space on the
original's volume. Inventories report the bytes
retained for each available original. Capture settings control which
assessment evidence is retained. The original keeps the material required
for verification and recovery. Export the results and verification receipt
you intend to share. A verified detached export can be
opened separately and does not carry permission to continue execution. A
project reference is not a backup. If private records disappear, retain any
surviving reference while diagnosing the loss.

The software can detect prior work while any of its private records or durable
project references survives. If all private and public records are permanently
lost, it cannot establish whether that location was previously used. A new
preparation in that situation may belong to an experiment that already incurred
provider charges.

To delete private captured evidence deliberately, first verify the original run
and its seal. The CLI `runs project-delete` accepts the saved local original
identifier and expected seal. It checks for unresolved work and leaves a local
retirement record so the location cannot accidentally recreate the old run.
Deleting the project folder alone leaves the private evidence in place.
To deliberately use a retired location for a new original, archive or remove
its old reference and use `runs project-renew` with the retired original
identifier and seal. Preparation and any provider work still require their
usual explicit commands.
