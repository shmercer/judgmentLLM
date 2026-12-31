# Verification policy

## Standard verification

Every pull request to `main` runs **Standard verification** in GitHub Actions
on Ubuntu. Ruff, Pyright and documentation checks run before the test jobs.
Six Python 3.11 ordinary shards run alongside two Python 3.11 serial lanes and
the qualified Linux managed-runtime job. The ordinary shards use a deterministic
collection-time partition weighted by retained hosted per-case timings.
The profile uses Standard run 52877414916 and rounds observed costs to seconds.
It gives unprofiled tests a default weight so they join the same partition.
Each ordinary shard uses four pytest-xdist workers and has a 120-minute limit.
The serial lanes separate study lifecycle tests from the other serial tests.
The serial and qualified managed jobs each use one pytest process on separate
runners and have 90-minute limits.
The managed job verifies the pinned runtime and runs the same managed test
selection using private ext4 scratch. When the runner mounts its workspace
without barriers, jobs use a disposable ext4 fixture volume mounted with
barriers for synthetic coverage. Installed native qualification on the
required platforms is a separate acceptance check.

The required job checks that static verification and every test job succeeded
and combines all nine expected coverage datasets from the same workflow run.
It reports coverage.py's combined statement and branch percentage
and fails below **85%**. **90%** is an aspiration. Failed or cancelled test
jobs and missing or empty coverage inputs cannot satisfy the required check.
Each test job retains an optional per-case timing report for comparing shard
load and locating expensive setup or execution.
For local commands, see the [testing guide](testing-guide.md).

## Extended verification

**Extended CI** runs weekly and can be started manually for the revision under
review. Across ten OS/Python combinations on Linux, Windows and macOS, each
combination runs two deterministic ordinary shards with two workers each and
one single-process serial job. Each of the 30 jobs has its own 180-minute limit,
replacing the shared 120-minute limit per combination and allowing more time
for runner setup and tests. A job that hits the limit still fails.
Extended CI supplements the required Standard check with native regressions,
actual R interoperability and isolated resource checks on Linux. The lint,
type and documentation checks and the aggregate coverage gate, including
coverage collection and artifacts, run only in Standard.
Run it before releases. Keep the separate
[release-readiness](alpha-release-readiness.md),
[installed version compatibility](version-compatibility-qualification.md) and
[scale](scale-qualification.md) checks when applicable.

After cutover, hosted Standard verification supplies the full Standard result
for routine PRs. Use focused local tests during development and add checks for
concrete affected contracts outside Standard. Run strict R for changed CLI,
schema or export contracts consumed by R. Use the affected native platform for OS-specific
process, filesystem or packaging behavior. Run affected resource tests in
isolation when changing memory, concurrency, queue or workload bounds. A
synthetic test can establish an offline contract. Live calls and publication
require separate authorization.

Use GitHub's job results and logs. In the PR, record local commands and their
outcomes, including any applicable checks awaiting a native runner.

### Targeted diagnostics

After the workflow and helper are on protected `main`, an authorized maintainer
can manually run the **diagnostic** mode of **Extended CI** from `main` in
`shmercer/judgmentLLM`. The guard requires GitHub to report the ref as protected
and checks the exact workflow path, branch and matching commit identities.
Independently review both exact source commits before dispatch, including their
tests, fixtures, build configuration and lockfiles.
The protected workflow pins the repository and the reviewed pair for each
profile. Adding another pair, test or shard requires a reviewed change on `main`.

For issue #183, select `issue-183-collector-timeout`, `windows-latest` and
Python `3.11`. Enter these exact source SHAs:

| Input | Commit |
| --- | --- |
| `base_sha` | `2f6b6c3460256d913f917d54220cb546ce0f3590` |
| `head_sha` | `ab413b73e582a5717940f0fc45819db7e8ea158b` |

The single runner checks out and runs the base first, then attempts the head
even if the base checkout, setup or test fails. Each command runs in a private
Windows job object. On timeout, the runner terminates that job and waits for
its entire process tree to exit. It records the head as unattempted if base
cleanup cannot be confirmed. The 70-minute job cap covers both 20-minute
command budgets, runner setup, process cleanup and reporting. Each leg gets a fresh, short
runner-local checkout, scratch directory and environment synced from its own
lockfile. Both legs run
`tests/test_batch_indexed_source.py::test_130_members_finish_repeated_same_default_fresh_collects`
with the original assertions, 30-second child timeout and 180-second campaign
budget. Source fetch and dependency installation use public GitHub and package
endpoints. The test process uses the offline verification environment and
synthetic fixtures.

Read the `runner`, `source`, `pytest_elapsed` and `leg_finished` records in the
job log for the control revision, runner and tool versions, source and lockfile
identity, timing and outcome. Failure records identify the phase and include a
bounded command output tail with scratch roots redacted when available. The job
fails if either leg fails or the selected test fails to record a pass.
Cancellation or a runner failure can prevent a leg from producing a result.
The logs are troubleshooting evidence
only. Required verification still comes from Standard, and full Extended runs
remain available on the schedule or with the default `full` mode and blank SHAs.

Pop!_OS checks can verify workflow syntax and routing, invalid input rejection
and the synthetic test at a locally available revision. Run the focused helper
checks with `uv run --offline --no-sync pytest -q ci/test_targeted.py`. Native
process ownership, timing, runner image behavior and availability of both exact
Git objects from GitHub require a hosted run after independent review.

## GitHub security

The PR workflow uses the `pull_request` event and GitHub-hosted runners.
Both workflows use pinned actions, read-only contents permission and
non-persisted checkout credentials. Standard cancels superseded runs for each
PR. Pass no provider credentials, repository secrets or privileged tokens to PR
code. Run provider tests only with their synthetic transports.

## Required check transition for issue #97

The [active main ruleset](https://github.com/shmercer/judgmentllm/rules/26950502)
requires **CI acceptance** from GitHub Actions (integration ID `15368`) and
requires branches to be up to date. GitHub reported a successful legacy status
on base `f98c14ab44cc3d58c158723da7eb3cabc0448ac6`. The unauthenticated classic
branch protection endpoint returned HTTP 401. The maintainer must confirm any
additional protection and check names in GitHub Settings.

1. Keep the legacy requirement while publishing the reviewed candidate as the
   issue #97 PR. Confirm **Standard verification** runs on the PR's current
   merge revision from the GitHub Actions app. Inspect the ordinary and serial
   results and aggregate branch coverage. Keep the local failure probes, R
   results and native smoke evidence with the candidate. Record the green check's
   GitHub Actions job link, reviewed PR head SHA and checkout SHA for the run.
2. In **Settings → Rules → Rulesets → Protect main**, edit **Require status
   checks to pass**. Verify that GitHub offers the observed
   **Standard verification** context from **GitHub Actions**. Add it alongside
   **CI acceptance** and save. Keep strict up-to-date enforcement and all
   unrelated rules. Check the PR's merge box with both requirements present.
3. Once **Standard verification** is green, effective and required on the
   reviewed PR revision, retire **CI acceptance**. The maintainer can save a
   single replacement edit if GitHub confirms the new check and a two-save
   change is impractical. Legacy policy may fail on the transition PR because
   its metadata is being removed. If the legacy check alone still blocks this
   reviewed PR, request a one-time owner/admin bypass using the existing
   exception. Confirm the green required replacement and every other
   protection before using that exception. After merging, verify the Standard
   job on `main` and the required check on future PRs. The maintainer
   coordinates the timing with other open PRs.
4. Before the merge, rollback can restore **CI acceptance** from GitHub Actions
   while **Standard verification** stays required. Confirm the legacy check
   works on a compatible PR before removing the replacement requirement. After
   the merge, keep the replacement required while a reviewed revert restores
   the legacy workflow and policy. Put the original workflow back at
   `.github/workflows/ci.yml` and keep the replacement job under
   `.github/workflows/standard.yml` with the same job name. Keep `ci/verify.py`
   and its pytest configuration available during that restore. Retain the
   documentation example correction in `docs/milestone-2-execution-plan.md`
   so the Standard documentation check still passes. Verify the
   genuine **CI acceptance** result
   on a fresh PR with the restored base, add it to the rule, and only then
   remove the replacement if desired.

The **Require branches to be up to date before merging** checkbox controls
whether the PR branch must include the latest base. Clearing it keeps the
selected check required but permits merging a branch verified against an
earlier base. Keep this setting enabled during the transition.
[GitHub ruleset documentation](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets#require-status-checks-to-pass-before-merging)

See the [archive](archive/ci-policy.md) for the superseded procedures.
