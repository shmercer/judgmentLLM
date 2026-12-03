# Verification policy

## Standard verification

Every pull request to `main` runs **Standard verification** in GitHub Actions
on Ubuntu/Python 3.11. It runs Ruff, Pyright, documentation checks and the
offline Python suite. The ordinary tests use bounded pytest-xdist. Tests marked
`serial` run afterward in one pytest process on the same runner.

The two partitions contribute to one branch-enabled coverage dataset. The job
reports coverage.py's combined statement and branch percentage and fails below
**85%**. **90%** is an aspiration. Test failures and missing coverage data fail
the job. For local commands, see the [testing guide](testing-guide.md).

## Extended verification

**Extended CI** runs weekly and can be started manually for the revision under
review. It runs the ordinary and serial Python regressions across Linux,
Windows and macOS, covers the supported Python minor versions across the matrix,
and runs actual R interoperability and isolated resource checks on Linux.
Run it before releases. Keep the separate
[release-readiness](alpha-release-readiness.md),
[installed version compatibility](version-compatibility-qualification.md) and
[scale](scale-qualification.md) checks when applicable.

For routine PRs, Standard verification is the default. Add focused checks for
concrete risks in the change. Run strict R for changed CLI, schema or export
contracts consumed by R. Use the affected native platform for OS-specific
process, filesystem or packaging behavior. Run affected resource tests in
isolation when changing memory, concurrency, queue or workload bounds. A
synthetic test can establish an offline contract. Live calls and publication
require separate authorization.

Use GitHub's job results and logs. In the PR, record local commands and their
outcomes, including any applicable checks awaiting a native runner.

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
