---
name: judgmentllm-validate
description: Validate JudgmentLLM changes and diagnose test, branch coverage, or CI failures before qualification. Use in JudgmentLLM for affected tests, provider routes, persistence, CLI or R contracts, or when preparing or reviewing a candidate for CI.
---

# JudgmentLLM validation

Follow [AGENTS.md](../../../AGENTS.md), the [verification policy](../../../docs/ci-optimization.md),
and the [testing guide](../../../docs/testing-guide.md). For local qualification
or native preflight, follow [local CI](../../../docs/local-ci.md). This skill
grants no authority to run live calls, access credentials, push changes, or
change CI policy.

## Establish source, plan, and runner

- Record the literal candidate head and protected base SHAs, the contract under
  review, and the applicable risk level. Confirm the actual protected base
  before relying on a local tracking ref. Use `ci/check.py --profile pr --plan-only`
  to inspect the automatic selection and protected `ci/acceptance.py plan` with
  the literal base/head for trusted comparisons. Retain the plan and its
  `plan_sha256`. Replan when the head or base changes.
- Before executing tests, identify the existing approved offline runner and
  verify the actual invocation and its proof for the required boundary. Check
  that the selected Codex session can run one inexpensive existing case and
  read its branch report. Reuse recent equivalent proof only if it binds the
  same session, runner, and relevant scope. Confirm a clean owner/cleanup
  receipt where the runner requires one. Check the source checkout and locked
  interpreter, credential isolation, offline
  controls, owned process and scratch, and applicable locks or resource
  barriers. Command approval, an offline dependency flag, and installed
  sandbox software alone do not establish those properties. Use the
  [local authority rules](../../../docs/local-ci.md#local-coverage-authority-and-review)
  when authenticating policy and replaying evidence. If the required runner
  proof is missing, record the blocker and continue static triage.
- Validate the output before relying on it. Check the observed command, exit
  status, selected cases and their phases, and actual receipt/report contents.
  Use the existing validators where applicable. Match the source, lock,
  interpreter, plan, run/attempt and selection to their expected identities
  wherever the evidence format carries them. Treat a missing, stale, foreign,
  partial or malformed artifact as an evidence gap. Preserve failures and
  timeouts. Use protected `acceptance.py verify-local` for independent admission
  of complete local receipts.

## Iterate on focused evidence in the same session

- Use `ci/check.py --profile fast` and start with a few relevant cases. Prefer
  an existing synthetic fixture through the public entry point and assert
  observable behavior, durable state and the affected process boundary.
  When useful, confirm the regression fails for the intended reason. Check
  collected IDs, markers, selector closure and inventory when they change.
  Check platform, installed CLI/R, package and resource selections when
  applicable and keep isolated checks in their assigned lanes.
- For branch gaps, follow the
  [focused preflight recipe](../../../docs/ci-optimization.md#focused-coverage-preflight).
  Use the clean exact head, a locked offline interpreter, fresh external
  coverage/JSON/cache/temp paths and a budget of up to two minutes per focused
  run. Measure with branch coverage. Validate that the report is from that run
  and measures the expected files and settings. Use protected
  `ci/local/coverage_equivalence.py` (`compare`, strict without `passing_nodes`)
  for the documented full-production-scope diagnostic. Use the existing
  `ci/local/targeted_coverage.py` comparator for the Level 2 plan's targeted
  measurement. A subset run cannot establish the historical coverage floor.
- Start with the plan's changed paths. Record exact missed lines and signed
  branch arcs, including newly exposed coordinates, and check which cases
  actually exercised the relevant behavior. Trace callers and invariants for
  apparently unreachable arcs. Keep any simplification or exception subject to
  the existing review rules. Preserve assertions, markers, exclusions and
  thresholds while diagnosing gaps.
- Make the smallest correction and rerun the affected cases and comparison in
  the same session with fresh outputs. Associate each result with its measured
  source. Fast checks of a working diff are diagnostic and must identify that
  diff. Never combine coverage across revisions. If a bounded preflight cannot
  safely run or produce usable evidence, document why and exhaust useful
  narrower diagnostics. Go directly to the required full run only after
  independent review of the exact patch and fallback. Confirm a clean frozen
  candidate, sole writer and publisher control, a protected plan that includes
  the affected tests, an approved full runner, and no competing resource owner.
  Preserve all final gates.

## Triage hosted artifacts from one attempt

- Identify the repository, PR, protected workflow/event, literal base and head,
  run ID and run attempt before retrieving artifacts. Start with
  `verification-plan` (plan and quality), the affected
  `verification-<lane>-<partition>` artifact (receipts, case reports and Windows
  smoke diagnostics when present), and `acceptance` (`acceptance.json`).
  Check the plan hash, receipt `run_id` (`run_id:run_attempt` in the workflow),
  execution scope, lane and partition. Artifact names and the required status
  link alone cannot establish attempt identity.
- Use job IDs from that exact attempt for logs when artifacts are missing or
  incomplete. Identify the first failed boundary from the available evidence.
  Distinguish test failure, setup or infrastructure failure, timeout,
  cancellation and artifact upload failure. Keep partial evidence with that
  attempt and never fill its gaps with artifacts from another attempt. Before
  proposing a partial retry, check whether the protected aggregate admits
  unchanged jobs' receipts. If it binds every lane to the current attempt, ask
  the coordinator for one fresh coherent run, not a partial rerun. Manual
  candidate-policy runs are distinct from protected `CI acceptance`.
- Report focused checks, selection and coverage diagnostics, platform/R checks,
  full local qualification and protected hosted acceptance with their source
  and outcome. Report passed, failed and deferred checks separately. Focused
  evidence guides the next check. Final acceptance requires all applicable
  local and hosted gates at the same exact source.

For the first eligible PR using this workflow, record how many launches needed
manual handoff and how many full runs had to be repeated, with their causes.
Compare with a completed comparable PR if records exist. Verify that independent
review and final source-bound acceptance were preserved before drawing a conclusion.
