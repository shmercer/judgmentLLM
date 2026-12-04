---
name: judgmentllm-validate
description: Validate JudgmentLLM changes and diagnose test, coverage, or CI failures. Use in JudgmentLLM for tests, provider routes, persistence, CLI or R contracts, and to prepare or review a candidate.
---

# JudgmentLLM validation

Follow [AGENTS.md](../../../AGENTS.md), the [verification policy](../../../docs/ci-optimization.md)
and the [testing guide](../../../docs/testing-guide.md).

- Start with the affected contract in the current checkout. Run ordinary pytest
  discovery for the relevant tests. Use an existing synthetic fixture through
  the public interface and check the observable result, durable state and
  process boundary. Keep required serial and resource tests isolated.
- After cutover, use hosted Standard verification for the full Standard result.
  Use local Standard when reproducing or troubleshooting a result. When
  diagnosing coverage, trace the missed behavior and verify that the test
  exercises and asserts it. Keep focused measurements separate from the
  aggregate branch-enabled run.
- Run actual R, native OS or isolated resource checks for affected contracts.
  Preserve existing fixture deadlines, resource limits and assertions. Use
  [local verification](../../../docs/local-ci.md) for Pop!_OS process ownership
  and resource isolation.
- Read the failing GitHub job and step for the candidate under review. Report
  what ran, its outcome, and applicable evidence still missing. Retry an
  infrastructure failure once and reassess after two unsuccessful remediation
  cycles. This skill grants no authority for live calls, credentials,
  publication or changes to repository protection.
