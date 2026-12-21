"""Exercise an installed console with the synthetic R integration fixtures."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

from judgmentllm.cli import app
from judgmentllm.execution import managed_decisions
from judgmentllm.providers.decisions_mock import MockDecisionsAdapter

if TYPE_CHECKING:
    from judgmentllm.config import RunSpecV4
    from judgmentllm.execution.session import ExecutionWork
    from judgmentllm.persistence.authority_execution import ManagedExecutor
    from judgmentllm.persistence.evidence import DecisionsEvidenceReceiptV2
    from judgmentllm.providers import ProviderResponse
    from judgmentllm.providers.protocol import PreparedRequest, ProviderAcknowledgmentV2


def decisions(root: Path, *, interrupt: bool) -> None:
    """Allow one admission, then lose the process after the next acknowledgment."""
    submit = MockDecisionsAdapter.submit
    retain = managed_decisions.retain_decisions_response
    admissions = 0

    async def observe(
        adapter: MockDecisionsAdapter,
        prepared: PreparedRequest,
        *,
        submission_id: str,
        correlation_id: str,
    ) -> ProviderAcknowledgmentV2:
        with (root / "synthetic-submissions.txt").open("a", encoding="ascii") as report:
            print(submission_id, file=report)
        return await submit(
            adapter,
            prepared,
            submission_id=submission_id,
            correlation_id=correlation_id,
        )

    def after_acknowledgment(
        executor: ManagedExecutor,
        spec: RunSpecV4,
        work: ExecutionWork,
        response: ProviderResponse,
        *,
        synthetic_adapter: MockDecisionsAdapter | None = None,
    ) -> DecisionsEvidenceReceiptV2:
        nonlocal admissions
        assert synthetic_adapter is not None
        if interrupt and admissions == 1:
            (root / "interrupted").write_text(work.attempt_id, encoding="ascii")
            os._exit(77)
        receipt = retain(
            executor, spec, work, response, synthetic_adapter=synthetic_adapter
        )
        if interrupt:
            (root / "admitted-attempt.txt").write_text(
                work.attempt_id, encoding="ascii"
            )
        admissions += 1
        return receipt

    with (
        patch.object(MockDecisionsAdapter, "submit", observe),
        patch.object(
            managed_decisions, "retain_decisions_response", after_acknowledgment
        ),
    ):
        app()


def main() -> None:
    console, source, root, mode, *args = sys.argv[1:]
    sys.argv = [console, *args]
    scratch = Path(root)
    if mode in {"interrupt", "observe"} and args[:2] == ["runs", "start"]:
        decisions(scratch, interrupt=mode == "interrupt")
    elif (
        mode == "batch"
        and args[:1] == ["batch"]
        and args[1:2] in (["submit"], ["collect"], ["resume"])
    ):
        sys.argv = ["anthropic_batch_fixture.py", "ordinary-cli", root, "-", *args]
        runpy.run_path(
            str(Path(source) / "scripts" / "anthropic_batch_fixture.py"),
            run_name="__main__",
        )
    else:
        os.execv(console, sys.argv)


if __name__ == "__main__":
    main()
