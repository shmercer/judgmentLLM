"""Persist a legacy unsent explicit retry under executor ownership."""

import sys
from pathlib import Path

from judgmentllm.decisions.records import OpenAIDecisionsContextV1
from judgmentllm.execution.retry import prepare_subset_retry
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import Repository
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.decisions import DecisionsPreparedRun
from judgmentllm.providers.openai_decisions import OpenAIDecisionsAdapter


def main() -> None:
    location, run_id, state, _ = sys.argv[1:]
    store = Path(location)
    with (
        Repository(store) as repository,
        ExecutorOwnership(repository, run_id) as owned,
    ):
        assert owned.owner is not None
        token = owned.owner.token
        with open_prepared_run(run_id, store=store, owner_token=token) as prepared:
            assert isinstance(prepared, DecisionsPreparedRun)
            context = prepared.context()
            assert isinstance(context, OpenAIDecisionsContextV1)
            adapter = OpenAIDecisionsAdapter(prepared.spec.model, context=context)
            failed = next(
                row
                for row in repository.iter_results(run_id)
                if row.status == "invalid"
            )
            pending = prepare_subset_retry(
                prepared,
                adapter,
                dependency=prepared.dependency_for_request(failed.request_uid),
                task_ids=(failed.task_id,),
                operation_id="legacy-retry",
                owner_token=token,
            )
        if state == "claimed":
            with repository.execution_transaction(run_id, token):
                repository.transition("attempt", run_id, pending.attempt_id, "claimed")
                repository.transition("request", run_id, pending.request_uid, "active")
                repository.transition("task", run_id, failed.task_id, "active")


if __name__ == "__main__":
    main()
