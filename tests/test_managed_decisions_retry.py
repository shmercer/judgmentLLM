"""Public installed retry lifecycle and native scientific cuts."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_decisions_contracts import pair_spec
from test_managed_decisions_cut import private_directory as private_directory
from test_public_decisions_study import CLI, EXAMPLES, call, environment

from judgmentllm.models import PairTask
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.planning import prepare_pairs


@pytest.mark.parametrize("kind", ["score", "choice"])
def test_installed_managed_native_retry_and_immutable_cuts(
    private_directory: Path, kind: str
) -> None:
    root = private_directory
    env = environment(root / "offline")
    forwards = root / "forwarded"
    env["NATIVE_FORWARD_LOG"] = str(forwards)
    with (root / "offline" / "sitecustomize.py").open("a", encoding="utf-8") as hook:
        hook.write("""
import os
from pathlib import Path
from judgmentllm.providers.decisions_mock import DecisionsScenarioV1, MockDecisionsAdapter
original = MockDecisionsAdapter.__init__
def observe(submission_id):
    with Path(os.environ["NATIVE_FORWARD_LOG"]).open("a") as stream:
        stream.write(submission_id + "\\n")
def configure(self, *args, **kwargs):
    if scenario := os.environ.get("NATIVE_SCENARIO"):
        kwargs["scenario"] = DecisionsScenarioV1.model_validate_json(scenario)
    kwargs["receiver_observer"] = observe
    original(self, *args, **kwargs)
MockDecisionsAdapter.__init__ = configure
if fault := os.environ.get("NATIVE_RETRY_FAULT"):
    from judgmentllm.execution import managed_decisions
    if fault == "before-forward":
        claim = managed_decisions.claim_managed_decisions_work
        def stop_after_claim(*args, **kwargs):
            claim(*args, **kwargs)
            os._exit(77)
        managed_decisions.claim_managed_decisions_work = stop_after_claim
    else:
        def stop_after_receipt(*args, **kwargs):
            os._exit(77)
        managed_decisions.retain_decisions_response = stop_after_receipt
""")
    if kind == "score":
        config = EXAMPLES / "rubric.yaml"
        members = {"support": {"outcome": "refusal"}, "clarity": {"outcome": "refusal"}}
    else:
        spec = pair_spec(root, criteria=1, maximum=None)
        source = PairTask(
            pair_id="pair",
            pair_uid="source",
            left_item_id="001",
            right_item_id="002",
            trait_id="01",
        )
        pairs = root / "retry-pairs.jsonl"
        pairs.write_text(
            "".join(
                pair.model_dump_json() + "\n"
                for pair in prepare_pairs([source], include_reversals=True)
            ),
            encoding="utf-8",
        )
        config = root / "retry-choice.json"
        config.write_text(
            json.dumps(
                spec.model_dump(mode="json")
                | {
                    "pairs": str(pairs),
                    "pair_presentations": None,
                    "execution": {
                        "mode": "live",
                        "concurrency": 1,
                        "request_grouping": {"mode": "single"},
                    },
                }
            ),
            encoding="utf-8",
        )
        members = {"01": {"outcome": "refusal"}}
    store = root / "store"
    ManagedCatalog(store).bootstrap()
    common = ("--run", f"retry-{kind}", "--store", str(store))
    ident, _ = call(env, "runs", "prepare-identity", *common)
    prepared, _ = call(
        env,
        "runs",
        "prepare",
        "--config",
        str(config),
        *common,
        "--preparation-identity",
        ident["data"]["preparation_identity"],
    )
    start = (
        "runs",
        "start",
        *common,
        "--preparation-seal",
        prepared["data"]["preparation"]["source_manifest_sha256"],
    )
    failed = env | {"NATIVE_SCENARIO": json.dumps({"members": members})}
    call(failed, *start, codes=(3,))
    assert len(forwards.read_text().splitlines()) == 2

    retry = ("runs", "retry-decisions", *common)
    first, _ = call(env, *retry, "--inspect", "--page-size", "1")
    assert first["command"] == "runs retry-decisions"
    assert first["run_id"] == common[1]
    second, _ = call(
        env,
        *retry,
        "--inspect",
        "--page-size",
        "1",
        "--cursor",
        first["data"]["cursor"],
    )
    assert first["data"]["counts"] == second["data"]["counts"]
    assert first["data"]["automatic_retry"] is False
    assert first["data"]["counts"]["eligible_terminal"]["physical"] == 2
    if kind == "score":
        group = first["data"]["requests"][0]["members"]
        part = ("--assessment", group[0]["item_id"], group[0]["trait"])
        blocked, _ = call(env, *retry, *part, codes=(2,))
        assert "every scientific unit" in blocked["error"]["message"]
    assert len(forwards.read_text().splitlines()) == 2

    selections: list[Path] = []
    for index, page in enumerate((first, second)):
        path = root / f"selector-{index}.jsonl"
        path.write_text(
            "".join(
                json.dumps(
                    {
                        key: value
                        for key, value in member.items()
                        if key != "schema_version"
                    }
                )
                + "\n"
                for member in page["data"]["requests"][0]["members"]
            ),
            encoding="utf-8",
        )
        selections.append(path)
    empty = root / "empty.jsonl"
    empty.touch()
    noop, _ = call(env, *retry, "--selection-file", str(empty))
    assert noop["data"]["operation"]["physical_count"] == 0
    assert noop["data"]["original_cut_id"] is None

    restart = ("--action", "new", "--selection-file", str(selections[0]))
    stopped = subprocess.run(
        [str(CLI), *retry, *restart, "--json"],
        env=env
        | {
            "NATIVE_RETRY_FAULT": "before-forward"
            if kind == "score"
            else "after-receipt"
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=30,
    )
    assert stopped.returncode == 77, stopped.stdout
    before_resume = len(forwards.read_text().splitlines())
    assert before_resume == (2 if kind == "score" else 3)
    saved, _ = call(env, *retry, "--action", "outcome")
    assert saved["data"]["operation"]["active"] is True
    assert len(forwards.read_text().splitlines()) == before_resume
    result, _ = call(env, *retry, *restart)
    assert len(forwards.read_text().splitlines()) == 3
    repeated, _ = call(
        env, *retry, "--action", "new", "--selection-file", str(selections[0])
    )
    assert repeated["data"] == result["data"]
    last, _ = call(
        env, *retry, "--action", "new", "--selection-file", str(selections[1])
    )
    assert last["data"]["original_cut_id"] == result["data"]["original_cut_id"]
    previous, _ = call(
        env,
        *retry,
        "--action",
        "outcome",
        "--operation-id",
        result["data"]["operation"]["operation_id"],
    )
    assert previous["data"] == result["data"]
    resumed, _ = call(env, *retry, "--action", "resume")
    assert resumed["data"] == last["data"]
    exhausted, _ = call(env, *retry, "--inspect")
    assert not exhausted["data"]["counts"].get("eligible_terminal")

    def rows(scope: str, companion: str) -> list[dict[str, Any]]:
        destination = root / scope
        cut, _ = call(
            env,
            "results",
            "publish-decisions",
            *common,
            "--destination",
            str(destination),
            "--scope",
            scope,
        )
        result, _ = call(
            env,
            "results",
            "read-decisions",
            "--run",
            common[1],
            "--destination",
            str(destination),
            "--kind",
            companion,
            "--handoff-sha256",
            cut["data"]["handoff_sha256"],
        )
        return [json.loads(row) for row in result["data"]["jsonl"].splitlines()]

    earlier = rows("original", "results")
    cumulative = rows("cumulative", "results")
    assert all(row["status"] == "refused" for row in earlier)
    admitted = [row for row in cumulative if row["status"] == "complete"]
    assert len(admitted) == len(earlier)
    assert len({row["task_id"] for row in admitted}) == len(admitted)
    if kind == "choice":
        assert {tuple(row["presented_order"]) for row in admitted} == {
            ("001", "002"),
            ("002", "001"),
        }
        assert all(
            row["winner_id"] in row["presented_order"] and row["confidence"] == 0.8
            for row in admitted
        )
    assert len(rows("original", "physical")) == 2
    all_physical = rows("cumulative", "physical")
    assert (
        len(all_physical)
        == len({row["identity"]["attempt_id"] for row in all_physical})
        == 4
    )
    observed = forwards.read_text().splitlines()
    assert len(observed) == len(set(observed)) == 4
