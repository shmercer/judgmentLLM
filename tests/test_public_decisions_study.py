"""Installed, credential-free lifecycle witnesses for the public Decisions contract."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from test_decisions_contracts import pair_spec
from test_decisions_lifecycle import native_spec

from judgmentllm.decisions import handoff
from judgmentllm.execution.retry import (
    authorize_automatic_retry,
    authorize_subset_retry,
    automatic_retry_id,
    prepare_subset_retry,
)
from judgmentllm.lifecycle import (
    LifecycleError,
    get_run,
    grouped_decisions_preparation_identity,
    prepare_grouped_decisions,
    retry_decisions,
    run_live,
    start_grouped_decisions,
)
from judgmentllm.models import PairTask
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import Repository
from judgmentllm.planning import prepare_pairs
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.decisions import DecisionsPreparedRun
from judgmentllm.providers.decisions_mock import (
    DecisionsScenarioV1,
    MockDecisionsAdapter,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "decisions-offline"
CLI = Path(sys.executable).with_name(
    "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
)


def environment(tmp_path: Path) -> dict[str, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "sitecustomize.py").write_text(
        "import sys\n"
        "def offline(event, args):\n"
        "    if event in {'socket.connect', 'socket.getaddrinfo'}:\n"
        "        raise RuntimeError('unexpected provider traffic')\n"
        "sys.addaudithook(offline)\n",
        encoding="utf-8",
    )
    return {
        **{
            key: os.environ[key]
            for key in ("PATH", "SYSTEMROOT", "WINDIR")
            if key in os.environ
        },
        "HOME": str(tmp_path),
        "PYTHONPATH": str(tmp_path),
        "PYTHONUTF8": "1",
    }


def call(
    env: dict[str, str], *args: str, codes: tuple[int, ...] = (0,)
) -> tuple[dict[str, Any], subprocess.CompletedProcess[bytes]]:
    result = subprocess.run(
        [str(CLI), *args, "--json"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode in codes, (result.stdout, result.stderr)
    assert len(result.stdout.splitlines()) == 1
    return json.loads(result.stdout), result


def accepted(store: Path) -> int:
    with sqlite3.connect(store / "mock-service.sqlite3") as database:
        return database.execute(
            "SELECT COUNT(*) FROM acceptances WHERE accepted=1"
        ).fetchone()[0]


def test_caller_selected_scoring_receipt_id(tmp_path: Path) -> None:
    env = environment(tmp_path / "offline")
    store = tmp_path / "runs"
    arguments = (
        "run",
        "--config",
        str(EXAMPLES / "rubric.yaml"),
        "--store",
        str(store),
        "--scoring-receipt",
        "--run",
    )
    rejected, _ = call(env, *arguments, "probe", codes=(2,))
    assert rejected["error"]["category"] == "validation"
    assert rejected["run_id"] is None and rejected["data"]["counts"] is None
    assert not store.exists()
    run_id = "11111111111141118111111111111111"
    receipt, _ = call(env, *arguments, run_id)
    assert receipt["run_id"] == run_id
    assert receipt["data"]["counts"]["completed_tasks"] == 4
    assert accepted(store) == 2


def test_uncommitted_reference_cannot_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "runs"
    spec = native_spec(tmp_path)

    def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("synthetic seal write failure")

    monkeypatch.setattr(Repository, "seal_run", unavailable)
    with pytest.raises(LifecycleError):
        run_live(spec, store=store, run_id="uncommitted")
    assert get_run("uncommitted", store=store).saved_run is None
    assert accepted(store) == 0


@pytest.mark.skipif(os.name != "posix", reason="live POSIX progress pipe")
def test_public_progress_heartbeats_during_idle_preparation(tmp_path: Path) -> None:
    from judgmentllm import _live_progress

    assert _live_progress._DECISIONS_HEARTBEAT_SECONDS == 15  # pyright: ignore[reportPrivateUsage]
    env = environment(tmp_path / "offline")
    with (tmp_path / "offline" / "sitecustomize.py").open(
        "a", encoding="utf-8"
    ) as stream:
        stream.write(
            "\nfrom threading import Event\nfrom judgmentllm import lifecycle, _live_progress\n"
            "_live_progress._DECISIONS_HEARTBEAT_SECONDS = 0.05\n"
            "prepare = lifecycle._prepare\n"
            "emitted = Event()\n"
            "initial = False\n"
            "emit = _live_progress.DecisionsProgressReporter.emit\n"
            "def observe(self, stage, local=None):\n"
            "    global initial\n"
            "    emit(self, stage, local)\n"
            "    if stage == 'preparing':\n"
            "        if initial and local is None:\n"
            "            emitted.set()\n"
            "        initial = True\n"
            "def slow_prepare(*args, **kwargs):\n"
            "    if not emitted.wait(10):\n"
            "        raise RuntimeError('preparation heartbeat did not arrive')\n"
            "    return prepare(*args, **kwargs)\n"
            "_live_progress.DecisionsProgressReporter.emit = observe\n"
            "lifecycle._prepare = slow_prepare\n"
        )
    _, process = call(
        env,
        "run",
        "--config",
        str(EXAMPLES / "rubric.yaml"),
        "--store",
        str(tmp_path / "runs"),
        "--decisions-progress",
    )
    events = [
        event
        for line in process.stderr.splitlines()
        if (event := json.loads(line)).get("event") == "decisions_progress"
    ]
    prepared = next(i for i, event in enumerate(events) if event["stage"] == "prepared")
    assert prepared >= 2
    assert events[1]["local"] is None
    assert all(event["stage"] == "preparing" for event in events[:prepared])
    assert events[-1]["stage"] == "settled"


@pytest.mark.skipif(
    sys.platform != "linux", reason="verified Decisions snapshot filesystem support"
)
def test_public_bound_reference_and_cut_remain_pinned_after_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "runs"
    run_id = "bound-cut"
    identity = grouped_decisions_preparation_identity(run_id, store=store)
    status = prepare_grouped_decisions(
        EXAMPLES / "rubric.yaml",
        run_id=run_id,
        store=store,
        preparation_identity=identity.preparation_identity,
    )
    reference = status.saved_run
    assert reference is not None and reference.continuation == "start"
    assert accepted(store) == 0

    export = handoff.export_run

    def complete_before_export(*args: Any, **kwargs: Any) -> Any:
        result = start_grouped_decisions(
            run_id,
            store=store,
            preparation_seal=reference.source_manifest_sha256,
        )
        assert result.saved_run == reference and result.successful_results == 4
        return export(*args, **kwargs)

    monkeypatch.setattr(handoff, "export_run", complete_before_export)
    cut = handoff.publish_decisions_handoff(run_id, store=store, snapshot=True)
    assert isinstance(cut, handoff.DecisionsHandoffReportV5)
    assert not cut.coverage.execution_settled
    assert (
        cut.coverage.admitted_assessments == 0 and cut.coverage.planned_assessments == 4
    )
    assert accepted(store) == 2
    delivery = handoff.read_decisions_delivery(
        run_id, store=store, handoff_sha256=cut.handoff_sha256
    )
    assert delivery.jsonl == "" and delivery.coverage == cut.coverage


@pytest.mark.skipif(
    sys.platform != "linux", reason="verified Decisions snapshot filesystem support"
)
def test_synthetic_retry_preserves_bound_start_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "runs"
    run_id = "bound-retry"
    identity = grouped_decisions_preparation_identity(run_id, store=store)
    status = prepare_grouped_decisions(
        EXAMPLES / "rubric.yaml",
        run_id=run_id,
        store=store,
        preparation_identity=identity.preparation_identity,
    )
    reference = status.saved_run
    assert reference is not None
    original_submit = MockDecisionsAdapter.submit

    async def refuse(self: MockDecisionsAdapter, *args: Any, **kwargs: Any) -> Any:
        self.scenario = DecisionsScenarioV1.model_validate(
            {"members": {"support": {"outcome": "refusal"}}}
        )
        return await original_submit(self, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(MockDecisionsAdapter, "submit", refuse)
        failed = start_grouped_decisions(
            run_id,
            store=store,
            preparation_seal=reference.source_manifest_sha256,
        )
    assert failed.outcome == "partial" and accepted(store) == 2
    cut = handoff.publish_decisions_handoff(run_id, store=store, snapshot=True)
    retried = retry_decisions(
        run_id,
        store=store,
        operation_id="bound-refusals",
        handoff_sha256=cut.handoff_sha256,
        all_eligible=True,
    )
    assert isinstance(retried, type(failed))
    assert retried.saved_run == reference and retried.outcome == "ok"
    assert accepted(store) == 4


@pytest.mark.parametrize("terminal_stop", [False, True])
def test_lost_output_at_seal_before_dispatch(
    tmp_path: Path, terminal_stop: bool
) -> None:
    env = environment(tmp_path / "offline")
    store = tmp_path / "runs"
    common = ("--run", "sealed-only", "--store", str(store))
    with (tmp_path / "offline" / "sitecustomize.py").open(
        "a", encoding="utf-8"
    ) as stream:
        stream.write(
            "\nimport os\n"
            "if 'PACKAGE_A_DROP_OUTPUT' in os.environ:\n"
            "    import judgmentllm.lifecycle as lifecycle\n"
            "    async def lose_output(*args, **kwargs):\n"
            "        os._exit(73)\n"
            "    lifecycle.execute_run = lose_output\n"
        )
    child = subprocess.run(
        [str(CLI), "run", "--config", str(EXAMPLES / "rubric.yaml"), *common, "--json"],
        env=dict(env, PACKAGE_A_DROP_OUTPUT="1"),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
    )
    assert child.returncode == 73 and accepted(store) == 0
    status, _ = call(env, "runs", "status", *common)
    ref = status["data"]["saved_run"]
    assert ref["run_id"] == "sealed-only"
    assert status["data"]["decisions_progress"]["untouched_requests"] == 2
    if terminal_stop:
        cancelled, _ = call(env, "runs", "cancel", *common)
        assert cancelled["run_status"] == "cancelled"
    resumed, _ = call(
        env,
        "resume",
        *common,
        "--expected-seal",
        ref["source_manifest_sha256"],
        codes=(3,) if terminal_stop else (0,),
    )
    assert resumed["data"]["saved_run"] == ref
    assert accepted(store) == (0 if terminal_stop else 2)


@pytest.mark.r_interop
@pytest.mark.skipif(
    sys.platform != "linux", reason="verified Decisions snapshot filesystem support"
)
def test_fresh_r_reads_verified_public_offline_run(tmp_path: Path) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "required R/jsonlite interoperability lane"
    env = environment(tmp_path / "offline")
    if "R_LIBS_USER" in os.environ:
        env["R_LIBS_USER"] = os.environ["R_LIBS_USER"]
    store = tmp_path / "runs"
    call(
        env,
        "run",
        "--config",
        str(EXAMPLES / "rubric.yaml"),
        "--run",
        "r-example",
        "--store",
        str(store),
    )
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(EXAMPLES / "read_verified.R"),
            str(CLI),
            str(store),
            "r-example",
        ],
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert (
        b"Verified four assessments and two distinct physical requests."
        in result.stdout
    )
    assert accepted(store) == 2


@pytest.mark.skipif(
    sys.platform != "linux", reason="verified Decisions snapshot filesystem support"
)
@pytest.mark.parametrize("kind,rows", [("rubric", 4), ("comparative", 2)])
def test_public_offline_example_verified_delivery(
    tmp_path: Path, kind: str, rows: int
) -> None:
    env = environment(tmp_path / "offline")
    store = tmp_path / "runs"
    common = ("--run", "example", "--store", str(store))
    started, process = call(
        env,
        "run",
        "--config",
        str(EXAMPLES / f"{kind}.yaml"),
        *common,
        "--decisions-progress",
    )
    events = [
        event
        for line in process.stderr.splitlines()
        if (event := json.loads(line)).get("event") == "decisions_progress"
    ]
    assert [e["stage"] for e in events] == [
        "preparing",
        "prepared",
        "executing",
        "settled",
    ]
    counts = events[-1]["local"]
    assert counts["planned_assessments"] == counts["admitted_results"] == rows
    assert counts["planned_requests"] == counts["observed_responses"] == 2
    assert counts["unresolved_requests"] == counts["untouched_requests"] == 0
    assert counts["eligible_retries"] is None
    reference = started["data"]["saved_run"]
    assert reference["run_id"] == "example" and reference["continuation"] == "resume"
    listed, _ = call(env, "runs", "list", "--store", str(store))
    assert listed["data"]["runs"][0]["saved_run"] == reference
    duplicate, _ = call(
        env, "run", "--config", str(EXAMPLES / f"{kind}.yaml"), *common, codes=(1, 2)
    )
    assert duplicate["status"] == "error" and accepted(store) == 2
    cut, _ = call(env, "results", "publish-decisions", *common, "--snapshot")
    digest = cut["data"]["handoff_sha256"]
    assert cut["data"]["coverage"] == {
        "planned_assessments": rows,
        "planned_requests": 2,
        "admitted_assessments": rows,
        "unresolved_attempts": 0,
        "execution_settled": True,
    }
    arguments = ("results", "read-decisions", *common, "--handoff-sha256", digest)
    result, delivered = call(env, *arguments)
    data = result["data"]
    assert len(data["jsonl"].splitlines()) == rows
    assert len(delivered.stdout) > data["byte_length"]
    cap = max(1024, data["byte_length"])
    assert len(delivered.stdout) > cap
    withheld, failed = call(
        env, *arguments, "--max-response-bytes", str(cap), codes=(2,)
    )
    assert len(failed.stdout) <= cap and withheld["data"] == {}
    assert "Encoded Decisions delivery" in withheld["error"]["message"]
    physical, _ = call(env, *arguments, "--kind", "physical")
    usage = [json.loads(line) for line in physical["data"]["jsonl"].splitlines()]
    assert len({row["identity"]["attempt_id"] for row in usage}) == accepted(store) == 2


@pytest.mark.skipif(
    sys.platform != "linux", reason="verified Decisions snapshot filesystem support"
)
@pytest.mark.parametrize("all_eligible", [False, True])
def test_public_retry_registration_and_explicit_recovery(
    tmp_path: Path, all_eligible: bool
) -> None:
    env = environment(tmp_path / "offline")
    store = tmp_path / "runs"
    common = ("--run", "retry-example", "--store", str(store))
    fixture = tmp_path / "refusal.json"
    fixture.write_text(
        '{"members":{"support":{"outcome":"refusal"}}}', encoding="utf-8"
    )
    call(
        env,
        "run",
        "--config",
        str(EXAMPLES / "rubric.yaml"),
        *common,
        "--mock-fixture",
        str(fixture),
        codes=(3,),
    )
    cut, _ = call(env, "results", "publish-decisions", *common, "--snapshot")
    digest = cut["data"]["handoff_sha256"]
    eligible, _ = call(
        env, "runs", "decisions-eligibility", *common, "--handoff-sha256", digest
    )
    members = eligible["data"]["members"]
    selected = [m["task_id"] for m in members if m["disposition"] == "eligible"]
    assert len(selected) == 2
    assert eligible["data"]["eligible_on_page"] == 2
    assert sum(m["reason"] == "successful" for m in members) == 2
    args = ("runs", "retry-decisions", *common, "--operation-id", "fix-refusal")
    selection = ("--all-eligible",) if all_eligible else ("--task", selected[0])
    registered, _ = call(
        env, *args, "--handoff-sha256", digest, *selection, "--register-only"
    )
    assert len(registered["data"]["members"]) == (len(selected) if all_eligible else 1)
    call(env, "resume", *common, codes=(3,))
    assert accepted(store) == 2
    retried, process = call(env, *args, "--decisions-progress", codes=(0, 3))
    assert retried["data"]["decisions_progress"]["selected_retry_assessments"] == (
        2 if all_eligible else 1
    )
    assert any(
        json.loads(line).get("stage") == "retrying"
        for line in process.stderr.splitlines()
    )
    assert accepted(store) == (4 if all_eligible else 3)
    call(env, *args, codes=(0, 3))
    assert accepted(store) == (4 if all_eligible else 3)
    original, _ = call(
        env,
        "results",
        "read-decisions",
        *common,
        "--handoff-sha256",
        digest,
    )
    assert original["data"]["coverage"]["admitted_assessments"] == 2
    cumulative, _ = call(env, "results", "publish-decisions", *common, "--snapshot")
    cumulative_digest = cumulative["data"]["handoff_sha256"]
    assert cumulative_digest != digest
    physical, _ = call(
        env,
        "results",
        "read-decisions",
        *common,
        "--handoff-sha256",
        cumulative_digest,
        "--kind",
        "physical",
    )
    entries = [json.loads(row) for row in physical["data"]["jsonl"].splitlines()]
    assert len({entry["identity"]["attempt_id"] for entry in entries}) == accepted(
        store
    )


@pytest.mark.skipif(
    sys.platform != "linux", reason="verified Decisions snapshot filesystem support"
)
@pytest.mark.parametrize("transient", [False, True], ids=["refusal", "transient"])
def test_bound_synthetic_comparison_admits_only_original_attempts(
    tmp_path: Path,
    transient: bool,
) -> None:
    env = environment(tmp_path / "offline")
    forwards = tmp_path / "mock-forwards"
    env["TEST_COMPARATIVE_FORWARDS"] = str(forwards)
    env["TEST_COMPARATIVE_SCENARIO"] = json.dumps(
        {"transport": "transient_not_submitted"}
        if transient
        else {"members": {"01": {"outcome": "refusal"}}}
    )
    with (tmp_path / "offline" / "sitecustomize.py").open(
        "a", encoding="utf-8"
    ) as hook:
        hook.write(
            "import os\n"
            "from pathlib import Path\n"
            "from judgmentllm.providers.decisions_mock import "
            "DecisionsScenarioV1, MockDecisionsAdapter\n"
            "original_init = MockDecisionsAdapter.__init__\n"
            "def record_forward(submission_id):\n"
            "    with Path(os.environ['TEST_COMPARATIVE_FORWARDS']).open('a') as log:\n"
            "        log.write(submission_id + '\\n')\n"
            "def with_failure(self, *args, **kwargs):\n"
            "    kwargs['scenario'] = DecisionsScenarioV1.model_validate_json("
            "os.environ['TEST_COMPARATIVE_SCENARIO'])\n"
            "    kwargs['receiver_observer'] = record_forward\n"
            "    original_init(self, *args, **kwargs)\n"
            "MockDecisionsAdapter.__init__ = with_failure\n"
        )
    spec = pair_spec(tmp_path, criteria=1, maximum=None)
    source = PairTask(
        pair_id="pair",
        pair_uid="source",
        left_item_id="001",
        right_item_id="002",
        trait_id="01",
    )
    schedule = list(prepare_pairs([source], include_reversals=True))
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(
        "".join(pair.model_dump_json() + "\n" for pair in schedule), encoding="utf-8"
    )
    config = tmp_path / "comparison.json"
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
    store = tmp_path / "store"
    common = ("--run", "001", "--store", str(store))
    identity, _ = call(env, "runs", "prepare-identity", *common)
    options = ("--preparation-identity", identity["data"]["preparation_identity"])
    call(env, "runs", "prepare", "--config", str(config), *common, *options)
    proof, _ = call(env, "runs", "preparation-proof", *common, *options)
    assert not forwards.exists()
    start = (
        "runs",
        "start",
        *common,
        "--preparation-seal",
        proof["data"]["source_manifest_sha256"],
    )
    original, _ = call(env, *start, codes=(3,))
    assert original["data"]["attempts"] == 2
    assert original["data"]["retry_operations"] == 0
    cut, _ = call(env, "results", "publish-decisions", "--snapshot", *common)
    cut_args = ("--handoff-sha256", cut["data"]["handoff_sha256"])

    def read_rows(kind: str) -> list[dict[str, Any]]:
        delivery, _ = call(
            env, "results", "read-decisions", *common, *cut_args, "--kind", kind
        )
        return [json.loads(row) for row in delivery["data"]["jsonl"].splitlines()]

    results = read_rows("results")
    physical = read_rows("physical")
    assert [row["status"] for row in results] == [
        "errored" if transient else "refused"
    ] * 2
    if transient:
        assert {row["error_kind"] for row in results} == {"transport_not_submitted"}
        assert {row["state"] for row in physical} == {"confirmed_not_submitted"}
        with (
            Repository(store) as repository,
            ExecutorOwnership(repository, "001") as owner,
        ):
            assert owner.owner is not None
            adapter = MockDecisionsAdapter(store / "mock-service.sqlite3")
            token = owner.owner.token
            for attempt in repository.iter_attempts("001"):
                assert attempt.attempt_number == 1 and attempt.next_eligible_at is None
                assert (
                    authorize_automatic_retry(repository, attempt, owner_token=token)
                    is None
                )
            attempt = next(repository.iter_attempts("001"))
            with open_prepared_run(
                "001",
                store=store,
                owner_token=token,
                capability_resolver=adapter.capabilities,
            ) as prepared:
                assert isinstance(prepared, DecisionsPreparedRun)
                assert prepared.context() == adapter.transport_context
                with pytest.raises(LifecycleError, match="original continuation only"):
                    prepare_subset_retry(
                        prepared,
                        adapter,
                        dependency=prepared.dependency_for_request(attempt.request_uid),
                        task_ids=repository.attempt_task_ids("001", attempt.attempt_id),
                        operation_id=automatic_retry_id(attempt),
                        owner_token=token,
                        next_eligible_at="2026-01-01T00:00:00+00:00",
                    )
    assert [row["pair_uid"] for row in results] == [pair.pair_uid for pair in schedule]
    assert [row["presented_order"] for row in results] == [
        pair.presented_order for pair in schedule
    ]
    assert [row["attempt_id"] for row in results] == [
        row["identity"]["attempt_id"] for row in physical
    ]
    assert all(row["selected_usage"] is not None for row in physical)
    original_forwards = forwards.read_text(encoding="ascii").splitlines()
    assert original_forwards == [row["identity"]["submission_id"] for row in physical]
    assert len(set(original_forwards)) == 2
    assert accepted(store) == (0 if transient else 2)

    retry = ("runs", "retry-decisions", *common, "--operation-id", "refused-retry")
    for command in (
        ("runs", "decisions-eligibility", *common, *cut_args),
        (*retry, *cut_args, "--all-eligible", "--register-only"),
        (*retry, *cut_args, "--task", results[0]["task_id"]),
        retry,
    ):
        rejected, _ = call(env, *command, codes=(2,))
        assert rejected["error"]["category"] == "unsupported_capability"
        assert rejected["error"]["retryable"] is False

    with pytest.raises(LifecycleError, match="original continuation only") as denied:
        authorize_subset_retry(
            "001",
            store=store,
            adapter=MockDecisionsAdapter(store / "mock-service.sqlite3"),
            task_ids=(results[0]["task_id"],),
            operation_id="legacy-retry",
        )
    assert denied.value.category == "unsupported_capability"

    continued, _ = call(env, *start, codes=(3,))
    assert continued["data"]["saved_run"] == original["data"]["saved_run"]
    assert continued["data"]["attempts"] == continued["data"]["results"] == 2
    assert continued["data"]["retry_operations"] == 0
    assert read_rows("results") == results and read_rows("physical") == physical
    assert forwards.read_text(encoding="ascii").splitlines() == original_forwards

    ordinary_env = env | {
        "TEST_COMPARATIVE_FORWARDS": str(tmp_path / "ordinary-forwards")
    }
    ordinary = ("--run", "001", "--store", str(tmp_path / "ordinary"))
    ordinary_result, _ = call(
        ordinary_env, "run", "--config", str(config), *ordinary, codes=(3,)
    )
    if transient:
        assert ordinary_result["data"]["attempts"] == 6
        assert ordinary_result["data"]["retry_operations"] == 4
        ordinary_forwards = (
            (tmp_path / "ordinary-forwards").read_text(encoding="ascii").splitlines()
        )
        assert len(ordinary_forwards) == len(set(ordinary_forwards)) == 6
        return
    ordinary_cut, _ = call(
        ordinary_env, "results", "publish-decisions", "--snapshot", *ordinary
    )
    ordinary_cut_args = ("--handoff-sha256", ordinary_cut["data"]["handoff_sha256"])
    eligible, _ = call(
        ordinary_env, "runs", "decisions-eligibility", *ordinary, *ordinary_cut_args
    )
    assert eligible["data"]["eligible_on_page"] == 2
    selection, _ = call(
        ordinary_env,
        "runs",
        "retry-decisions",
        *ordinary,
        *ordinary_cut_args,
        "--operation-id",
        "ordinary-retry",
        "--all-eligible",
        "--register-only",
    )
    assert len(selection["data"]["members"]) == 2


@pytest.mark.skipif(os.name != "posix", reason="real signal to an installed child")
@pytest.mark.parametrize(
    "interruption", [signal.SIGINT, getattr(signal, "SIGKILL", signal.SIGTERM)]
)
def test_original_reference_and_continuation_with_no_output(
    tmp_path: Path,
    interruption: signal.Signals,
) -> None:
    env = environment(tmp_path / "offline")
    store = tmp_path / "runs"
    spec = native_spec(tmp_path, sources=3)
    config = tmp_path / "config.json"
    config.write_text(spec.model_dump_json(), encoding="utf-8")
    marker = tmp_path / "received"
    calls = tmp_path / "requests"
    hook = tmp_path / "offline" / "sitecustomize.py"
    with hook.open("a", encoding="utf-8") as stream:
        stream.write(
            "\nimport asyncio, os\nfrom pathlib import Path\n"
            "from judgmentllm.providers.decisions_mock import MockDecisionsAdapter\n"
            "receive = MockDecisionsAdapter._receive\n"
            "async def observed(self, wire, guard):\n"
            "    with Path(os.environ['PACKAGE_A_LEDGER']).open('a') as log:\n"
            "        log.write(wire.transport_commitment.identity.submission_id + '\\n')\n"
            "    outcome = await receive(self, wire, guard)\n"
            "    if len(Path(os.environ['PACKAGE_A_LEDGER']).read_text().splitlines()) == 2:\n"
            "        Path(os.environ['PACKAGE_A_MARKER']).touch()\n"
            "        await asyncio.sleep(120)\n"
            "    return outcome\n"
            "if 'PACKAGE_A_MARKER' in os.environ:\n"
            "    MockDecisionsAdapter._receive = observed\n"
        )
    common = ("--run", "original", "--store", str(store))
    child = subprocess.Popen(
        [str(CLI), "run", "--config", str(config), *common, "--json"],
        env=dict(env, PACKAGE_A_MARKER=str(marker), PACKAGE_A_LEDGER=str(calls)),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while (
            not marker.exists() and child.poll() is None and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        assert marker.is_file(), child.poll()
        before, _ = call(env, "runs", "status", *common)
        reference = before["data"]["saved_run"]
        assert reference["run_id"] == "original"
        assert before["data"]["decisions_progress"]["untouched_requests"] == 1
        child.send_signal(interruption)
        assert child.wait(timeout=20) == (130 if interruption == signal.SIGINT else -9)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    after, _ = call(env, "runs", "status", *common)
    assert after["data"]["saved_run"] == reference
    assert after["run_status"] != "cancelled"
    wrong, _ = call(env, "resume", *common, "--expected-seal", "f" * 64, codes=(2,))
    assert wrong["status"] == "error" and accepted(store) == 2
    continued, _ = call(
        env,
        "resume",
        *common,
        "--expected-seal",
        reference["source_manifest_sha256"],
        "--mock-no-reconciliation",
        "--mock-no-retrieval",
        codes=(3,),
    )
    assert continued["data"]["saved_run"] == reference and accepted(store) == 3
    assert continued["data"]["decisions_progress"]["admitted_results"] == 6
    assert continued["data"]["decisions_progress"]["unresolved_requests"] == 1


@pytest.mark.skipif(os.name != "posix", reason="real signal to an installed child")
@pytest.mark.parametrize(
    ("mode", "action"),
    [
        ("live", "resume"),
        ("bulk_live", "resume"),
        ("bound", "resume"),
        ("live", "cancel"),
        ("live", "kill"),
        ("live", "rearm-kill"),
        ("live", "adapter"),
    ],
)
def test_interrupt_at_committed_local_boundary(
    tmp_path: Path, mode: str, action: str
) -> None:
    env = environment(tmp_path / "offline")
    store = tmp_path / "runs"
    spec = native_spec(tmp_path, sources=2).model_dump(mode="json")
    spec["execution"]["mode"] = "live" if mode == "bound" else mode
    config = tmp_path / "config.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    paused = tmp_path / "paused"
    workers_cancelled = tmp_path / "workers-cancelled"
    with (tmp_path / "offline" / "sitecustomize.py").open(
        "a", encoding="utf-8"
    ) as hook:
        hook.write(
            "\nimport asyncio, os, time\nfrom pathlib import Path\n"
            "from judgmentllm.execution.session import ExecutionSession\n"
            "from judgmentllm.providers.decisions_mock import MockDecisionsAdapter\n"
            "from judgmentllm.providers.protocol import ProviderInvocationCancelled\n"
            "from asyncio import TaskGroup\n"
            "if 'PACKAGE_A_BOUNDARY' in os.environ:\n"
            "    root = Path(os.environ['PACKAGE_A_BOUNDARY'])\n"
            "    base_abort = TaskGroup._abort\n"
            "    base_checkpoint = ExecutionSession.checkpoint\n"
            "    def abort(self):\n"
            "        base_abort(self)\n"
            "        (root / 'workers-cancelled').touch()\n"
            "    def checkpoint(self, stage, uid=''):\n"
            "        base_checkpoint(self, stage, uid)\n"
            "        if stage != 'after_submitting':\n"
            "            return\n"
            "        (root / 'paused').touch()\n"
            "        deadline = time.monotonic() + 15\n"
            "        while not (root / 'workers-cancelled').is_file():\n"
            "            if time.monotonic() >= deadline:\n"
            "                raise RuntimeError('workers did not stop')\n"
            "            time.sleep(0.01)\n"
            "    async def before_forward(self, *args, **kwargs):\n"
            "        (root / 'paused').touch()\n"
            "        try:\n"
            "            await asyncio.sleep(120)\n"
            "        except asyncio.CancelledError:\n"
            "            raise ProviderInvocationCancelled(invoked=False)\n"
            "    TaskGroup._abort = abort\n"
            "    if os.environ.get('PACKAGE_A_ADAPTER') == '1':\n"
            "        MockDecisionsAdapter.submit = before_forward\n"
            "    else:\n"
            "        ExecutionSession.checkpoint = checkpoint\n"
        )
    common = ("--run", "local-boundary", "--store", str(store))

    def interrupt(*args: str, killed: bool) -> dict[str, Any]:
        paused.unlink(missing_ok=True)
        workers_cancelled.unlink(missing_ok=True)
        child = subprocess.Popen(
            [str(CLI), *args, "--json"],
            env=dict(
                env,
                PACKAGE_A_BOUNDARY=str(tmp_path),
                PACKAGE_A_ADAPTER=str(int(action == "adapter")),
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 15
            while (
                not paused.exists()
                and child.poll() is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            assert paused.is_file(), child.poll()
            assert accepted(store) == 0
            current, _ = call(env, "runs", "status", *common)
            assert current["data"]["decisions_progress"]["unresolved_requests"] == 1
            if killed:
                child.kill()
            else:
                child.send_signal(signal.SIGINT)
            assert child.wait(timeout=20) == (-9 if killed else 130)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
        assert workers_cancelled.is_file() == (not killed)
        return current

    killed = action == "kill"
    continuation = ("resume", *common, "--expected-seal")
    if mode == "bound":
        identity = grouped_decisions_preparation_identity("local-boundary", store=store)
        prepared = prepare_grouped_decisions(
            config,
            run_id="local-boundary",
            store=store,
            preparation_identity=identity.preparation_identity,
        )
        assert prepared.saved_run is not None
        continuation = ("runs", "start", *common, "--preparation-seal")
        before = interrupt(
            *continuation, prepared.saved_run.source_manifest_sha256, killed=False
        )
    else:
        before = interrupt("run", "--config", str(config), *common, killed=killed)
    seal = before["data"]["saved_run"]["source_manifest_sha256"]
    after, _ = call(env, "runs", "status", *common)
    assert after["data"]["saved_run"] == before["data"]["saved_run"]
    assert after["data"]["decisions_progress"]["unresolved_requests"] == int(killed)
    assert after["data"]["decisions_progress"]["untouched_requests"] == (
        1 if killed else 2
    )
    if mode == "live" and action == "resume" and sys.platform == "linux":
        cut, _ = call(env, "results", "publish-decisions", *common, "--snapshot")
        physical, _ = call(
            env,
            "results",
            "read-decisions",
            *common,
            "--kind",
            "physical",
            "--handoff-sha256",
            cut["data"]["handoff_sha256"],
        )
        rows = [json.loads(line) for line in physical["data"]["jsonl"].splitlines()]
        assert len(rows) == 2
        assert all(
            row["invocation_evidence"] == "not_started"
            and row["selected_usage"] is None
            for row in rows
        )
    if action == "cancel":
        terminal, _ = call(env, "runs", "cancel", *common)
        assert terminal["run_status"] == "cancelled"
        assert terminal["data"]["cancelled_tasks"] == 6
    if action == "rearm-kill":
        interrupt(*continuation, seal, killed=True)
        after_rearm, _ = call(env, "runs", "status", *common)
        assert after_rearm["data"]["decisions_progress"]["unresolved_requests"] == 1
    continued, _ = call(
        env,
        *continuation,
        seal,
        codes=(0,) if action in {"resume", "adapter"} else (3,),
    )
    assert continued["data"]["saved_run"] == before["data"]["saved_run"]
    assert continued["data"]["attempts"] == 2
    assert (
        accepted(store)
        == {"resume": 2, "adapter": 2, "kill": 1, "rearm-kill": 1, "cancel": 0}[action]
    )
    with Repository(store) as repository:
        records = list(repository.iter_attempts("local-boundary"))
        assert all(record.attempt_number == 1 for record in records)
    if action == "resume" and sys.platform == "linux":
        cut, _ = call(env, "results", "publish-decisions", *common, "--snapshot")
        physical, _ = call(
            env,
            "results",
            "read-decisions",
            *common,
            "--kind",
            "physical",
            "--handoff-sha256",
            cut["data"]["handoff_sha256"],
        )
        rows = [json.loads(line) for line in physical["data"]["jsonl"].splitlines()]
        assert len(rows) == 2 and all(row["selected_usage"] is not None for row in rows)
        assert len({row["identity"]["attempt_id"] for row in rows}) == 2
        if mode == "bulk_live":
            assert len({row["reservation"]["event_seq"] for row in rows}) == 2


@pytest.mark.skipif(
    sys.platform != "linux", reason="verified Decisions snapshot filesystem support"
)
def test_grouped_retry_eligibility_observes_shared_physical_budget(
    tmp_path: Path,
) -> None:
    env = environment(tmp_path / "offline")
    store = tmp_path / "runs"
    config = tmp_path / "config.json"
    config.write_text(native_spec(tmp_path).model_dump_json(), encoding="utf-8")
    fixture = tmp_path / "refusal.json"
    fixture.write_text(
        '{"members":{"00":{"outcome":"refusal"},"01":{"outcome":"refusal"}}}',
        encoding="utf-8",
    )
    common = ("--run", "sibling-budget", "--store", str(store))
    mock = ("--mock-fixture", str(fixture))
    call(env, "run", "--config", str(config), *common, *mock, codes=(3,))

    def inspect() -> tuple[str, list[dict[str, Any]]]:
        cut, _ = call(env, "results", "publish-decisions", *common, "--snapshot")
        digest = cut["data"]["handoff_sha256"]
        found, _ = call(
            env, "runs", "decisions-eligibility", *common, "--handoff-sha256", digest
        )
        return digest, found["data"]["members"]

    _, members = inspect()
    selected, sibling = [
        m["task_id"] for m in members if m["disposition"] == "eligible"
    ]
    for number in (1, 2):
        digest, _ = inspect()
        call(
            env,
            "runs",
            "retry-decisions",
            *common,
            "--operation-id",
            f"retry-{number}",
            "--handoff-sha256",
            digest,
            "--task",
            selected,
            *mock,
            codes=(3,),
        )
    digest, members = inspect()
    row = next(m for m in members if m["task_id"] == sibling)
    assert (row["disposition"], row["reason"]) == (
        "ineligible",
        "attempt_budget_exhausted",
    )
    call(
        env,
        "runs",
        "retry-decisions",
        *common,
        "--operation-id",
        "other-member",
        "--handoff-sha256",
        digest,
        "--all-eligible",
        "--register-only",
        codes=(2,),
    )
    assert accepted(store) == 3
