"""Exercise verified original Messages waves and explicit partitioned retries."""

import json
import os
import sqlite3
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from socket import SHUT_WR, socketpair

import pytest
from fixture_artifacts import snapshot
from test_anthropic_comparative_batch_cli import CJ, MECHANISM, study_spec
from test_anthropic_ordinary_comparative_batch import verify_cut
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_ordinary_sonnet_batch import prepare_case
from test_anthropic_original_waves_cli import (
    _audit,  # pyright: ignore[reportPrivateUsage]
    _posts,  # pyright: ignore[reportPrivateUsage]
    _status,  # pyright: ignore[reportPrivateUsage]
    prepare,
)
from test_anthropic_study_batch_cli import BATCH, HAIKU, SONNET, cli
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import companion, records

from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import (
    ReadOnlyRepository,
    Repository,
    run_directory_path,
)
from scripts.anthropic_batch_fixture import Service, write_case


def _small_640_wave(root: Path) -> tuple[Service, tuple[str, ...]]:
    spec = json.loads(write_case(root, capture="full", count=4).read_bytes())
    spec.update(
        model=HAIKU,
        generation={"max_output_tokens": 2048},
        prompt={"structured_output": "native", "native_mechanism": MECHANISM},
    )
    # Exceed the single-job pilot's byte ceiling, using the unmodified 640 seal.
    responses = Path(spec["input"])
    responses.write_bytes(
        b"".join(
            canonical_bytes(row | {"text": row["text"] * 1800}) + b"\n"
            for row in records(responses)
        )
    )
    service, scope, manifest = prepare_case(root, spec)
    sealed = json.loads(manifest.read_bytes())
    assert sealed["ordinary_partition"]["max_requests"] == 640
    assert sealed["batch_shard_count"] == 1
    assert sealed["batch_member_count"] == 4
    service.set("expire_positions_by_job", {"1": [0]})
    return service, scope


def test_installed_original_only_rejects_retry_after_status(tmp_path: Path) -> None:
    service, scope = _small_640_wave(tmp_path)
    prepared = cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--original-only",
        mode="closed",
        fault="forbid_ordinary_auth",
        code=3,
    )["data"]
    assert prepared["batch"]["jobs"] == 1
    assert prepared["batch"]["accepted_jobs"] == 0
    assert "original_audit" not in prepared
    assert service.events() == []
    advance = ("collect", "--wait", "--advance-waves", "--wait-seconds", "10")
    ordinary(
        tmp_path,
        "batch",
        *advance,
        *scope,
        "--original-only",
        fault="after_ordinary_create_binding",
        code=77,
    )
    original_status = ordinary(tmp_path, "batch", "resume", *scope, "--original-only")[
        "data"
    ]
    assert original_status["batch"]["accepted_jobs"] == 1
    ordinary(tmp_path, "batch", "collect", *scope, "--original-only")
    original = _audit(tmp_path, scope)
    assert len(records(companion(original, "jobs.jsonl"))) == 1

    # An explicit CLI writer acquires the same run after the R-style status
    # read. Stop it once it has registered the retry, then after acceptance
    # is durable but before the child job has been projected.
    observed = _status(tmp_path, scope)
    assert observed["batch"]["jobs"] == observed["batch"]["accepted_jobs"] == 1
    bundle = original["manifest"]["bundle_id"]
    retry = (
        "batch",
        "retry",
        *scope,
        "--bundle-id",
        bundle,
        "--retry-id",
        "after-status",
    )
    store = tmp_path / "store"
    for fault, posts in (
        ("after_anthropic_retry_attempts", 1),
        ("after_ordinary_create_binding", 2),
    ):
        ordinary(tmp_path, *retry, fault=fault, code=77)
        assert _posts(service) == [("POST", BATCH)] * posts
        with ReadOnlyRepository(
            store, preserve_files=True, allow_wal_appends=True
        ) as repository:
            assert (
                repository.connection.execute(
                    "SELECT count(*) FROM retry_operations"
                ).fetchone()[0]
                == 1
            )
            assert (
                repository.connection.execute(
                    "SELECT count(*) FROM submissions WHERE certainty='accepted'"
                ).fetchone()[0]
                == 1
            )
        before, traffic = snapshot(store), service.events()
        for command in (("collect",), ("collect", "--wait"), ("resume",), advance):
            result = cli(
                tmp_path,
                "batch",
                *command,
                *scope,
                "--original-only",
                mode="closed",
                fault="forbid_ordinary_auth",
                code=2,
            )
            assert result["error"]["category"] == "validation"
            assert "a retry is registered" in result["error"]["message"]
            assert result["data"] == {}
            assert service.events() == traffic
            assert snapshot(store) == before

    with Repository(store) as repository, ExecutorOwnership(repository, "001"):
        blocked = cli(
            tmp_path,
            "batch",
            "resume",
            *scope,
            "--original-only",
            mode="closed",
            fault="forbid_ordinary_auth",
            code=1,
        )
        assert "ownership is unavailable" in blocked["error"]["message"]

    # A normal CLI collector can recover and collect the authorized child.
    combined = ordinary(tmp_path, "batch", "collect", *scope, "--wait")["data"]
    assert combined["batch"]["accepted_jobs"] == 2
    assert _posts(service) == [("POST", BATCH)] * 2
    assert (
        _audit(tmp_path, scope, "--bundle-id", bundle)["manifest"]
        == original["manifest"]
    )


@pytest.mark.parametrize(
    ("command", "code", "comparative"),
    [
        (("collect",), 0, False),
        (("resume",), 0, False),
        (("collect", "--wait", "--advance-waves", "--wait-seconds", "10"), 3, False),
        (("resume",), 0, True),
    ],
    ids=("collect", "resume", "advancing-wait-deadline", "comparative-resume"),
)
def test_installed_original_only_reports_owned_status(
    tmp_path: Path, command: tuple[str, ...], code: int, comparative: bool
) -> None:
    if comparative:
        service, scope, _, original, _ = _settled(tmp_path, True)
    else:
        service, scope = _small_640_wave(tmp_path)
        ordinary(tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves")
        original = _audit(tmp_path, scope)
    bundle = original["manifest"]["bundle_id"]
    original_members = records(companion(original, "members.jsonl"))
    expired_uid = original_members[0]["preparation"]["request_uid"]
    before = _status(tmp_path, scope)
    jobs = 2 if comparative else 1
    assert before["batch"]["jobs"] == before["batch"]["accepted_jobs"] == jobs

    # Register and retain a retry after the reader closes its owned session
    # but before it can build or emit its JSON response.
    controller, worker = socketpair()
    with controller, worker, ThreadPoolExecutor(max_workers=1) as executor:
        controller.settimeout(60)
        response = executor.submit(
            ordinary,
            tmp_path,
            "batch",
            *command,
            *scope,
            "--original-only",
            fault="retry_after_wave_release_at_deadline"
            if code
            else "retry_after_wave_release",
            code=code,
            timeout=150,
            wave_sync_fd=worker.fileno(),
        )
        # Wake the reader promptly if the subprocess exits before releasing ownership.
        response.add_done_callback(lambda _: worker.sendall(b"E"))
        try:
            try:
                signal = controller.recv(1)
            except TimeoutError:
                pytest.fail("Original-only CLI did not release ownership within 60s")
            if signal == b"E":
                response.result()
                pytest.fail("Original-only CLI exited without releasing ownership")
            assert signal == b"R"
            ordinary(
                tmp_path,
                "batch",
                "retry",
                *scope,
                "--bundle-id",
                bundle,
                "--retry-id",
                "after-release",
                "--request-uid",
                expired_uid,
                fault="after_ordinary_create_binding",
                code=77,
            )
            assert _posts(service) == [("POST", BATCH)] * (jobs + 1)
            assert _status(tmp_path, scope)["batch"]["jobs"] == jobs + 1
        finally:
            controller.sendall(b"W")
            controller.shutdown(SHUT_WR)
        observed = response.result()["data"]

    assert observed["batch"] == before["batch"]
    assert observed["original_jobs"] == before["original_jobs"]
    assert observed["collection"] == before["collection"]
    reference = observed["original_audit"]
    assert reference["schema_version"] == 1
    named = _audit(tmp_path, scope, "--bundle-id", reference["bundle_id"])
    assert named["manifest"]["schema_version"] == 3
    assert named["manifest"]["bundle_id"] == reference["bundle_id"]
    assert (
        named["manifest"]["cut"]["source_manifest_sha256"]
        == observed["source_manifest_sha256"]
    )
    assert (
        bytes_digest(Path(named["manifest_path"]).read_bytes())
        == reference["audit_manifest_sha256"]
    )
    assert len(records(companion(named, "jobs.jsonl"))) == jobs
    members = records(companion(named, "members.jsonl"))
    assert members == original_members
    usage = [row["evidence"]["usage"] for row in members]
    assert len({row["observation_id"] for row in usage}) == len(members) == 4
    assert sum(row["input_tokens"] or 0 for row in usage) == (7 if comparative else 21)
    assert (
        companion(named, "results.jsonl").read_bytes()
        == companion(original, "results.jsonl").read_bytes()
    )
    seal = observed["source_manifest_sha256"]
    if comparative:
        reader = (
            cli(tmp_path, "installed-identity", mode="closed")["data"]
            if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
            else None
        )
        assert len(records(verify_cut(tmp_path, scope, named, reader, seal))) == 4
    elif command == ("collect",):
        destination = tmp_path / "rubric-schedule"
        destination.mkdir()
        schedule = cli(
            tmp_path,
            "batch",
            "rubric-schedule",
            *scope,
            "--source-manifest-sha256",
            seal,
            "--bundle-id",
            reference["bundle_id"],
            "--audit-manifest-sha256",
            reference["audit_manifest_sha256"],
            "--destination",
            str(destination),
            "--require-settled",
            mode="closed",
            fault="forbid_ordinary_auth",
        )["data"]
        assert schedule["audit"]["bundle_id"] == reference["bundle_id"]
        assert schedule["row_count"] == 8
    assert (
        _audit(tmp_path, scope, "--bundle-id", bundle)["manifest"]
        == original["manifest"]
    )


def test_installed_original_only_wait_publishes_one_partial_audit(
    tmp_path: Path,
) -> None:
    service, scope, _ = prepare(tmp_path, False)
    service.set("status", "in_progress")
    response = ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--original-only",
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "65",
        code=3,
        fault="advance_wait_clock",
    )
    status = response["data"]
    assert status["batch"]["jobs"] == 2 and status["batch"]["accepted_jobs"] == 1
    assert _posts(service) == [("POST", BATCH)]
    assert service.events().count(("GET", BATCH + "/msgbatch_1")) == 3
    reference = status["original_audit"]
    audits = Path(response["artifacts"]["run_directory"]) / "batch/audits"
    assert [path.stem for path in audits.glob("*.json")] == [reference["bundle_id"]]
    named = _audit(tmp_path, scope, "--bundle-id", reference["bundle_id"])
    assert (
        bytes_digest(Path(named["manifest_path"]).read_bytes())
        == reference["audit_manifest_sha256"]
    )
    assert records(companion(named, "results.jsonl")) == []
    assert all(
        row["evidence"] is None for row in records(companion(named, "members.jsonl"))
    )


@pytest.mark.parametrize("jobs", [1, 2], ids=["first-create", "second-create"])
def test_installed_original_only_withholds_audit_until_create_recovery(
    tmp_path: Path, jobs: int
) -> None:
    previous = None
    if jobs == 1:
        service, scope = _small_640_wave(tmp_path)
        interrupted = ("collect", "--wait", "--advance-waves", "--wait-seconds", "10")
    else:
        service, scope, _ = prepare(tmp_path, False)
        ordinary(tmp_path, "batch", "submit", *scope, code=3)
        previous = _audit(tmp_path, scope)
        interrupted = ("resume",)
    ordinary(
        tmp_path,
        "batch",
        *interrupted,
        *scope,
        "--original-only",
        fault="after_ordinary_create_binding",
        code=77,
    )
    posts = [("POST", BATCH)] * jobs
    assert _posts(service) == posts
    traffic = service.events()

    overdue = cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--original-only",
        "--wait",
        "--advance-waves",
        "--wait-seconds",
        "10",
        mode="closed",
        fault="elapsed_preflight",
        code=3,
    )
    data = overdue["data"]
    assert service.events() == traffic
    assert data["batch"]["accepted_jobs"] == jobs - 1
    assert data["batch"]["recovery_required"]
    assert [job["state"] for job in data["original_jobs"]] == ["accepted"] * jobs
    assert [
        job["acceptance"]["create_receipt"]["remote_id"]
        for job in data["original_jobs"]
    ] == [f"msgbatch_{index}" for index in range(1, jobs + 1)]
    assert "original_audit" not in data
    assert "original_wave_create_recovery_required" in data["collection"]["codes"]
    audits = Path(overdue["artifacts"]["run_directory"]) / "batch/audits"
    prior_bundles: set[str] = (
        {str(previous["manifest"]["bundle_id"])} if previous else set()
    )
    assert {path.stem for path in audits.glob("*.json")} == prior_bundles

    resumed = ordinary(tmp_path, "batch", "resume", *scope, "--original-only")["data"]
    assert _posts(service) == posts
    assert resumed["batch"]["accepted_jobs"] == jobs
    assert resumed["original_jobs"] == data["original_jobs"]
    assert (
        "original_wave_create_recovery_required" not in resumed["collection"]["codes"]
    )
    reference = resumed["original_audit"]
    assert {path.stem for path in audits.glob("*.json")} == prior_bundles | {
        reference["bundle_id"]
    }
    named = _audit(tmp_path, scope, "--bundle-id", reference["bundle_id"])
    assert (
        bytes_digest(Path(named["manifest_path"]).read_bytes())
        == reference["audit_manifest_sha256"]
    )
    for audited, job in zip(
        records(companion(named, "jobs.jsonl")), resumed["original_jobs"], strict=True
    ):
        assert audited["preparation"]["shard_id"] == job["shard_id"]
        assert audited["submission_id"] == job["acceptance"]["submission_id"]
        assert audited["remote_id"] == job["acceptance"]["create_receipt"]["remote_id"]
    if previous is not None:
        reopened = _audit(
            tmp_path, scope, "--bundle-id", previous["manifest"]["bundle_id"]
        )
        assert reopened["manifest"] == previous["manifest"]


def _settled(root: Path, comparative: bool, *, check_pending: bool = False):
    if comparative:
        service = Service(root / "service.sqlite")
        service.set("original_wave_requests", 2)
        first = records(CJ / "pairs_demo.jsonl")[0]
        reverse = records(CJ / "pairs_reversal_demo.jsonl")[0]
        pairs = root / "pairs.jsonl"
        pairs.write_bytes(
            b"".join(
                canonical_bytes(row) + b"\n"
                for row in (
                    first,
                    reverse,
                    *(
                        first
                        | {
                            "pair_uid": f"{index:04}",
                            "source_pair_uid": first["pair_uid"],
                            "repetition_index": index,
                        }
                        for index in (1, 2)
                    ),
                )
            )
        )
        spec = study_spec(SONNET)
        spec["pairs"]["path"] = str(pairs)
        spec["capture"] = "full"
        service, scope, manifest = prepare_case(root, spec)
        service.set("pairwise", True)
        seal = bytes_digest(manifest.read_bytes())
    else:
        service, scope, seal = prepare(root, False)
    service.set(
        "expire_positions_by_job",
        {"1": [0, 1] if comparative else [0], "2": [0]},
    )
    if check_pending:
        ordinary(root, "batch", "submit", *scope, code=3)
        ordinary(root, "batch", "resume", *scope, code=3)
        pending_bundle = _audit(root, scope)["manifest"]["bundle_id"]
        before = service.events()
        ordinary(
            root,
            "batch",
            "retry",
            *scope,
            "--bundle-id",
            pending_bundle,
            "--retry-id",
            "pending",
            code=2,
        )
        assert service.events() == before
        ordinary(root, "batch", "collect", *scope, "--wait")
    else:
        ordinary(root, "batch", "collect", *scope, "--wait", "--advance-waves")
    original = _audit(root, scope)
    source = ("--bundle-id", original["manifest"]["bundle_id"])
    return service, scope, seal, original, source


@pytest.mark.parametrize(
    "comparative", [False, True], ids=["haiku-rubric", "sonnet-comparative"]
)
def test_installed_wave_retry_preserves_original_cut_and_physical_usage(
    tmp_path: Path, comparative: bool
):
    service, scope, seal, original, source = _settled(
        tmp_path, comparative, check_pending=True
    )
    original_jobs = _status(tmp_path, scope)["original_jobs"]
    old_companions = {
        file["name"]: companion(original, file["name"]).read_bytes()
        for file in original["manifest"]["files"]
    }
    before = service.events()
    selection = cli(
        tmp_path, "batch", "retry", *scope, *source, "--inspect", mode="closed"
    )["data"]
    eligible = [
        row for row in selection["requests"] if row["reason"] == "verified_expiration"
    ]
    successful = [row for row in selection["requests"] if row["reason"] == "successful"]
    assert len(eligible) == (3 if comparative else 2)
    assert len(eligible) + len(successful) == 4

    retry = ("batch", "retry", *scope, *source, "--retry-id", "retry-001")
    selected = eligible
    exact = (
        *retry,
        *(
            flag
            for row in reversed(selected)
            for flag in ("--request-uid", row["request_uid"])
        ),
    )
    proof_option = "--expected-create-proof-sha256"
    ordinary(tmp_path, *retry, "--request-uid", successful[0]["request_uid"], code=2)
    ordinary(
        tmp_path, *exact, proof_option, original_jobs[0]["create_proof_sha256"], code=2
    )
    cli(tmp_path, *exact, mode="ordinary-replaced", code=2)
    with closing(sqlite3.connect(tmp_path / "store/registry.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM retry_operations").fetchone() == (0,)
    assert service.events() == before

    exact += (proof_option, selection["create_proof_sha256"])
    if not comparative:
        ordinary(tmp_path, *exact, fault="after_anthropic_retry_attempts", code=77)
        with closing(sqlite3.connect(tmp_path / "store/registry.sqlite3")) as db:
            assert db.execute(
                "SELECT count(*) FROM attempts WHERE authorization_id='retry-001'"
            ).fetchone() == (2,)
        ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
        assert service.events() == before
    ordinary(tmp_path, *exact, fault="after_ordinary_create_binding", code=77)
    assert _posts(service) == [("POST", BATCH)] * 3
    parent_wire = {
        row["custom_id"]: row["params"]
        for ordinal in (1, 2)
        for row in json.loads(service.body(ordinal))["requests"]
    }
    child_wire = json.loads(service.body(3))["requests"]
    assert [row["params"] for row in child_wire] == [
        parent_wire[row["member_key"]] for row in selected[:2]
    ]
    assert all(row["custom_id"] not in parent_wire for row in child_wire)

    traffic = service.events()
    cli(tmp_path, *exact, mode="ordinary-replaced", code=2)
    cli(
        tmp_path, "batch", "collect", *scope, "--wait", mode="ordinary-replaced", code=2
    )
    assert service.events() == traffic
    if not comparative:
        recovered = ordinary(tmp_path, *exact)["data"]
        assert recovered["create_receipt"]["remote_id"] == "msgbatch_3"
        assert (
            recovered["retried_requests"] == 2 and recovered["successful_requests"] == 0
        )
        assert service.events() == traffic

    intermediate = None
    if comparative:
        # Recover the first acknowledgment in collection. The prepared later
        # job stays idle until the original explicit command is repeated.
        partial = ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)[
            "data"
        ]
        assert partial["batch"]["accepted_jobs"] == 3
        intermediate = _audit(tmp_path, scope)
        prepared_jobs = records(companion(intermediate, "jobs.jsonl"))
        assert len(prepared_jobs) == 4
        assert prepared_jobs[2]["remote_id"] == "msgbatch_3"
        assert prepared_jobs[3]["remote_id"] is None
        assert _posts(service) == [("POST", BATCH)] * 3
        before_next = service.events()
        ordinary(tmp_path, "batch", "resume", *scope, code=3)
        ordinary(tmp_path, *exact[:-2], code=2)
        assert service.events() == before_next

        ordinary(tmp_path, *exact, fault="after_ordinary_create_binding", code=77)
        assert _posts(service) == [("POST", BATCH)] * 4
        child_wire += json.loads(service.body(4))["requests"]
        assert [row["params"] for row in child_wire] == [
            parent_wire[row["member_key"]] for row in selected
        ]
        assert len({row["custom_id"] for row in child_wire}) == 3
        assert all(row["custom_id"] not in parent_wire for row in child_wire)
        after_forward = service.events()
        recovered = ordinary(tmp_path, *exact)["data"]
        assert recovered["retried_requests"] == 3
        assert recovered["successful_requests"] == 2
        assert recovered["create_receipt"]["remote_id"] == "msgbatch_4"
        assert recovered["retry_shard_ids"] == [
            job["preparation"]["shard_id"] for job in prepared_jobs[2:]
        ]
        assert service.events() == after_forward

    collected = ordinary(tmp_path, "batch", "collect", *scope, "--wait")["data"]
    assert collected["batch"]["accepted_jobs"] == (4 if comparative else 3)
    assert collected["original_jobs"] == original_jobs
    settled_events = service.events()
    ordinary(tmp_path, "batch", "collect", *scope, "--wait")
    repeated = ordinary(tmp_path, *exact)["data"]
    assert (
        repeated["selected_requests"]
        == repeated["successful_requests"]
        == len(selected)
    )
    assert repeated["eligible_requests"] == len(eligible)
    assert repeated["create_receipt"]["remote_id"] == (
        "msgbatch_4" if comparative else "msgbatch_3"
    )
    if not comparative:
        assert (
            cli(tmp_path, "batch", "status", *scope, mode="closed")["run_status"]
            == "completed"
        )
    cli(tmp_path, *exact, mode="ordinary-replaced", code=2)
    assert service.events() == settled_events

    reopened = _audit(tmp_path, scope, *source)
    assert reopened["manifest"] == original["manifest"]
    for name, content in old_companions.items():
        assert companion(reopened, name).read_bytes() == content
    combined = _audit(tmp_path, scope)
    old_members = records(companion(original, "members.jsonl"))
    members = records(companion(combined, "members.jsonl"))
    assert members[:4] == old_members
    by_uid = {m["preparation"]["request_uid"]: m for m in old_members}
    for child, candidate in zip(members[4:], selected, strict=True):
        prepared = child["preparation"]
        assert prepared["request_uid"] == candidate["request_uid"]
        parent = by_uid[prepared["request_uid"]]
        assert prepared["parent_receipt_sha256"] == bytes_digest(
            canonical_bytes(parent["evidence"])
        )
        assert child["evidence"]["provider_result"] == "succeeded"
    usage = [row["evidence"]["usage"] for row in members]
    assert len({row["observation_id"] for row in usage}) == len(members)
    assert [row["input_tokens"] for row in usage] == [
        None,
        None if comparative else 7,
        None,
        7,
        *([7] * len(selected)),
    ]
    assert all(
        row["reported_cost"] is None and row["estimated_cost"] is None for row in usage
    )
    old_results = records(companion(original, "results.jsonl"))
    results = records(companion(combined, "results.jsonl"))
    assert results[: len(old_results)] == old_results
    assert len(results[len(old_results) :]) == (3 if comparative else 4)
    assert all(row["status"] == "complete" for row in results[len(old_results) :])
    if comparative:
        reader = (
            cli(tmp_path, "installed-identity", mode="closed")["data"]
            if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
            else None
        )
        crosswalk = records(verify_cut(tmp_path, scope, combined, reader, seal))
        original_crosswalk = records(
            verify_cut(tmp_path, scope, original, reader, seal)
        )
        assert crosswalk[:4] == original_crosswalk
        assert intermediate is not None
        combined_cut = ("--bundle-id", intermediate["manifest"]["bundle_id"])
        assert (
            _audit(tmp_path, scope, *combined_cut)["manifest"]
            == intermediate["manifest"]
        )
        assert (
            records(verify_cut(tmp_path, scope, intermediate, reader, seal))
            == crosswalk
        )
        assert all(
            row["winner_id"] == row["presented_order"][0]
            and row["p_left"] is None
            and row["p_right"] is None
            and row["p_tie"] is None
            for row in results[len(old_results) :]
        )
        by_attempt = {row["attempt_id"]: row for row in crosswalk}
        for child, candidate in zip(crosswalk[4:], selected, strict=True):
            parent = by_attempt[candidate["original_attempt_id"]]
            assert child["attempt_number"] == 2
            for key in (
                "pair_id",
                "task_id",
                "request_uid",
                "original_order",
                "presented_order",
            ):
                assert child[key] == parent[key]


def test_installed_wave_retry_lost_ack_retains_slot(tmp_path: Path):
    service, scope, _, _, source = _settled(tmp_path, False)
    selection = cli(
        tmp_path, "batch", "retry", *scope, *source, "--inspect", mode="closed"
    )["data"]
    uid = selection["requests"][0]["request_uid"]
    retry = ("batch", "retry", *scope, *source, "--request-uid", uid, "--retry-id")
    ordinary(tmp_path, *retry, "retry-001", fault="after_batch_forward", code=77)
    assert _posts(service) == [("POST", BATCH)] * 3
    traffic = service.events()
    one_job = ordinary(tmp_path, *retry, "retry-001", "--wait-seconds", "10", code=2)
    assert "registered multi-job" in one_job["error"]["message"]
    cli(tmp_path, *retry, "retry-001", mode="ordinary-replaced", code=2)
    pending = ordinary(tmp_path, *retry, "retry-001", code=3)["data"]
    assert pending.get("create_receipt") is None and pending["retried_requests"] == 0
    assert len(pending["original_jobs"]) == 2
    assert all(job["state"] == "accepted" for job in pending["original_jobs"])
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    ordinary(tmp_path, *retry, "retry-002", code=2)
    assert service.events() == traffic


@pytest.mark.parametrize("comparative", [False, True], ids=["rubric", "comparative"])
def test_installed_wait_advances_registered_retry(tmp_path: Path, comparative: bool):
    if comparative:
        service, scope, seal, original, source = _settled(tmp_path, True)
        original_count, selected = 2, 3
    else:
        original_count, selected = 3, 6
        service, scope, seal = prepare(tmp_path, False, jobs=original_count)
        service.set("expire_positions_by_job", {str(i): [0, 1] for i in (1, 2, 3)})
        ordinary(tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves")
        original = _audit(tmp_path, scope)
        source = ("--bundle-id", original["manifest"]["bundle_id"])
    choice = cli(
        tmp_path, "batch", "retry", *scope, *source, "--inspect", mode="closed"
    )["data"]
    eligible = [
        row for row in choice["requests"] if row["reason"] == "verified_expiration"
    ]
    assert len(eligible) == selected
    retry = ("batch", "retry", *scope, *source, "--retry-id", "wait")
    exact = (
        *retry,
        "--expected-create-proof-sha256",
        choice["create_proof_sha256"],
        *(flag for row in eligible for flag in ("--request-uid", row["request_uid"])),
    )
    wait = ("--wait-seconds", "20")
    before = service.events()
    missing = ordinary(tmp_path, *exact, *wait, code=2)
    assert "registered multi-job" in missing["error"]["message"]
    assert service.events() == before
    if comparative:
        ordinary(tmp_path, *exact, fault="after_ordinary_create_binding", code=77)
    else:
        ordinary(tmp_path, *exact, fault="after_anthropic_retry_attempts", code=77)
        assert service.events() == before
        ordinary(
            tmp_path, *exact, *wait, fault="after_ordinary_create_binding", code=77
        )
    first_retry = original_count + 1
    final_job = original_count + (selected + 1) // 2
    assert _posts(service) == [("POST", BATCH)] * first_retry
    before = service.events()
    wrong_selection = ordinary(tmp_path, *exact[:-2], *wait, code=2)
    assert "different retry command" in wrong_selection["error"]["message"]
    wrong_account = cli(tmp_path, *exact, *wait, mode="ordinary-replaced", code=2)
    assert (
        "requires its original ANTHROPIC_API_KEY" in wrong_account["error"]["message"]
    )
    assert service.events() == before

    ordinary(tmp_path, *exact, *wait, fault="after_batch_cursor", code=77)
    assert _status(tmp_path, scope)["batch"]["accepted_jobs"] == first_retry
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    assert _posts(service) == [("POST", BATCH)] * first_retry

    service.set("status_by_job", {str(final_job): "in_progress"})
    accepted = ordinary(tmp_path, *exact, *wait, fault="advance_wait_clock", code=3)[
        "data"
    ]
    assert accepted["create_receipt"]["remote_id"] == f"msgbatch_{final_job}"
    assert accepted["retried_requests"] == accepted["selected_requests"] == selected
    assert accepted["successful_requests"] == 2 * (final_job - first_retry)
    assert accepted["batch"]["accepted_jobs"] == final_job
    assert _posts(service) == [("POST", BATCH)] * final_job

    service.set("status_by_job", {})
    settled = ordinary(tmp_path, *exact, *wait)["data"]
    assert settled["create_receipt"] == accepted["create_receipt"]
    assert settled["successful_requests"] == selected
    assert settled["remaining_failed_requests"] == 0
    assert settled["original_jobs"] == accepted["original_jobs"]
    before = service.events()
    assert ordinary(tmp_path, *exact, *wait)["data"] == settled
    assert service.events() == before
    assert _posts(service) == [("POST", BATCH)] * final_job
    parents = {
        row["custom_id"]: row["params"]
        for job in range(1, first_retry)
        for row in json.loads(service.body(job))["requests"]
    }
    sent = [
        row
        for job in range(first_retry, final_job + 1)
        for row in json.loads(service.body(job))["requests"]
    ]
    assert [row["params"] for row in sent] == [
        parents[row["member_key"]] for row in eligible
    ]
    assert len({row["custom_id"] for row in sent}) == selected
    assert all(row["custom_id"] not in parents for row in sent)
    assert _audit(tmp_path, scope, *source)["manifest"] == original["manifest"]
    combined = _audit(tmp_path, scope)
    old = records(companion(original, "members.jsonl"))
    members = records(companion(combined, "members.jsonl"))
    assert members[: len(old)] == old
    usage = [member["evidence"]["usage"] for member in members]
    assert len({row["observation_id"] for row in usage}) == len(old) + selected
    assert [row["input_tokens"] for row in usage[len(old) :]] == [7] * selected
    if comparative:
        reader = (
            cli(tmp_path, "installed-identity", mode="closed")["data"]
            if os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
            else None
        )
        crosswalk = records(verify_cut(tmp_path, scope, combined, reader, seal))
        by_attempt = {row["attempt_id"]: row for row in crosswalk}
        for child, parent in zip(crosswalk[len(old) :], eligible, strict=True):
            assert child["attempt_number"] == 2
            prior = by_attempt[parent["original_attempt_id"]]
            for key in ("request_uid", "task_id", "original_order", "presented_order"):
                assert child[key] == prior[key]


@pytest.mark.parametrize("boundary", ["deadline", "first-retry-member"])
def test_installed_retry_wait_rechecks_at_create_forward(tmp_path: Path, boundary: str):
    service, scope, _ = prepare(tmp_path, False, jobs=3)
    service.set("expire_positions_by_job", {str(i): [0, 1] for i in (1, 2, 3)})
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves")
    original = _audit(tmp_path, scope)
    retry = (
        "batch",
        "retry",
        *scope,
        "--bundle-id",
        original["manifest"]["bundle_id"],
        "--retry-id",
        "boundary",
    )
    for _ in range(2):
        ordinary(tmp_path, *retry, code=3)
        ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)

    wait = (*retry, "--wait-seconds", "20")
    before = service.events()
    if boundary == "deadline":
        partial = ordinary(tmp_path, *wait, fault="expire_at_create_boundary", code=3)[
            "data"
        ]
        assert partial["create_receipt"]["remote_id"] == "msgbatch_5"
        assert service.events() == [*before, ("DEADLINE", "create")]
    else:
        combined = _audit(tmp_path, scope)
        first_child = records(companion(combined, "members.jsonl"))[6]
        reference = f"batch/members/{first_child['preparation']['member_key']}.json"
        path = run_directory_path(tmp_path / "store", "001") / reference
        saved = path.read_bytes()
        service.set("remove_wave_reference", reference)
        ordinary(tmp_path, *wait, fault="lose_earlier_wave_evidence", code=1)
        assert not path.exists()
        assert service.events() == before
        path.write_bytes(saved)

    before = service.events()
    held = ordinary(tmp_path, *wait, code=3)["data"]
    assert held["batch"]["unresolved_operations"] == 1
    assert held["retried_requests"] == held["successful_requests"] == 4
    assert held["selected_requests"] == 6
    assert held["create_receipt"]["remote_id"] == "msgbatch_5"
    assert service.events() == before
    assert _posts(service) == [("POST", BATCH)] * 5


def _encode_requests(requests: Sequence[dict[str, object]]) -> bytes:
    return json.dumps(
        {"requests": requests}, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


@pytest.mark.parametrize("boundary", ["requests", "encoded-bytes"])
def test_installed_wave_retry_sealed_limit_across_three_jobs(
    tmp_path: Path, boundary: str
):
    service = Service(tmp_path / "service.sqlite")
    config = write_case(tmp_path, capture="full", count=8)
    spec = json.loads(config.read_bytes())
    spec.update(
        model=HAIKU,
        generation={"max_output_tokens": 2048},
        prompt={"structured_output": "native", "native_mechanism": MECHANISM},
    )
    path = Path(spec["input"])
    items = records(path)
    items[-1]["text"] += "x"
    path.write_bytes(b"".join(canonical_bytes(row) + b"\n" for row in items))

    service.set("original_wave_requests", 3)
    if boundary == "encoded-bytes":
        # Seal the retry's test limit at the length of a real encoded three-row
        # input. A fourth row is allowed by the count limit in this case.
        probe = tmp_path / "probe"
        probe.mkdir()
        Service(probe / "service.sqlite").set("original_wave_requests", 3)
        _, probe_scope, _ = prepare_case(probe, spec)
        probe_audit = _audit(probe, probe_scope)
        first = records(companion(probe_audit, "jobs.jsonl"))[0]
        service.set(
            "original_wave_input_bytes", first["preparation"]["input"]["byte_length"]
        )
        service.set("original_wave_requests", 4)

    service, scope, manifest_path = prepare_case(tmp_path, spec)
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["batch_shard_count"] == 3
    partition = manifest["ordinary_partition"]
    service.set(
        "expire_positions_by_job", {"1": [0, 1, 2], "2": [0, 1, 2], "3": [0, 1]}
    )
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", "--advance-waves")
    original = _audit(tmp_path, scope)
    source = ("--bundle-id", original["manifest"]["bundle_id"])
    choices = cli(
        tmp_path, "batch", "retry", *scope, *source, "--inspect", mode="closed"
    )["data"]
    candidates = {row["member_key"]: row["request_uid"] for row in choices["requests"]}
    wire = [json.loads(service.body(job))["requests"] for job in (1, 2, 3)]
    assert [len(job) for job in wire] == [3, 3, 2]
    assert all(
        _encode_requests(rows) == service.body(i) for i, rows in enumerate(wire, 1)
    )

    exact = [job[0] for job in wire]
    if boundary == "encoded-bytes":
        overflow = [*exact[:2], wire[2][1]]
        assert len(exact) < partition["max_requests"]
        assert len(_encode_requests(exact)) == partition["max_input_bytes"]
        assert len(_encode_requests(overflow)) == partition["max_input_bytes"] + 1
    else:
        overflow = [*exact, wire[1][1]]
        assert len(exact) == partition["max_requests"]
        assert len(overflow) == partition["max_requests"] + 1
        assert len(_encode_requests(overflow)) < partition["max_input_bytes"]

    retry = (
        "batch",
        "retry",
        *scope,
        *source,
        "--retry-id",
        "capacity",
        "--expected-create-proof-sha256",
        choices["create_proof_sha256"],
    )

    def selection(rows: Sequence[dict[str, object]]) -> list[str]:
        return [
            flag
            for row in rows
            for flag in ("--request-uid", candidates[str(row["custom_id"])])
        ]

    before = service.events()
    if boundary == "requests":
        proofs = [
            job["create_proof_sha256"]
            for job in _status(tmp_path, scope)["original_jobs"]
        ]

        def commitment(ordered: Sequence[str]) -> str:
            return semantic_digest("anthropic-original-retry-creates-v1", ordered)

        assert len(set(proofs)) == 3
        assert choices["create_proof_sha256"] == commitment(proofs)
        for incomplete in (
            proofs[:-1],
            proofs[::-1],
            [proofs[0], proofs[1], proofs[0]],
        ):
            mismatch = commitment(incomplete)
            rejected = ordinary(
                tmp_path, *retry[:-1], mismatch, *selection(exact), code=2
            )
            assert (
                rejected["error"]["message"]
                == "Anthropic Batch retry original create proofs do not match"
            )
        assert _audit(tmp_path, scope, *source)["manifest"] == original["manifest"]
        assert not service.events()[len(before) :]
    sealed_rows = [row for job in wire for row in job]
    # Leave a third job prepared while the second create is uncertain.
    chosen = (
        sealed_rows[:-1]
        if boundary == "requests"
        else [row for row in sealed_rows if row in overflow]
    )
    # Selector argument order is independent of the sealed physical order.
    dispatch = (*retry, *selection(chosen[::-1]))
    first_count = 3 if boundary == "requests" else 2
    total = len(chosen)
    first = ordinary(tmp_path, *dispatch, code=3)["data"]
    assert (
        first["selected_requests"] == total and first["retried_requests"] == first_count
    )
    assert first["successful_requests"] == 0
    assert first["retry_shard_id"] == first["retry_shard_ids"][0]
    assert len(first["retry_shard_ids"]) == (3 if boundary == "requests" else 2)
    assert _posts(service) == [("POST", BATCH)] * 4
    with closing(sqlite3.connect(tmp_path / "store/registry.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM retry_operations").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM attempts").fetchone() == (8 + total,)
    pending = service.events()
    repeated = ordinary(tmp_path, *dispatch, code=3)["data"]
    assert repeated["retried_requests"] == first_count
    assert repeated["retry_shard_ids"] == first["retry_shard_ids"]
    assert service.events() == pending
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    assert _posts(service) == [("POST", BATCH)] * 4

    if boundary == "requests":
        ordinary(tmp_path, *dispatch, fault="after_batch_forward", code=77)
        traffic = service.events()
        pending = ordinary(tmp_path, *dispatch, code=3)["data"]
        assert pending["retried_requests"] == 3 and pending["successful_requests"] == 3
        waited = ordinary(tmp_path, *dispatch, "--wait-seconds", "10", code=3)["data"]
        assert waited["create_receipt"]["remote_id"] == "msgbatch_4"
        assert waited["retried_requests"] == 3 and waited["successful_requests"] == 3
        ordinary(tmp_path, "batch", "resume", *scope, code=3)
        ordinary(tmp_path, *retry, *selection(exact), code=2)
        assert service.events() == traffic
        assert _posts(service) == [("POST", BATCH)] * 5
        jobs = records(companion(_audit(tmp_path, scope), "jobs.jsonl"))
        assert jobs[-2]["submission_id"] is None and jobs[-2]["remote_id"] is None
        assert jobs[-1]["submission_id"] is None
        with closing(sqlite3.connect(tmp_path / "store/registry.sqlite3")) as db:
            assert db.execute(
                "SELECT certainty,remote_id FROM submissions WHERE batch_uid=?",
                (first["retry_shard_ids"][1],),
            ).fetchone() == ("unknown", None)
            assert db.execute(
                "SELECT count(*) FROM submissions WHERE batch_uid=?",
                (first["retry_shard_ids"][2],),
            ).fetchone() == (0,)
    else:
        accepted = ordinary(tmp_path, *dispatch)["data"]
        assert accepted["selected_requests"] == accepted["retried_requests"] == total
        assert accepted["successful_requests"] == first_count
        ordinary(tmp_path, "batch", "collect", *scope, "--wait")
        traffic = service.events()
        repeated = ordinary(tmp_path, *dispatch)["data"]
        assert repeated["successful_requests"] == total
        combined = _audit(tmp_path, scope)
        old = records(companion(original, "results.jsonl"))
        results = records(companion(combined, "results.jsonl"))
        assert results[: len(old)] == old
        recovered = results[len(old) :]
        assert len(recovered) == total * 2
        plan = {
            row["task_id"]: (row["item_id"], row["trait_id"], row["request_uid"])
            for row in old
        }
        chosen_uids = {candidates[str(row["custom_id"])] for row in chosen}
        expected_tasks = {
            task
            for row in choices["requests"]
            if row["request_uid"] in chosen_uids
            for task in row["task_ids"]
        }
        assert {row["task_id"] for row in recovered} == expected_tasks
        assert len(plan) == 16
        for result in recovered:
            assert plan[result["task_id"]] == (
                result["item_id"],
                result["trait_id"],
                result["request_uid"],
            )
            coding = {
                level["label"]: level["numeric_value"]
                for level in result["resolved_levels"]
            }
            assert result["category_label"] == "middle"
            assert result["primary_score"] == coding["middle"]
            assert result["primary_score_kind"] == "category_code"
            assert result["probabilities"] is None
        assert service.events() == traffic
        assert _posts(service) == [("POST", BATCH)] * 5
    children = [json.loads(service.body(job))["requests"] for job in (4, 5)]
    assert [len(job) for job in children] == [
        first_count,
        3 if boundary == "requests" else 1,
    ]
    forwarded = sum(map(len, children))
    assert [row["params"] for job in children for row in job] == [
        row["params"] for row in chosen[:forwarded]
    ]
    assert all(
        len(_encode_requests(job)) <= partition["max_input_bytes"]
        and len(job) <= partition["max_requests"]
        for job in children
    )
    if boundary == "encoded-bytes":
        assert (
            len(_encode_requests(children[0] + children[1]))
            == partition["max_input_bytes"] + 1
        )
    else:
        assert len(children[0]) == partition["max_requests"]
    child_keys = [row["custom_id"] for job in children for row in job]
    assert len(set(child_keys)) == forwarded
    assert set(child_keys).isdisjoint(candidates)


@pytest.mark.parametrize(
    "mismatch",
    [
        "preparation",
        "submission",
        "operation",
        "original-shard",
        "receipt",
        "retry-shard",
    ],
)
def test_installed_registered_wave_retry_refuses_inconsistent_job_evidence(
    tmp_path: Path, mismatch: str
):
    service, scope, _, original, source = _settled(tmp_path, False)
    choices = cli(
        tmp_path, "batch", "retry", *scope, *source, "--inspect", mode="closed"
    )["data"]
    retry = (
        "batch",
        "retry",
        *scope,
        *source,
        "--retry-id",
        "evidence",
        "--request-uid",
        choices["requests"][0]["request_uid"],
    )
    ordinary(tmp_path, *retry, fault="after_ordinary_create_binding", code=77)
    assert _posts(service) == [("POST", BATCH)] * 3
    jobs = records(companion(original, "jobs.jsonl"))
    first, second = (job["preparation"]["shard_id"] for job in jobs)
    run = Path(original["manifest_path"]).parents[2]
    store = tmp_path / "store"
    before = service.events()
    with closing(sqlite3.connect(store / "registry.sqlite3")) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        (child,) = db.execute(
            "SELECT shard_id FROM batch_preparations WHERE ordinal=2"
        ).fetchone()
        assert child not in (first, second)
        if mismatch == "preparation":
            # An extra preparation references a genuine but differently indexed shard record.
            assert (
                db.execute(
                    "INSERT INTO batches(run_id,batch_uid,provider,mode,membership_sha256,created_at) "
                    "SELECT run_id,'fixture-extra',provider,mode,membership_sha256,created_at "
                    "FROM batches WHERE batch_uid=?",
                    (first,),
                ).rowcount
                == 1
            )
            assert (
                db.execute(
                    "INSERT INTO batch_preparations "
                    "SELECT run_id,'fixture-extra',3,receipt_sha256,record_json "
                    "FROM batch_preparations WHERE shard_id=?",
                    (first,),
                ).rowcount
                == 1
            )
        elif mismatch == "submission":
            # A separately prepared attempt submission cannot belong to a native job.
            assert (
                db.execute(
                    "INSERT INTO submissions(run_id,submission_id,correlation_id,attempt_id,payload_sha256) "
                    "SELECT a.run_id,'fixture-extra','fixture-extra',a.attempt_id,a.payload_sha256 "
                    "FROM attempts a JOIN batch_members m USING(run_id,attempt_id) "
                    "WHERE m.batch_uid=? AND m.position=0",
                    (first,),
                ).rowcount
                == 1
            )
        elif mismatch == "operation":
            # A Messages job has one create. An unexpected operation with an
            # original intent record leaves the job evidence inconsistent.
            assert (
                db.execute(
                    "INSERT INTO batch_operations "
                    "SELECT run_id,'fixture-extra','fixture-extra',1,'upload',shard_id,intent_sha256,"
                    "json_set(record_json,'$.logical_id','fixture-extra','$.instance_id','fixture-extra',"
                    "'$.owner_token',(SELECT owner_token FROM runs WHERE runs.run_id=batch_operations.run_id)) "
                    "FROM batch_operations WHERE shard_id=? AND kind='create'",
                    (first,),
                ).rowcount
                == 1
            )
        elif mismatch in ("original-shard", "retry-shard"):
            assert (
                db.execute(
                    "UPDATE batches SET remote_id=(SELECT remote_id FROM batches WHERE batch_uid=?) "
                    "WHERE batch_uid=?",
                    (second, first if mismatch == "original-shard" else child),
                ).rowcount
                == 1
            )
        else:
            assert mismatch == "receipt"
            bindings = run / "batch" / "anthropic-original-create"
            target = bindings / f"{first}.json"
            unrelated = bindings / f"{second}.json"
            assert target.read_bytes() != unrelated.read_bytes()
            target.unlink()
            target.write_bytes(unrelated.read_bytes())
        attempts = db.execute(
            "SELECT attempt_id, state FROM attempts ORDER BY attempt_id"
        ).fetchall()

    for command in (retry, ("batch", "collect", *scope, "--wait")):
        refusal = ordinary(tmp_path, *command, code=1)
        assert refusal["error"]["category"] == "execution"
    assert service.events() == before
    with closing(sqlite3.connect(store / "registry.sqlite3")) as db:
        assert (
            db.execute(
                "SELECT attempt_id, state FROM attempts ORDER BY attempt_id"
            ).fetchall()
            == attempts
        )
        assert db.execute("SELECT count(*) FROM retry_operations").fetchone() == (1,)
        assert db.execute(
            "SELECT certainty,remote_id FROM submissions WHERE batch_uid=?", (child,)
        ).fetchall() == [("unknown", None)]
