"""Reopen named original and combined Messages waves with the installed reader."""

import subprocess
from pathlib import Path
from typing import Any

import pytest
from fixture_artifacts import snapshot
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_original_waves_cli import (
    _audit,  # pyright: ignore[reportPrivateUsage]
    prepare,
)
from test_anthropic_study_batch_cli import cli
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_original_waves_cli import corrupt_synthetic_registry
from test_openai_responses_batch_study import companion, records

from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes


@pytest.fixture(scope="module")
def rubric_cuts(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("messages-rubric-cuts")
    service, scope, seal = prepare(root, False)
    service.set("expire_positions_by_job", {"1": [0, 1], "2": [0]})
    ordinary(root, "batch", "submit", *scope, code=3)
    ordinary(root, "batch", "collect", *scope, "--original-only", "--wait", code=3)
    partial = _audit(root, scope)
    ordinary(
        root, "batch", "collect", *scope, "--original-only", "--wait", "--advance-waves"
    )
    original = _audit(root, scope)
    retry = (
        "batch",
        "retry",
        *scope,
        "--bundle-id",
        original["manifest"]["bundle_id"],
        "--retry-id",
        "rubric-retry",
    )
    ordinary(root, *retry, code=3)
    ordinary(root, "batch", "collect", *scope, "--wait", code=3)
    retry_pending = _audit(root, scope)
    ordinary(root, *retry)
    ordinary(root, "batch", "collect", *scope, "--wait")
    combined = _audit(root, scope)
    return root, scope, seal, (partial, original, retry_pending, combined)


def _schedule(
    root: Path,
    scope: tuple[str, ...],
    seal: str,
    destination: Path,
    audit: dict[str, Any],
    *options: str,
    code: int = 0,
    pin: str | None = None,
) -> dict[str, Any]:
    return cli(
        root,
        "batch",
        "rubric-schedule",
        *scope,
        "--source-manifest-sha256",
        seal,
        "--bundle-id",
        audit["manifest"]["bundle_id"],
        "--audit-manifest-sha256",
        pin or bytes_digest(Path(audit["manifest_path"]).read_bytes()),
        "--destination",
        str(destination),
        *options,
        mode="closed",
        fault="forbid_ordinary_auth",
        code=code,
    )


def _read_cuts(
    root: Path,
    scope: tuple[str, ...],
    seal: str,
    audits: tuple[dict[str, Any], ...],
    destination: Path,
) -> list[dict[str, Any]]:
    options = (
        (),
        ("--require-settled",),
        ("--include-retries",),
        ("--include-retries", "--require-settled"),
    )
    return [
        _schedule(root, scope, seal, destination, audit, *flags)
        for audit, flags in zip(audits, options, strict=True)
    ]


def test_installed_anthropic_rubric_schedule_reopens_exact_cuts(
    rubric_cuts: tuple[Path, tuple[str, ...], str, tuple[dict[str, Any], ...]],
    tmp_path: Path,
) -> None:
    root, scope, seal, audits = rubric_cuts
    partial, original, retry_pending, combined = audits
    before = snapshot(root / "store")
    for audit, options, code, category in (
        (original, ("--include-retries",), 2, "validation"),
        (combined, (), 2, "validation"),
        (partial, ("--require-settled",), 1, "execution"),
        (
            retry_pending,
            ("--include-retries", "--require-settled"),
            1,
            "execution",
        ),
    ):
        result = _schedule(root, scope, seal, tmp_path, audit, *options, code=code)
        assert result["error"]["category"] == category
    other_pin = bytes_digest(Path(combined["manifest_path"]).read_bytes())
    assert (
        _schedule(
            root,
            scope,
            seal,
            tmp_path,
            original,
            code=1,
            pin=other_pin,
        )["error"]["category"]
        == "execution"
    )
    assert not list(tmp_path.iterdir())

    replies = _read_cuts(root, scope, seal, audits, tmp_path)
    for reply, audit, kind, disposition in zip(
        replies,
        audits,
        ("original", "original", "combined", "combined"),
        ("partial", "settled", "partial", "settled"),
        strict=True,
    ):
        data = reply["data"]
        assert (
            data["rubric_schedule_version"],
            data["row_schema"],
            reply["run_id"],
        ) == (
            2,
            "batch-rubric-task-v1",
            "001",
        )
        assert (data["cut_kind"], data["disposition"]) == (kind, disposition)
        assert data["audit_manifest"] == audit["manifest"]
        assert data["audit"]["cut"] == audit["manifest"]["cut"]
        assert data["audit"]["manifest_sha256"] == bytes_digest(
            Path(audit["manifest_path"]).read_bytes()
        )
        assert data["row_count"] == 8
        schedule_path = Path(reply["artifacts"]["rubric_schedule"])
        assert bytes_digest(schedule_path.read_bytes()) == data["file"]["sha256"]
    paths = {reply["artifacts"]["rubric_schedule"] for reply in replies}
    assert len(paths) == 1
    schedule = records(Path(paths.pop()))
    assert [(row["item_id"], row["trait_id"]) for row in schedule] == [
        (f"{item:03}", trait) for item in range(1, 5) for trait in ("01", "02")
    ]
    for audit, physically_planned, observed in zip(
        audits, (4, 4, 7, 7), (2, 4, 6, 7), strict=True
    ):
        members = records(companion(audit, "members.jsonl"))
        assert len(members) == physically_planned
        assert sum(member["evidence"] is not None for member in members) == observed
        for pair_start, original_member in zip(
            range(0, 8, 2), members[:4], strict=True
        ):
            for row in schedule[pair_start : pair_start + 2]:
                assert all(
                    row[key] == original_member["preparation"][key]
                    for key in ("shard_id", "request_uid", "member_key")
                )
    assert _read_cuts(root, scope, seal, audits, tmp_path) == replies
    assert snapshot(root / "store") == before


@pytest.mark.r_interop
def test_r_reads_installed_anthropic_rubric_schedule(
    rubric_cuts: tuple[Path, tuple[str, ...], str, tuple[dict[str, Any], ...]],
    tmp_path: Path,
) -> None:
    root, scope, seal, audits = rubric_cuts
    replies = _read_cuts(root, scope, seal, audits, tmp_path)
    args: list[str] = []
    for index, reply in enumerate(replies):
        path = tmp_path / f"cut-{index}.json"
        path.write_bytes(canonical_bytes(reply))
        args.append(str(path))
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            str(Path(__file__).with_name("r") / "anthropic-wave-rubric-schedule.R"),
            *args,
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("job_kind", ("original", "retry"))
@pytest.mark.parametrize("damage", ("reference", "object", "late-registration"))
def test_named_wave_cut_requires_committed_create_binding(
    rubric_cuts: tuple[Path, tuple[str, ...], str, tuple[dict[str, Any], ...]],
    tmp_path: Path,
    job_kind: str,
    damage: str,
) -> None:
    root, scope, seal, (partial, original, retry_pending, combined) = rubric_cuts
    audit, history, flags = (
        (original, partial, ())
        if job_kind == "original"
        else (combined, retry_pending, ("--include-retries",))
    )
    previous, destination = tmp_path / "previous", tmp_path / "rejected"
    previous.mkdir()
    destination.mkdir()
    old_plan = _schedule(root, scope, seal, previous, history, *flags)
    run = Path(audit["manifest_path"]).parents[2]
    job = records(companion(audit, "jobs.jsonl"))[-1]["preparation"]["shard_id"]
    reference = run / "batch" / f"anthropic-{job_kind}-create" / f"{job}.json"
    digest = bytes_digest(reference.read_bytes())
    obj = run / "objects" / digest[:2] / digest
    assert obj.read_bytes() == reference.read_bytes()

    def reject() -> None:
        before = snapshot(root / "store")
        assert (
            _schedule(
                root,
                scope,
                seal,
                destination,
                audit,
                *flags,
                "--require-settled",
                code=1,
            )["error"]["category"]
            == "execution"
        )
        assert not list(destination.iterdir())
        assert _schedule(root, scope, seal, previous, history, *flags) == old_plan
        assert snapshot(root / "store") == before

    if damage == "late-registration":
        db_path = root / "store/registry.sqlite3"
        with corrupt_synthetic_registry(db_path, "events_no_update") as conn:
            (event,) = conn.execute(
                "SELECT event_seq FROM events WHERE kind='artifact_registered' AND entity_id=?",
                (digest,),
            ).fetchone()
            late = conn.execute("SELECT max(event_seq)+1 FROM events").fetchone()[0]
            conn.execute(
                "UPDATE events SET event_seq=? WHERE event_seq=?", (late, event)
            )
        try:
            reject()
        finally:
            with corrupt_synthetic_registry(db_path, "events_no_update") as conn:
                conn.execute(
                    "UPDATE events SET event_seq=? WHERE event_seq=?", (event, late)
                )
    else:
        path = reference if damage == "reference" else obj
        saved = path.rename(tmp_path / "removed-binding")
        try:
            reject()
        finally:
            saved.rename(path)
    reopened = _schedule(
        root, scope, seal, previous, audit, *flags, "--require-settled"
    )
    assert reopened["data"]["file"] == old_plan["data"]["file"]


def test_named_wave_cut_verifies_owned_eof_and_withheld_step(tmp_path: Path) -> None:
    service, scope, seal = prepare(tmp_path, False)
    ordinary(tmp_path, "batch", "submit", *scope, code=3)
    service.set("frame_size", [16 * 1024, 70 * 1024])
    ordinary(tmp_path, "batch", "collect", *scope, "--wait", code=3)
    audit = _audit(tmp_path, scope)
    members = records(companion(audit, "members.jsonl"))
    assert sum(row["evidence"] is not None for row in members) == 1
    results = records(companion(audit, "results.jsonl"))
    assert len(results) == 2
    controls = records(companion(audit, "controls.jsonl"))
    (withheld,) = [row for row in controls if row["kind"] == "withheld"]
    source, position = withheld["entity_id"].split(":")
    assert withheld["record"]["code"] == "limit_exhausted"
    (eof,) = [
        row
        for row in controls
        if row["entity_id"] == source and row["record"].get("exhausted")
    ]
    (step,) = [
        row
        for row in controls
        if row["entity_id"] == source
        and row["record"]["position"] == int(position) + 1
        and not row["record"].get("exhausted")
    ]
    destination, rejected = tmp_path / "schedule", tmp_path / "rejected"
    destination.mkdir()
    rejected.mkdir()
    retained = _schedule(tmp_path, scope, seal, destination, audit)
    assert retained["data"]["disposition"] == "partial"
    schedule = records(Path(retained["artifacts"]["rubric_schedule"]))
    assert len(schedule) == 8
    assert (
        len({row["task_id"] for row in schedule} - {row["task_id"] for row in results})
        == 6
    )
    assert (
        _schedule(
            tmp_path,
            scope,
            seal,
            rejected,
            audit,
            "--require-settled",
            code=1,
        )["error"]["category"]
        == "execution"
    )

    db_path = tmp_path / "store/registry.sqlite3"
    for evidence in (eof, step):
        with corrupt_synthetic_registry(db_path, "events_no_update") as conn:
            (event, owner) = conn.execute(
                "SELECT event_seq,owner_token FROM events WHERE kind='artifact_registered' AND entity_id=?",
                (evidence["receipt_sha256"],),
            ).fetchone()
            assert owner is not None
            conn.execute(
                "UPDATE events SET owner_token=NULL WHERE event_seq=?", (event,)
            )
        try:
            before = snapshot(tmp_path / "store")
            assert (
                _schedule(tmp_path, scope, seal, rejected, audit, code=1)["error"][
                    "category"
                ]
                == "execution"
            )
            assert not list(rejected.iterdir())
            assert snapshot(tmp_path / "store") == before
        finally:
            with corrupt_synthetic_registry(db_path, "events_no_update") as conn:
                conn.execute(
                    "UPDATE events SET owner_token=? WHERE event_seq=?", (owner, event)
                )
    assert _schedule(tmp_path, scope, seal, destination, audit) == retained
