"""Fresh-process proof of the original grouped Decisions prepare acceptance."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path
from typing import IO, Any

import pytest
from test_bound_decisions_cli import config_for, occurrence_bundle, occurrences, refusal
from test_decisions_contracts import pair_spec
from test_decisions_lifecycle import native_spec
from test_openai_decisions_processes import cli, control

from judgmentllm.config import RunSpecV4
from judgmentllm.lifecycle import (
    LifecycleError,
    get_run,
    grouped_decisions_preparation_identity,
    prepare_grouped_decisions,
    prove_grouped_decisions_preparation,
    start_grouped_decisions,
)
from judgmentllm.models import PairTask
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.planning import prepare_pairs
from judgmentllm.preparation import prepare_run, store_identity
from judgmentllm.preparation.freezing import PreparationError
from judgmentllm.providers.ledger import MockAcceptanceLedger


def _offline(
    root: Path, *args: str, crash: str = ""
) -> subprocess.CompletedProcess[str]:
    result = cli(root, *args, crash=crash, key=None, deny_credential_lookup=True)
    assert not (root / "forwarding.jsonl").exists()
    assert not (root / "unexpected-credential-lookup").exists()
    return result


def _identity(root: Path, *address: str) -> str:
    result = control(_offline(root, "runs", "prepare-identity", *address))
    assert result["command"] == "runs prepare-identity"
    assert result["status"] == "ok" and result["run_id"] == "001"
    assert result["artifacts"]["store"] == str(Path(address[-1]).resolve())
    assert result["data"]["preparation_identity_version"] == 1
    identity: str = result["data"]["preparation_identity"]
    return identity


def _files(store: Path) -> dict[Path, bytes]:
    # Include SQLite coordination files when a killed prepare leaves them behind.
    return {
        path.relative_to(store): path.read_bytes()
        for path in store.rglob("*")
        if path.is_file()
    }


def _reject_proof(process: subprocess.CompletedProcess[str], category: str) -> None:
    refusal(process, category)
    reply: dict[str, Any] = json.loads(process.stdout)
    assert reply["command"] == "runs preparation-proof"
    assert reply["data"] == reply["artifacts"] == {}


@pytest.mark.parametrize(
    "mode,change_config",
    [("live", False), ("bulk_live", False), ("live", True)],
    ids=["live", "bulk-live", "changed-config"],
)
def test_rubric_cli_proves_and_starts_original_preparation(
    tmp_path: Path, mode: str, change_config: bool
) -> None:
    store = tmp_path / "store"
    address = ("--run", "001", "--store", str(store))
    options = ("--preparation-identity", _identity(tmp_path, *address))
    spec = native_spec(tmp_path, traits=2, sources=2)
    document = spec.model_dump(mode="json", exclude_unset=True)
    document["execution"]["mode"] = mode
    config = tmp_path / "scoring.json"
    config.write_text(json.dumps(document), encoding="utf-8")
    prepare = ("runs", "prepare", "--config", str(config), *address, *options)
    lost = _offline(tmp_path, *prepare, crash="after_preparation_seal")
    assert lost.returncode == 79 and not lost.stdout

    proof = control(_offline(tmp_path, "runs", "preparation-proof", *address, *options))
    assert proof["run_id"] == "001" and proof["artifacts"]["store"] == str(store)
    assert proof["data"]["preparation_proof_version"] == 1
    assert proof["data"]["preparation_identity"] == options[-1]
    seal = proof["data"]["source_manifest_sha256"]
    raw = Path(proof["artifacts"]["manifest"]).read_bytes()
    assert bytes_digest(raw) == seal
    manifest = json.loads(raw)
    assert manifest["execution"]["mode"] == mode
    assert manifest["preparation_identity"] == options[-1]
    assert [trait["trait_id"] for trait in manifest["traits"]] == ["00", "01"]
    assert [
        [level["numeric_value"] for level in trait["categories"]]
        for trait in manifest["traits"]
    ] == [[1, 2, 7], [1, 2, 7]]
    start = ("runs", "start", *address, "--preparation-seal", seal)
    ledger = MockAcceptanceLedger(store / "mock-service.sqlite3")
    assert ledger.acceptance_count() == 0

    if change_config:
        document["execution"]["mode"] = "bulk_live"
        config.write_text(json.dumps(document), encoding="utf-8")
        refusal(_offline(tmp_path, *start), "execution")
        assert ledger.acceptance_count() == 0
        assert get_run("001", store=store).results == 0
        return

    if mode == "live":
        refusal(_offline(tmp_path, "resume", *address), "validation")
        copied = tmp_path / "copied"
        shutil.copytree(store, copied)
        copy_address = ("--run", "001", "--store", str(copied))
        _reject_proof(
            _offline(tmp_path, "runs", "preparation-proof", *copy_address, *options),
            "execution",
        )
        refusal(
            _offline(
                tmp_path, "runs", "start", *copy_address, "--preparation-seal", seal
            ),
            "execution",
        )

    started = control(_offline(tmp_path, *start))
    assert started["run_id"] == "001" and started["run_status"] == "completed"
    assert started["data"]["planned_tasks"] == started["data"]["results"] == 4
    assert started["data"]["planned_requests"] == 2
    assert started["data"]["decisions"]["known_invocations"] == 2
    assert started["data"]["preparation"]["source_manifest_sha256"] == seal
    assert ledger.acceptance_count() == 2


def test_rubric_bound_start_keeps_unknown_acknowledgment_fenced(tmp_path: Path) -> None:
    spec = native_spec(tmp_path, traits=2)
    config = tmp_path / "scoring.json"
    config.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    store = tmp_path / "store"
    address = ("--run", "001", "--store", str(store))
    options = ("--preparation-identity", _identity(tmp_path, *address))
    prepared = control(
        _offline(
            tmp_path, "runs", "prepare", "--config", str(config), *address, *options
        )
    )
    seal = prepared["data"]["preparation"]["source_manifest_sha256"]
    start = ("runs", "start", *address, "--preparation-seal", seal)
    lost = _offline(tmp_path, *start, crash="after_submitting")
    assert lost.returncode == 79 and not lost.stdout
    proof = control(_offline(tmp_path, "runs", "preparation-proof", *address, *options))
    assert proof["data"]["source_manifest_sha256"] == seal
    replay = _offline(tmp_path, *start)
    assert replay.returncode == 3
    held = control(replay)["data"]
    assert (
        held["submission_certainty"]["unknown"] == held["unresolved_submissions"] == 1
    )
    assert held["recovery_required"] is True
    assert held["attempts"] == 1 and held["results"] == held["retry_operations"] == 0
    assert MockAcceptanceLedger(store / "mock-service.sqlite3").acceptance_count() == 0


@pytest.mark.parametrize("interrupt", [False, True], ids=["completed", "uncertain"])
def test_synthetic_comparative_keeps_the_original_order_and_attempts(
    tmp_path: Path, interrupt: bool
) -> None:
    spec = pair_spec(tmp_path, criteria=1, maximum=None)
    source = PairTask(
        pair_id="pair-001",
        pair_uid="criterion-01",
        left_item_id="001",
        right_item_id="002",
        trait_id="01",
    )
    schedule = list(
        prepare_pairs([source], repetitions=2, include_reversals=True, seed=41)
    )
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(
        "".join(row.model_dump_json() + "\n" for row in schedule), encoding="utf-8"
    )
    config = tmp_path / "comparison.json"
    document = spec.model_dump(mode="json")
    document.update(
        pairs=str(pairs),
        pair_presentations=None,
        execution={
            "mode": "live",
            "concurrency": 1,
            "request_grouping": {"mode": "single"},
        },
    )
    config.write_text(json.dumps(document), encoding="utf-8")
    store = tmp_path / "store"
    address = ("--run", "001", "--store", str(store))
    identity = _identity(tmp_path, *address)
    binding = control(
        _offline(tmp_path, "plan", "--config", str(config), "--preparation-binding")
    )["data"]["preparation_binding"]
    assert binding["provider"] == "mock" and binding["endpoint"] == "synthetic"
    prepare = (
        "runs",
        "prepare",
        "--config",
        str(config),
        *address,
        "--expect-provider",
        binding["provider"],
        "--expect-endpoint",
        binding["endpoint"],
        "--expect-config-sha256",
        binding["config_sha256"],
    )
    missing_identity = _offline(tmp_path, *prepare)
    refusal(missing_identity, "execution")
    assert not (store / "mock-service.sqlite3").exists()

    lost = _offline(
        tmp_path,
        *prepare,
        "--preparation-identity",
        identity,
        crash="after_preparation_seal",
    )
    assert lost.returncode == 79 and not lost.stdout
    proof = control(
        _offline(
            tmp_path,
            "runs",
            "preparation-proof",
            *address,
            "--preparation-identity",
            identity,
        )
    )
    seal = proof["data"]["source_manifest_sha256"]
    assert proof["data"]["preparation_identity"] == identity
    assert seal == bytes_digest(Path(proof["artifacts"]["manifest"]).read_bytes())
    saved = tmp_path / "saved-seal"
    saved.write_text(seal, encoding="ascii")
    status = control(_offline(tmp_path, "runs", "status", *address))["data"]
    assert status["saved_run"]["source_manifest_sha256"] == seal
    assert status["saved_run"]["continuation"] == "start"
    assert status["planned_tasks"] == status["planned_requests"] == len(schedule)
    assert status["decisions"]["known_invocations"] == 0
    ledger = MockAcceptanceLedger(store / "mock-service.sqlite3")
    start = ("runs", "start", *address)
    refusal(_offline(tmp_path, *start), "validation")
    refusal(_offline(tmp_path, *start, "--preparation-seal", "0" * 64), "validation")
    refusal(
        _offline(tmp_path, "runs", "resume", *address, "--expected-seal", seal),
        "validation",
    )
    assert ledger.acceptance_count() == 0

    start += ("--preparation-seal", saved.read_text(encoding="ascii"))
    if interrupt:
        first = cli(
            tmp_path,
            *start,
            key=None,
            deny_credential_lookup=True,
            crash="after_submitting",
            crash_on_occurrence=2,
        )
        assert first.returncode == 79 and not first.stdout
        assert ledger.acceptance_count() == 1

    expected_results = len(schedule) - int(interrupt)
    for _ in range(2):
        reply = _offline(tmp_path, *start)
        assert reply.returncode == (3 if interrupt else 0)
        summary = control(reply)["data"]
        assert summary["preparation"]["source_manifest_sha256"] == seal
        assert summary["attempts"] == len(schedule)
        assert summary["unresolved_submissions"] == int(interrupt)
        assert (
            summary["results"]
            == summary["decisions"]["known_invocations"]
            == expected_results
        )
        assert summary["retry_operations"] == 0
        assert ledger.acceptance_count() == expected_results

    cut = control(
        _offline(tmp_path, "results", "publish-decisions", "--snapshot", *address)
    )["data"]

    def rows(kind: str) -> list[dict[str, Any]]:
        result = control(
            _offline(
                tmp_path,
                "results",
                "read-decisions",
                *address,
                "--handoff-sha256",
                cut["handoff_sha256"],
                "--kind",
                kind,
            )
        )["data"]
        return [json.loads(line) for line in result["jsonl"].splitlines()]

    physical = rows("physical")
    assert len({row["identity"]["attempt_id"] for row in physical}) == len(schedule)
    assert [row["invocation_evidence"] for row in physical] == [
        "unknown" if interrupt and index == 1 else "known"
        for index in range(len(schedule))
    ]
    assert (
        sum(row["selected_usage"] is not None for row in physical) == expected_results
    )
    expected_schedule = [
        row for index, row in enumerate(schedule) if not (interrupt and index == 1)
    ]
    results = rows("results")
    assert len(results) == len(expected_schedule)
    assert [row["attempt_id"] for row in results] == [
        row["identity"]["attempt_id"]
        for row in physical
        if row["invocation_evidence"] == "known"
    ]
    for result, pair in zip(results, expected_schedule, strict=True):
        for field in (
            "pair_uid",
            "original_order",
            "presented_order",
            "repetition_index",
            "is_reversal",
        ):
            assert result[field] == getattr(pair, field)
        assert result["winner_id"] == pair.presented_order[1]
        p_left = 0.2 if pair.presented_order == pair.original_order else 0.8
        assert (result["p_left"], result["p_right"]) == pytest.approx(
            (p_left, 1 - p_left)
        )


def test_typesafe_production_rubric_proof_requires_sealed_start(
    tmp_path: Path,
) -> None:
    original = native_spec(tmp_path, traits=2)
    spec = RunSpecV4.model_validate(
        original.model_dump(exclude_unset=True)
        | {"provider": "typesafe", "endpoint": "systemone", "model": "jev-1.14.0"}
    )
    config = tmp_path / "scoring.json"
    config.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    store = tmp_path / "store"
    identity = grouped_decisions_preparation_identity("001", store=store)
    with pytest.raises(LifecycleError):
        prepare_grouped_decisions(config, run_id="001", store=store)
    prepared = prepare_grouped_decisions(
        config,
        run_id="001",
        store=store,
        preparation_identity=identity.preparation_identity,
    )
    proof = prove_grouped_decisions_preparation(
        "001", store=store, preparation_identity=identity.preparation_identity
    )
    assert prepared.preparation is not None
    assert proof.source_manifest_sha256 == prepared.preparation.source_manifest_sha256
    before = _files(store)
    with pytest.raises(
        LifecycleError, match="use runs start with the original preparation seal"
    ):
        start_grouped_decisions("001", store=store)
    assert get_run("001", store=store).planned_requests == 1
    assert _files(store) == before


def test_legacy_rubric_candidate_cannot_acquire_a_binding(tmp_path: Path) -> None:
    spec = native_spec(tmp_path, traits=2)
    store = tmp_path / "store"
    identity = grouped_decisions_preparation_identity("001", store=store)
    with prepare_run(spec, store=store, run_id="001") as candidate:
        seal = candidate.manifest_sha256
    assert get_run("001", store=store).preparation is None
    with pytest.raises(LifecycleError, match="seal does not commit"):
        prove_grouped_decisions_preparation(
            "001", store=store, preparation_identity=identity.preparation_identity
        )
    with pytest.raises(LifecycleError, match="preparation seal does not match"):
        start_grouped_decisions("001", store=store, preparation_seal=seal)


def test_lost_prepare_reply_proves_the_original_seal(tmp_path: Path) -> None:
    config = config_for(tmp_path / "inputs")
    store = tmp_path / "store"
    address = ("--run", "001", "--store", str(store))
    stale = _identity(tmp_path, *address)
    identity = _identity(tmp_path, *address)
    assert identity != stale
    options = ("--preparation-identity", identity)
    proof = ("runs", "preparation-proof", *address)
    empty = _files(store)
    _reject_proof(_offline(tmp_path, *proof, *options), "not_found")
    assert _files(store) == empty

    prepare = ("runs", "prepare", "--config", str(config), *address, *options)
    lost = _offline(tmp_path, *prepare, crash="after_preparation_seal")
    assert lost.returncode == 79 and not lost.stdout
    committed = _files(store)
    verified = control(_offline(tmp_path, *proof, *options))
    assert verified["status"] == "ok" and verified["run_id"] == "001"
    assert verified["command"] == "runs preparation-proof"
    assert verified["artifacts"]["store"] == str(store.resolve())
    manifest = Path(verified["artifacts"]["manifest"]).read_bytes()
    seal = bytes_digest(manifest)
    assert verified["data"] == {
        "preparation_proof_version": 1,
        "preparation_identity": identity,
        "source_manifest_sha256": seal,
    }
    assert json.loads(manifest)["preparation_identity"] == identity
    _reject_proof(
        _offline(tmp_path, *proof, "--preparation-identity", stale), "validation"
    )
    assert _files(store) == committed
    refusal(_offline(tmp_path, *prepare), "execution")

    before = occurrence_bundle(tmp_path, *address)
    assert before["data"]["manifest"]["source_manifest_sha256"] == seal
    planned = occurrences(before)
    assert len(planned) == 12
    assert {row["identity"]["run_id"] for row in planned} == {"001"}
    assert not (tmp_path / "forwarding.jsonl").exists()
    assert not (tmp_path / "unexpected-credential-lookup").exists()

    started = control(
        cli(
            tmp_path,
            "runs",
            "start",
            *address,
            "--preparation-seal",
            seal,
            filtered=False,
            offline_auth=True,
        )
    )
    assert started["status"] == "ok"
    assert started["data"]["preparation"]["source_manifest_sha256"] == seal
    assert started["data"]["results"] == len(planned)
    forwarded = (tmp_path / "forwarding.jsonl").read_text(encoding="utf-8")
    assert [
        key
        for line in forwarded.splitlines()
        for key in json.loads(line)["question_keys"]
    ] == [row["question_key"] for row in planned]


def test_replacement_and_copies_cannot_prove_the_original_prepare(
    tmp_path: Path,
) -> None:
    config = config_for(
        tmp_path / "inputs", capture="minimal", single_presentation=True
    )
    store = tmp_path / "store"
    address = ("--run", "001", "--store", str(store))
    identity = _identity(tmp_path, *address)
    options = ("--preparation-identity", identity)
    proof = ("runs", "preparation-proof", *address, *options)
    prepare = ("runs", "prepare", "--config", str(config), *address)
    original = control(_offline(tmp_path, *prepare, *options))
    original_seal = original["data"]["preparation"]["source_manifest_sha256"]
    assert (
        control(_offline(tmp_path, *proof))["data"]["source_manifest_sha256"]
        == original_seal
    )
    saved = tmp_path / "saved"
    store.rename(saved)
    _reject_proof(_offline(tmp_path, *proof), "not_found")
    assert not store.exists()
    shutil.copytree(saved, store)
    copy = _files(store)
    _reject_proof(_offline(tmp_path, *proof), "execution")
    assert _files(store) == copy
    store.rename(tmp_path / "copied")

    replacement_identity = _identity(tmp_path, *address)
    refusal(_offline(tmp_path, *prepare, *options), "execution")
    assert not (store / "runs").exists()
    source = Path(json.loads(config.read_bytes())["input"]["path"])
    rows = [json.loads(line) for line in source.read_bytes().splitlines()]
    rows[0]["text"] += " Changed synthetic input."
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    replacement = control(
        _offline(tmp_path, *prepare, "--preparation-identity", replacement_identity)
    )
    assert replacement["run_id"] == original["run_id"]
    assert replacement["data"]["planned_tasks"] == original["data"]["planned_tasks"]
    assert replacement["data"]["preparation"]["source_manifest_sha256"] != original_seal
    _reject_proof(_offline(tmp_path, *proof), "execution")

    store.rename(tmp_path / "replacement")
    saved.rename(store)
    assert (
        control(_offline(tmp_path, *proof))["data"]["source_manifest_sha256"]
        == original_seal
    )
    # A byte-exact copy of just the registry also fails in the original directory.
    registry = store / "registry.sqlite3"
    moved_registry = tmp_path / "original.sqlite3"
    registry.rename(moved_registry)
    shutil.copy2(moved_registry, registry)
    _reject_proof(_offline(tmp_path, *proof), "execution")


def test_published_but_unsealed_attempt_cannot_prove_acceptance(tmp_path: Path) -> None:
    config = config_for(tmp_path / "inputs", single_presentation=True)
    store = tmp_path / "store"
    address = ("--run", "001", "--store", str(store))
    options = ("--preparation-identity", _identity(tmp_path, *address))
    prepare = ("runs", "prepare", "--config", str(config), *address, *options)
    lost = _offline(tmp_path, *prepare, crash="manifest_published")
    assert lost.returncode == 79 and not lost.stdout
    assert next(store.glob("runs/*/manifest.json")).is_file()
    unsealed = _files(store)
    _reject_proof(
        _offline(tmp_path, "runs", "preparation-proof", *address, *options),
        "validation",
    )
    assert _files(store) == unsealed
    refusal(_offline(tmp_path, *prepare), "execution")


def test_proof_recovers_seal_from_wal_without_original_shm(tmp_path: Path) -> None:
    config = config_for(tmp_path / "inputs", single_presentation=True)
    store = tmp_path / "store"
    address = ("--run", "001", "--store", str(store))
    options = ("--preparation-identity", _identity(tmp_path, *address))
    lost = _offline(
        tmp_path,
        "runs",
        "prepare",
        "--config",
        str(config),
        *address,
        *options,
        crash="after_preparation_seal",
    )
    assert lost.returncode == 79 and not lost.stdout
    database = store / "registry.sqlite3"
    wal = store / "registry.sqlite3-wal"
    shm = store / "registry.sqlite3-shm"
    assert wal.stat().st_size > 32
    shm.unlink(missing_ok=True)
    manifest = next(store.glob("runs/*/manifest.json"))
    # Establish that only the committed WAL contains the seal.
    with closing(
        sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as main:
        run = main.execute(
            "SELECT manifest_sha256 FROM runs WHERE run_id='001'"
        ).fetchone()
        assert run is None or run[0] is None
    before = _files(store)
    generations = [
        (p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in (database, wal)
    ]

    proof = control(_offline(tmp_path, "runs", "preparation-proof", *address, *options))
    assert proof["data"]["source_manifest_sha256"] == bytes_digest(
        manifest.read_bytes()
    )
    assert not shm.exists() and _files(store) == before
    assert [
        (p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in (database, wal)
    ] == generations


@pytest.mark.parametrize("component", ["registry.sqlite3", "registry.sqlite3-wal"])
def test_proof_requires_the_open_original_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    config = config_for(tmp_path / "inputs", single_presentation=True)
    store = (tmp_path / "store").resolve()
    address = ("--run", "001", "--store", str(store))
    identity = _identity(tmp_path, *address)
    crash = "after_preparation_seal" if component.endswith("-wal") else ""
    prepared = _offline(
        tmp_path,
        "runs",
        "prepare",
        "--config",
        str(config),
        *address,
        "--preparation-identity",
        identity,
        crash=crash,
    )
    assert prepared.returncode == (79 if crash else 0)
    source = store / component
    other = tmp_path / "same-bytes"
    shutil.copyfile(source, other)
    before = _files(store)
    real_open = Path.open
    opened = False
    scratch = tmp_path / "private-snapshots"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    def different_handle(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[Any]:
        nonlocal opened
        if not opened and path == source and mode == "rb" and any(scratch.iterdir()):
            # Inject the wrong descriptor while the original path stays intact.
            opened = True
            path = other
        return real_open(path, mode, buffering, encoding, errors, newline)

    with monkeypatch.context() as mocked:
        mocked.setattr(Path, "open", different_handle)
        with pytest.raises(LifecycleError) as rejected:
            prove_grouped_decisions_preparation(
                "001", store=store, preparation_identity=identity
            )
    assert opened and rejected.value.category == "execution"
    assert not list(scratch.iterdir()) and _files(store) == before

    real_connect = sqlite3.connect

    def connect_private(database: str, **kwargs: Any) -> sqlite3.Connection:
        (snapshot,) = scratch.iterdir()
        assert database.partition("?")[0] == (snapshot / "registry.sqlite3").as_uri()
        return real_connect(database, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect_private)
    proof = prove_grouped_decisions_preparation(
        "001", store=store, preparation_identity=identity
    )
    assert proof.source_manifest_sha256 == bytes_digest(
        next(store.glob("runs/*/manifest.json")).read_bytes()
    )
    assert not list(scratch.iterdir()) and _files(store) == before


def test_recycled_file_identifier_cannot_match_original_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    identity = _identity(tmp_path, "--run", "001", "--store", str(store))
    birth_time = store_identity._birth_time  # pyright: ignore[reportPrivateUsage]

    def recreated_registry(path: Path, current: os.stat_result) -> int:
        return birth_time(path, current) + (1 if path.name == "registry.sqlite3" else 0)

    monkeypatch.setattr(store_identity, "_birth_time", recreated_registry)
    with pytest.raises(PreparationError, match="original run ID and store"):
        store_identity.require_preparation_identity(store, "001", identity)
