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
from judgmentllm.persistence.hashing import bytes_digest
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


@pytest.mark.parametrize(
    "provider,endpoint,model",
    [
        ("openai", "decisions", "gpt-6-luna"),
        ("typesafe", "systemone", "jev-1.14.0"),
        ("gemini", "decisions", "gemini-decision-1"),
    ],
)
def test_production_rubric_proof_grants_local_preparation_only(
    tmp_path: Path, provider: str, endpoint: str, model: str
) -> None:
    original = native_spec(tmp_path, traits=2)
    spec = RunSpecV4.model_validate(
        original.model_dump(exclude_unset=True)
        | {"provider": provider, "endpoint": endpoint, "model": model}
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
        LifecycleError, match="bound production rubric dispatch is unavailable"
    ):
        start_grouped_decisions(
            "001", store=store, preparation_seal=proof.source_manifest_sha256
        )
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
