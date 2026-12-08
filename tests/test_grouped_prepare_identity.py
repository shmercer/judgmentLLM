"""Fresh-process proof of the original grouped Decisions prepare acceptance."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_bound_decisions_cli import config_for, occurrence_bundle, occurrences, refusal
from test_openai_decisions_processes import cli, control

from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.preparation import store_identity
from judgmentllm.preparation.freezing import PreparationError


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
