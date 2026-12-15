"""Original Gemini Batch preparation proof through the installed console."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_gemini_batch_study import MODELS, batch_config, installed_cli
from test_gemini_comparative_batch_cli import MECHANISM

from judgmentllm.persistence.repository import Repository
from scripts.gemini_batch_fixture import CONFIGURED_KEY, Service, write_case

COMMAND = "verify-gemini-preparation"
RUN = "001"


def snapshot(root: Path) -> dict[Path, tuple[int, int, int, bytes | None]]:
    result: dict[Path, tuple[int, int, int, bytes | None]] = {}
    for path in (root, *root.rglob("*")):
        info = path.stat()
        result[path.relative_to(root)] = (
            info.st_ino,
            info.st_mtime_ns,
            info.st_ctime_ns,
            path.read_bytes() if path.is_file() else None,
        )
    return result


@pytest.fixture
def cold_console(tmp_path: Path) -> dict[str, str]:
    hook = tmp_path / "sitecustomize.py"
    hook.write_text(
        """
import os
import sys

def deny(*args, **kwargs):
    os._exit(97)

class BlockProviderImports:
    def find_spec(self, name, *args):
        if name.startswith(("google.genai", "httpx2", "secretstorage",
                            "judgmentllm.execution.gemini_batch",
                            "judgmentllm.providers.gemini_batch")):
            deny()

def audit(event, args):
    if event.startswith("socket."):
        deny()

sys.meta_path.insert(0, BlockProviderImports())
sys.addaudithook(audit)
from judgmentllm import _auth
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import Repository
_auth._inspect_credentials = deny
ExecutorOwnership.acquire = deny
Repository.__init__ = deny
""",
        encoding="utf-8",
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper()
        in {"PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "R_LIBS_USER"}
    }
    return env | {
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "PYTHONPATH": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(tmp_path),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
    }


def verify(
    config: Path,
    store: Path,
    seal: str,
    env: dict[str, str],
    *,
    expected: int = 0,
    run: str = RUN,
) -> dict[str, Any]:
    console = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    completed = subprocess.run(
        [
            str(console),
            "batch",
            COMMAND,
            "--run",
            run,
            "--store",
            str(store),
            "--config",
            str(config),
            "--manifest-sha256",
            seal,
            "--json",
        ],
        cwd=config.parent,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert completed.returncode == expected, (completed.stdout, completed.stderr)
    proof = json.loads(completed.stdout)
    assert proof["command"] == f"batch {COMMAND}"
    assert proof["schema_version"] == 1
    assert proof["run_id"] == run
    assert proof["run_status"] is None and proof["artifacts"] == {}
    if expected == 0:
        assert not completed.stderr
        assert proof["status"] == "ok" and proof["error"] is None
        assert proof["data"] == {
            "preparation_proof_version": 1,
            "store": str(store.resolve()),
            "config": str(config.resolve()),
            "source_manifest_sha256": seal,
        }
    else:
        assert proof["status"] == "error" and proof["data"] == {}
        assert json.loads(completed.stderr)["category"] == proof["error"]["category"]
    return proof


def prepare(config: Path, store: Path, *, executable: bool = True) -> tuple[str, Path]:
    reply = installed_cli(
        config.parent,
        "batch",
        "prepare",
        *(("--enable-remote",) if executable else ()),
        "--run",
        RUN,
        "--store",
        str(store),
        "--config",
        str(config),
        configured=True,
    )
    return reply["data"]["source_manifest_sha256"], Path(reply["artifacts"]["manifest"])


def comparative_config(directory: Path) -> tuple[Path, Path]:
    config = write_case(directory, pairwise=True)
    data = json.loads(config.read_bytes())
    data["model"] = MODELS[0]
    data["prompt"] = {"structured_output": "native", "native_mechanism": MECHANISM}
    criteria = directory / "criteria-input" / "criteria.json"
    criteria.parent.mkdir()
    criteria.write_text(
        json.dumps({"schema_version": 1, "criteria": data["criteria"]}),
        encoding="utf-8",
    )
    data["criteria"] = str(criteria)
    config.write_text(json.dumps(data), encoding="utf-8")
    return config, criteria


@pytest.mark.parametrize("change", ["original", "sealed-copy", "generation"])
def test_installed_preparation_proof_detects_changed_sources(
    tmp_path: Path, cold_console: dict[str, str], change: str
) -> None:
    config, criteria = comparative_config(tmp_path)
    if change == "generation":
        stamp = 1_700_000_000_000_000_000
        os.utime(criteria, ns=(stamp, stamp))
    store = tmp_path / "store"
    seal, manifest_path = prepare(config, store)
    with Repository(store):
        pass
    original = snapshot(store)
    assert not (store / "registry.sqlite3-wal").exists()
    assert not (store / "registry.sqlite3-shm").exists()
    verify(config, store, seal, cold_console)
    assert snapshot(store) == original

    selection = ("--run", RUN, "--store", str(store))
    if change == "sealed-copy":
        (source,) = (
            source
            for source in json.loads(manifest_path.read_bytes())["sources"]
            if source["role"] == "criteria"
        )
        copy = manifest_path.parent / source["snapshot"]["relative_path"]
        copy.write_bytes(copy.read_bytes().replace(b"Compare", b"compare"))
        for verb in ("status", "crosswalk"):
            assert installed_cli(tmp_path, "batch", verb, *selection)["status"] == "ok"
    elif change == "original":
        criteria.write_bytes(criteria.read_bytes().replace(b"Compare", b"compare"))
    else:
        info = criteria.stat()
        delta = 100 if os.name == "nt" else 1
        os.utime(criteria, ns=(info.st_atime_ns, info.st_mtime_ns + delta))
        observed = criteria.stat().st_mtime_ns
        assert observed == info.st_mtime_ns + delta
        assert float(observed) == float(info.st_mtime_ns)

    changed = snapshot(store)
    verify(config, store, seal, cold_console, expected=1)
    assert snapshot(store) == changed
    # A prior proof has no effect on submit. Submit checks the files again.
    installed_cli(
        tmp_path,
        "batch",
        "submit",
        "--config",
        str(config),
        *selection,
        "--gemini-developer-seal",
        seal,
        configured=True,
        credential=("GOOGLE_API_KEY", CONFIGURED_KEY),
        expected=1,
    )
    assert not Service(tmp_path).calls()
    assert not list((manifest_path.parent / "batch/operations").glob("*.json"))


@pytest.mark.parametrize(
    "original_missing", [False, True], ids=["copy-changed", "swap"]
)
def test_installed_preparation_proof_requires_a_common_file_cut(
    tmp_path: Path, cold_console: dict[str, str], original_missing: bool
) -> None:
    config, criteria = comparative_config(tmp_path)
    store = tmp_path / "store"
    seal, manifest_path = prepare(config, store)
    (source,) = (
        source
        for source in json.loads(manifest_path.read_bytes())["sources"]
        if source["role"] == "criteria"
    )
    copy = manifest_path.parent / source["snapshot"]["relative_path"]
    retained = copy.read_bytes()
    damaged = retained.replace(b"Compare", b"compare")
    assert damaged != retained and len(damaged) == len(retained)
    verify(config, store, seal, cold_console)

    parked = tmp_path / "parked"
    if original_missing:
        criteria.parent.rename(parked)
    marker = tmp_path / "verification-step"
    env = cold_console | {
        "PROBE_ARTIFACT": str(copy),
        "PROBE_MARKER": str(marker),
        "PROBE_PARKED": str(parked),
        "PROBE_SOURCE_DIRECTORY": str(criteria.parent),
    }
    with (tmp_path / "sitecustomize.py").open("a", encoding="utf-8") as hook:
        hook.write(
            """
from pathlib import Path
from judgmentllm.persistence.artifacts import ArtifactStore

verified = ArtifactStore.verify
artifact = Path(os.environ["PROBE_ARTIFACT"])
marker = Path(os.environ["PROBE_MARKER"])

def change_verified_copy(self, identity):
    result = verified(self, identity)
    if result == artifact and not marker.exists():
        artifact.write_bytes(artifact.read_bytes().replace(b"Compare", b"compare"))
        parked = Path(os.environ["PROBE_PARKED"])
        if parked.exists():
            parked.rename(os.environ["PROBE_SOURCE_DIRECTORY"])
        marker.touch()
    return result

ArtifactStore.verify = change_verified_copy
"""
        )
    verify(config, store, seal, env, expected=1)

    if original_missing:
        # A missing original must fail before this candidate reads its copy.
        assert not marker.exists()
        assert copy.read_bytes() == retained
    else:
        assert marker.is_file()
        assert copy.read_bytes() == damaged
    assert not Service(tmp_path).calls()


def test_installed_preparation_proof_binds_selection_and_reads_committed_wal(
    tmp_path: Path, cold_console: dict[str, str]
) -> None:
    config, _ = batch_config(tmp_path, MODELS[0], "grouped_scores")
    store = tmp_path / "store"
    with Repository(store):
        pass
    with Repository(store):
        seal, _ = prepare(config, store)
        assert (store / "registry.sqlite3-wal").stat().st_size > 0
        assert (store / "registry.sqlite3-shm").is_file()
        with closing(
            sqlite3.connect(
                (store / "registry.sqlite3").as_uri() + "?immutable=1", uri=True
            )
        ) as checkpointed:
            assert checkpointed.execute("SELECT count(*) FROM runs").fetchone() == (0,)
        before = snapshot(store)
        verify(config, store, seal, cold_console)
        verify(config, store, "0" * 64, cold_console, expected=1)
        verify(config, store, seal, cold_console, expected=2, run="1")
        other = tmp_path / "other.json"
        other.write_bytes(config.read_bytes())
        verify(other, store, seal, cold_console, expected=1)
        missing = tmp_path / "missing"
        verify(config, missing, seal, cold_console, expected=2)
        assert not missing.exists()
        assert snapshot(store) == before
        unavailable = tmp_path / "missing-coordination"
        shutil.copytree(
            store, unavailable, ignore=shutil.ignore_patterns("registry.sqlite3-shm")
        )
        before = snapshot(unavailable)
        verify(config, unavailable, seal, cold_console, expected=1)
        assert snapshot(unavailable) == before
    legacy = tmp_path / "legacy"
    legacy_seal, _ = prepare(config, legacy, executable=False)
    before = snapshot(legacy)
    verify(config, legacy, legacy_seal, cold_console, expected=1)
    assert snapshot(legacy) == before


@pytest.mark.r_interop
def test_r_reads_installed_gemini_preparation_proof(
    tmp_path: Path, cold_console: dict[str, str]
) -> None:
    config, _ = batch_config(tmp_path, MODELS[0], "grouped_scores")
    store = tmp_path / "store"
    seal, _ = prepare(config, store)
    proof = verify(config, store, seal, cold_console)
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            """
args <- commandArgs(trailingOnly = TRUE)
x <- jsonlite::fromJSON(args[[1]], simplifyVector = FALSE)
stopifnot(identical(x$schema_version, 1L), identical(x$status, "ok"),
          identical(x$command, "batch verify-gemini-preparation"),
          identical(x$run_id, "001"), identical(x$data$preparation_proof_version, 1L),
          identical(x$data$source_manifest_sha256, args[[2]]),
          identical(x$data$store, args[[3]]), identical(x$data$config, args[[4]]))
""",
            json.dumps(proof),
            seal,
            str(store.resolve()),
            str(config.resolve()),
        ],
        cwd=tmp_path,
        env=cold_console,
        check=True,
        timeout=30,
    )
    denied = installed_cli(
        tmp_path,
        "batch",
        "submit",
        "--run",
        RUN,
        "--store",
        str(store),
        "--config",
        str(config),
        "--gemini-developer-seal",
        seal,
        configured=True,
        expected=2,
    )
    assert (
        "Configure a valid GOOGLE_API_KEY or GEMINI_API_KEY"
        in denied["error"]["message"]
    )
    assert not Service(tmp_path).calls()
