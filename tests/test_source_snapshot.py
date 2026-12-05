"""Keep source snapshots committed, private and verifiable."""

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from scripts.source_snapshot import MANIFEST, stage, verify_source


def repository(path: Path) -> str:
    path.mkdir()
    subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    (path / "scripts").mkdir(parents=True)
    for name in ("pyproject.toml", "uv.lock", "scripts/smoke_install.py"):
        (path / name).write_bytes(b"committed synthetic fixture\n")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=CI fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
        check=True,
    )
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def test_staging_uses_only_requested_commit_and_preserves_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    commit = repository(repo)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "true")
    monkeypatch.setenv("GIT_CONFIG_KEY_1", "core.eol")
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", "crlf")
    committed_lockfile = subprocess.check_output(
        ["git", "-C", str(repo), "cat-file", "blob", f"{commit}:uv.lock"]
    )
    assert committed_lockfile == b"committed synthetic fixture\n"
    (repo / "uv.lock").write_text("uncommitted replacement")
    (repo / ".env").write_text("SYNTHETIC_UNTRACKED_PRIVATE_SENTINEL")
    output = tmp_path / "bundle"
    manifest = stage(repo, commit, output)
    assert manifest["commit"] == commit
    assert manifest["lockfile_sha256"] == hashlib.sha256(committed_lockfile).hexdigest()
    assert json.loads((output / "manifest.json").read_text()) == manifest
    with tarfile.open(output / "source.tar") as archive:
        assert ".env" not in archive.getnames()
        member = archive.extractfile("uv.lock")
        assert member is not None and member.read() == committed_lockfile
    before = (output / "source.tar").read_bytes()
    with pytest.raises(FileExistsError):
        stage(repo, commit, output)
    assert (output / "source.tar").read_bytes() == before


def test_ref_is_a_full_commit_before_any_output_is_created(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repository(repo)
    for ref in ("HEAD", "main", "abc123", "x" * 40):
        with pytest.raises(ValueError, match="complete proposed commit"):
            stage(repo, ref, tmp_path / "output")
        assert not (tmp_path / "output").exists()


@pytest.fixture
def staged(tmp_path: Path) -> Path:
    files = ("uv.lock", "pyproject.toml", "scripts/smoke_install.py")
    payload = b"synthetic tracked source\n"
    for relative in files:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {
        "format_version": 1,
        "commit": "a" * 40,
        "archive_sha256": "b" * 64,
        "lockfile_sha256": digest,
        "files": dict.fromkeys(files, digest),
    }
    (tmp_path / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    "path",
    ["../escape", "/escape", "C:/escape", "dir\\escape", ".git/config", MANIFEST],
)
def test_manifest_rejects_unsafe_paths(staged: Path, path: str) -> None:
    manifest_path = staged / MANIFEST
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][path] = "c" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest entry"):
        verify_source(staged, "a" * 40, "b" * 64)


def test_manifest_checks_commit_lockfile_and_same_length_mutation(staged: Path) -> None:
    assert len(verify_source(staged, "a" * 40, "b" * 64)) == 3
    with pytest.raises(ValueError, match="commit/archive"):
        verify_source(staged, "c" * 40, "b" * 64)
    lockfile = staged / "uv.lock"
    lockfile.write_bytes(lockfile.read_bytes().replace(b"tracked", b"changed"))
    with pytest.raises(ValueError, match="Tracked source bytes"):
        verify_source(staged, "a" * 40, "b" * 64)
