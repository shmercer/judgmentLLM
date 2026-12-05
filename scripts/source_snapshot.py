"""Stage one committed checkout without copying untracked files or credentials."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
from io import BufferedReader
from pathlib import Path, PurePosixPath
from typing import Any, cast

MANIFEST = ".judgmentllm-source.json"


def stage(repo: Path, ref: str, output: Path) -> dict[str, object]:
    if re.fullmatch(r"[0-9a-f]{40}", ref) is None:
        raise ValueError("--ref must be the complete proposed commit SHA")
    repository = repo.resolve(strict=True)
    resolved = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        text=True,
    ).strip()
    if resolved != ref:
        raise ValueError("source reference did not resolve to the requested commit")
    # Exclusive creation is intentional: never replace a checkout, cache or run.
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "source.tar"
    with archive.open("xb") as stream:
        # Git archive applies checkout line endings unless overridden for this command.
        subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "-c",
                "core.autocrlf=false",
                "-c",
                "core.eol=lf",
                "archive",
                "--format=tar",
                ref,
            ],
            stdout=stream,
            check=True,
        )
    files: dict[str, str] = {}
    with tarfile.open(archive, "r:") as source:
        for member in source:
            name = PurePosixPath(member.name)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in member.name
                or ":" in member.name
                or name.as_posix() != member.name.rstrip("/")
            ):
                raise ValueError("source archive contains an unsafe path")
            if member.isdir():
                continue
            if not member.isfile() or member.name in files:
                raise ValueError("source archive requires unique regular files")
            if member.name == MANIFEST:
                raise ValueError("reserved source provenance filename is tracked")
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError("source archive member is unreadable")
            with stream:
                # TarFile returns an ExFileObject, a buffered binary reader.
                files[member.name] = hashlib.file_digest(
                    cast(BufferedReader, stream), "sha256"
                ).hexdigest()
    required = {"pyproject.toml", "uv.lock", "scripts/smoke_install.py"}
    if not required.issubset(files):
        raise ValueError(
            "proposed commit must contain the package build files and lockfile"
        )
    with archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest: dict[str, object] = {
        "format_version": 1,
        "commit": ref,
        "archive_sha256": archive_hash,
        "lockfile_sha256": files["uv.lock"],
        "files": files,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def verify_source(source: Path, commit: str, archive_sha256: str) -> dict[str, str]:
    """Verify metadata and every declared tracked file without trusting path escapes."""
    raw: object = json.loads((source / MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Source manifest must be a JSON object")
    manifest = cast(dict[str, Any], raw)
    if manifest.get("format_version") != 1 or (
        manifest.get("commit"),
        manifest.get("archive_sha256"),
    ) != (commit, archive_sha256):
        raise ValueError("Source manifest does not match requested commit/archive")
    raw_files: object = manifest.get("files")
    if not isinstance(raw_files, dict):
        raise ValueError("Source manifest files must be a JSON object")
    files = cast(dict[str, object], raw_files)
    if not {
        "pyproject.toml",
        "uv.lock",
        "scripts/smoke_install.py",
    }.issubset(files):
        raise ValueError("Source manifest lacks required tracked source files")
    verified: dict[str, str] = {}
    for relative, expected in files.items():
        if not isinstance(expected, str):
            raise ValueError("Source manifest file entries must be strings")
        parts = PurePosixPath(relative).parts
        if (
            not parts
            or parts[0] in {"/", ".git"}
            or ".." in parts
            or "\\" in relative
            or ":" in relative
            or relative == MANIFEST
            or str(PurePosixPath(relative)) != relative
            or re.fullmatch(r"[0-9a-f]{64}", expected) is None
        ):
            raise ValueError(f"Invalid source manifest entry: {relative!r}")
        path = source.joinpath(*parts)
        if not path.resolve().is_relative_to(source) or any(
            source.joinpath(*parts[:index]).is_symlink()
            for index in range(1, len(parts) + 1)
        ):
            raise ValueError(
                f"Source manifest path escapes or uses a symlink: {relative}"
            )
        if not path.is_file():
            raise ValueError(f"Tracked source file is missing: {relative}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Tracked source bytes differ: {relative}")
        verified[relative] = expected
    if manifest.get("lockfile_sha256") != verified["uv.lock"]:
        raise ValueError("Source manifest lockfile commitment differs")
    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = stage(args.repo, args.ref, args.output)
    print(json.dumps({key: value for key, value in result.items() if key != "files"}))


if __name__ == "__main__":
    main()
