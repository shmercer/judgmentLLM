#!/usr/bin/env python3
"""Build versioned R backend release assets from retained, locked inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from judgmentllm.installed_identity import _package_hashes  # pyright: ignore[reportPrivateUsage]
from judgmentllm.persistence.authority_runtime import (  # pyright: ignore[reportPrivateUsage]
    _COMPATIBLE_PROFILES,  # pyright: ignore[reportPrivateUsage]
    _PROFILES,  # pyright: ignore[reportPrivateUsage]
    CompatibleAuthorityRuntime,
)
from judgmentllm.persistence.hashing import semantic_digest

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "linux-x86_64": ("linux", "x86_64", "python/bin/python3.12"),
    "windows-x86_64": ("win32", "x86_64", "python/python.exe"),
    "macos-x86_64": ("darwin", "x86_64", "python/bin/python3.12"),
    "macos-arm64": ("darwin", "arm64", "python/bin/python3.12"),
}
REQUIRED = {"openai", "anthropic", "google_genai", "typesafe_sdk"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=ROOT, text=True).strip()


def write_zip_file(
    output: zipfile.ZipFile, name: str, stream: BinaryIO, *, executable: bool = False
) -> None:
    info = zipfile.ZipInfo(name)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (0o100755 if executable else 0o100644) << 16
    with output.open(info, "w") as target:
        shutil.copyfileobj(stream, target)


def runtime_entries(
    archive: tarfile.TarFile, *, case_sensitive: bool
) -> list[tarfile.TarInfo]:
    entries = archive.getmembers()
    names: set[str] = set()
    for entry in entries:
        path = PurePosixPath(entry.name)
        canonical = str(path)
        key = canonical if case_sensitive else canonical.casefold()
        if (
            not path.parts
            or path.parts[0] != "python"
            or ".." in path.parts
            or "\\" in entry.name
            or ":" in entry.name
            or key in names
            or not (entry.isdir() or entry.isfile() or entry.issym() or entry.islnk())
        ):
            raise ValueError(f"Unsafe or duplicate runtime archive entry: {entry.name}")
        names.add(key)
    return sorted(entries, key=lambda entry: entry.name)


def profile_for(platform: str, arch: str, actual_sha: str, pin: str | None) -> str:
    if arch == "x86_64":
        profile = _PROFILES[platform]
        if actual_sha != profile.archive_sha256:
            raise ValueError(
                "Runtime archive differs from the qualified exact fallback."
            )
        return profile.profile_id
    if pin is None or not re.fullmatch(r"[0-9a-f]{64}", pin) or actual_sha != pin:
        raise ValueError("Supply the reviewed Apple Silicon runtime archive SHA-256.")
    policy = _COMPATIBLE_PROFILES[platform, arch]
    return CompatibleAuthorityRuntime(policy, "", "").profile_id


def build_kit(
    target: str,
    runtime: Path,
    wheelhouse: Path,
    wheel: Path,
    output: Path,
    version: str,
    payload: str,
    locked: dict[str, str],
    runtime_pin: str | None,
) -> dict[str, object]:
    platform, architecture, interpreter = TARGETS[target]
    runtime_sha = digest(runtime)
    profile = profile_for(platform, architecture, runtime_sha, runtime_pin)
    wheels = {wheel.name: digest(wheel)}
    inputs = sorted(wheelhouse.glob("*.whl"))
    if not REQUIRED <= {path.name.split("-", 1)[0] for path in inputs}:
        raise ValueError(f"{target}: wheelhouse lacks a required provider dependency.")
    distributions: set[str] = {"judgmentllm"}
    for path in inputs:
        distribution = path.name.split("-", 1)[0].lower()
        wheel_hash = digest(path)
        if distribution in distributions or locked.get(path.name) != wheel_hash:
            raise ValueError(f"{target}: duplicate or unlocked wheel: {path.name}")
        distributions.add(distribution)
        wheels[path.name] = wheel_hash
    name = f"judgmentllm-{version}-{target}.zip"
    asset = output / name
    install = {
        "schema_version": 2,
        "package_version": version,
        "package_payload_sha256": payload,
        "managed_runtime_profile_id": profile,
        "wheels": wheels,
    }
    with (
        tarfile.open(runtime, "r:gz") as source,
        tempfile.TemporaryDirectory(prefix="runtime-", dir=output) as directory,
        zipfile.ZipFile(asset, "x") as kit,
    ):
        entries = runtime_entries(source, case_sensitive=platform == "linux")
        if interpreter not in {entry.name for entry in entries if entry.isfile()}:
            raise ValueError(f"{target}: runtime interpreter is missing.")
        source.extractall(directory, filter="data")
        root = Path(directory).resolve()
        for entry in entries:
            if entry.isdir():
                continue
            # The output ZIP contains regular files only, even when the pinned
            # runtime uses in-tree links for alternate executable names.
            selected = (root / entry.name).resolve(strict=True)
            if not selected.is_relative_to(root) or not selected.is_file():
                raise ValueError(f"Unsafe runtime member {entry.name}")
            with selected.open("rb") as stream:
                write_zip_file(
                    kit,
                    entry.name,
                    stream,
                    executable=bool(selected.stat().st_mode & 0o111),
                )
        for path in (
            ROOT / "scripts/install_linux.py",
            ROOT / "scripts/install_macos.py",
            ROOT / "scripts/install_windows.py",
            ROOT / "LICENSE",
            wheel,
            *inputs,
        ):
            prefix = "wheels/" if path.suffix == ".whl" else ""
            with path.open("rb") as stream:
                write_zip_file(kit, prefix + path.name, stream)
        kit.writestr("wheels/manifest.json", json.dumps(install, sort_keys=True) + "\n")
    return {
        "asset": name,
        "sha256": digest(asset),
        "bytes": asset.stat().st_size,
        "runtime_archive": runtime.name,
        "runtime_sha256": runtime_sha,
        "runtime_profile": profile,
        "interpreter": interpreter,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-url", required=True)
    parser.add_argument(
        "--kit",
        nargs=3,
        action="append",
        required=True,
        metavar=("TARGET", "RUNTIME_ARCHIVE", "WHEELHOUSE"),
    )
    parser.add_argument("--macos-arm64-sha256")
    args = parser.parse_args()
    if not re.fullmatch(r"https://[^/?#]+/[^?#]+", args.release_url):
        parser.error("Use the versioned HTTPS release asset directory.")
    if git("status", "--porcelain", "--untracked-files=normal"):
        parser.error("Build from a clean, committed backend source tree.")
    with zipfile.ZipFile(args.wheel) as wheel:
        records = [
            name for name in wheel.namelist() if name.endswith(".dist-info/RECORD")
        ]
        (record,) = records
        version = (
            record.split("/", 1)[0]
            .removeprefix("judgmentllm-")
            .removesuffix(".dist-info")
        )
        hashes = _package_hashes(wheel.read(record).decode())
        for name in hashes:
            if wheel.read(name) != (ROOT / "src" / name).read_bytes():
                raise ValueError(
                    f"Built wheel does not match the committed source: {name}"
                )
        payload = semantic_digest("judgmentllm-wheel-payload-v1", hashes)
    lock = ROOT / "uv.lock"
    locked = {
        item["url"].rsplit("/", 1)[1]: item["hash"].removeprefix("sha256:")
        for package in tomllib.loads(lock.read_text())["package"]
        for item in package.get("wheels", [])
    }
    args.output.mkdir(parents=True, exist_ok=True)
    kits = {}
    for target, runtime, wheels in args.kit:
        if target not in TARGETS or target in kits:
            parser.error(f"Unknown or duplicate kit target: {target}")
        kits[target] = build_kit(
            target,
            Path(runtime),
            Path(wheels),
            args.wheel,
            args.output,
            version,
            payload,
            locked,
            args.macos_arm64_sha256,
        )
    with (args.output / "backend-release.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "schema_version": 1,
                "backend_version": version,
                "release_url": args.release_url.rstrip("/"),
                "producer_commit": git("rev-parse", "HEAD"),
                "producer_tree": git("rev-parse", "HEAD^{tree}"),
                "wheel_sha256": digest(args.wheel),
                "payload_sha256": payload,
                "dependency_lock_sha256": digest(lock),
                "platforms": kits,
            },
            stream,
            sort_keys=True,
            indent=2,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
