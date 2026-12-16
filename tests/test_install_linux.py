"""Offline, subprocess tests of the user-run Linux installer."""

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "install_linux.py"
PAYLOAD = "a" * 64
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux installer")


def fixture(
    directory: Path,
    *,
    requires: str | None = None,
    console_source: str | None = None,
    tag: str = "py3-none-any",
    requires_python: str | None = None,
    extra_wheels: dict[str, str] | None = None,
    payload: str = PAYLOAD,
) -> tuple[Path, Path]:
    wheel = directory / f"judgmentllm-1.0-{tag}.whl"
    dist = "judgmentllm-1.0.dist-info"
    metadata = "Metadata-Version: 2.1\nName: judgmentllm\nVersion: 1.0\n"
    if requires:
        metadata += f"Requires-Dist: {requires}\n"
    if requires_python:
        metadata += f"Requires-Python: {requires_python}\n"
    files = {
        "judgmentllm/__init__.py": "",
        "judgmentllm/cli.py": "import json\ndef main():\n print(json.dumps({'command':'installed-identity','status':'ok','data':{'package_version':'1.0','package_payload_sha256':'"
        + PAYLOAD
        + "'}}))\n",
        f"{dist}/METADATA": metadata + "\n",
        f"{dist}/WHEEL": f"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: {tag}\n",
        f"{dist}/entry_points.txt": "[console_scripts]\njudgmentllm = judgmentllm.cli:main\n",
    }
    if console_source is not None:
        files["judgmentllm/cli.py"] = console_source
    rows = io.StringIO(newline="")
    writer = csv.writer(rows)
    for name in files:
        writer.writerow([name, "", ""])
    writer.writerow([f"{dist}/RECORD", "", ""])
    files[f"{dist}/RECORD"] = rows.getvalue()
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, contents in files.items():
            archive.writestr(name, contents)
    wheels = {wheel.name: hashlib.sha256(wheel.read_bytes()).hexdigest()}
    if extra_wheels is not None:
        wheels.update(extra_wheels)
    manifest = {
        "schema_version": 1,
        "wheels": wheels,
        "package_version": "1.0",
        "package_payload_sha256": payload,
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path, wheel


def run(manifest: Path, destination: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(manifest), str(destination)],
        text=True,
        capture_output=True,
        env={"PATH": os.environ["PATH"], "HOME": str(manifest.parent)},
    )


def test_python_39_receives_minimum_version_diagnostic(tmp_path: Path) -> None:
    # Simulate the older typing module before executing the standalone entry point.
    entry = (
        "import runpy, sys, typing\n"
        "sys.version_info = (3, 9, 0, 'final', 0)\n"
        "del typing.TypeGuard\n"
        "runpy.run_path(sys.argv.pop(1), run_name='__main__')\n"
    )
    dest = tmp_path / "backend"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            entry,
            str(SCRIPT),
            str(tmp_path / "manifest.json"),
            str(dest),
        ],
        text=True,
        capture_output=True,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
    )
    assert result.returncode == 1
    assert result.stderr == "Installation failed: Python 3.11 or newer is required\n"
    assert not result.stdout
    assert not dest.exists()


def test_success_and_existing_destination(tmp_path: Path) -> None:
    manifest, _ = fixture(tmp_path)
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode == 0, result.stderr
    assert (dest / "bin/judgmentllm").is_file()
    assert (
        "RUBRICLLM_BACKEND" in result.stdout and "PAIRWISELLM_BACKEND" in result.stdout
    )
    marker = dest / "keep"
    marker.write_text("existing")
    result = run(manifest, dest)
    assert result.returncode != 0 and "already exists" in result.stderr
    assert marker.read_text() == "existing"


def test_corrupt_wheel_does_not_touch_existing_installation(tmp_path: Path) -> None:
    manifest, wheel = fixture(tmp_path)
    wheel.write_bytes(b"corrupt")
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "marker").write_text("keep")
    result = run(manifest, tmp_path / "new")
    assert result.returncode != 0 and "verification failed" in result.stderr
    assert not (tmp_path / "new").exists()
    assert (existing / "marker").read_text() == "keep"


def test_missing_dependency_leaves_incomplete_install(tmp_path: Path) -> None:
    manifest, _ = fixture(tmp_path, requires="missing-test-dependency>=1")
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode != 0
    assert "missing-test-dependency" in result.stdout.lower()
    assert "incomplete" in result.stderr
    assert dest.is_dir()


def test_missing_manifest_wheels_are_reported_before_install(tmp_path: Path) -> None:
    first = "first_dependency-1.0-py3-none-any.whl"
    second = "second_dependency-1.0-py3-none-any.whl"
    manifest, _ = fixture(tmp_path, extra_wheels={second: "b" * 64, first: "c" * 64})
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode == 1
    assert f"missing wheels beside the manifest: {first}, {second}" in result.stderr
    assert not result.stdout
    assert not dest.exists()


@pytest.mark.parametrize(
    "version, diagnostic",
    [
        ("true", "invalid manifest fields or schema version"),
        ("1.0", "invalid manifest fields or schema version"),
        ('999, "schema_version": 1', "duplicate manifest key: 'schema_version'"),
    ],
)
def test_invalid_schema_versions_stop_before_install(
    tmp_path: Path, version: str, diagnostic: str
) -> None:
    manifest, _ = fixture(tmp_path)
    manifest.write_text(
        manifest.read_text().replace(
            '"schema_version": 1', f'"schema_version": {version}'
        )
    )
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode == 1
    assert diagnostic in result.stderr
    assert not result.stdout
    assert not dest.exists()


def test_duplicate_wheel_hash_stops_before_install(tmp_path: Path) -> None:
    manifest, wheel = fixture(tmp_path)
    key = json.dumps(wheel.name)
    wrong_hash = "b" * 64
    manifest.write_text(
        manifest.read_text().replace(f"{key}:", f'{key}: "{wrong_hash}", {key}:')
    )
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode == 1
    assert f"duplicate manifest key: {wheel.name!r}" in result.stderr
    assert not result.stdout
    assert not dest.exists()


@pytest.mark.parametrize("incompatible_field", ["wheel_tag", "requires_python"])
def test_incompatible_wheel_stops_before_install(
    tmp_path: Path, incompatible_field: str
) -> None:
    if incompatible_field == "wheel_tag":
        other_python = "cp312" if sys.version_info.minor == 11 else "cp311"
        manifest, _ = fixture(
            tmp_path, tag=f"{other_python}-{other_python}-manylinux_2_17_x86_64"
        )
        diagnostic = "not a supported wheel on this platform"
    else:
        manifest, _ = fixture(tmp_path, requires_python=">=99")
        diagnostic = "requires a different Python"
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode == 1
    assert "wheel compatibility check failed" in result.stderr
    assert diagnostic in result.stderr
    assert "incomplete" not in result.stderr
    assert not result.stdout
    assert not dest.exists()


def test_wrong_identity_leaves_incomplete_install(tmp_path: Path) -> None:
    manifest, _ = fixture(tmp_path, payload="b" * 64)
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode != 0 and "identity" in result.stderr
    assert dest.is_dir()


@pytest.mark.parametrize(
    "source, diagnostic",
    [
        ("def main():\n print('[]')\n", "invalid identity JSON shape"),
        ("def main():\n print('{')\n", "invalid identity JSON"),
        (
            "import sys\ndef main():\n print('private-output', file=sys.stderr)\n sys.exit(7)\n",
            "identity check failed (exit 7)",
        ),
    ],
)
def test_console_failures_are_safe(
    tmp_path: Path, source: str, diagnostic: str
) -> None:
    manifest, _ = fixture(tmp_path, console_source=source)
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode != 0
    assert diagnostic in result.stderr
    assert "private-output" not in result.stderr
    assert dest.is_dir()


@pytest.mark.parametrize("fails_in_preflight", [True, False])
def test_bootstrap_failure_reports_prerequisites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails_in_preflight: bool
) -> None:
    from scripts import install_linux

    manifest, _ = fixture(tmp_path)
    dest = tmp_path / "backend"

    def run_command(
        command: list[str], *, env: dict[str, str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert "PYTHONPATH" not in env
        if command[1:4] == ["-I", "-m", "venv"] and (
            fails_in_preflight or command[-1] == str(dest)
        ):
            return subprocess.CompletedProcess(command, 1, b"", b"private diagnostic")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(install_linux.subprocess, "run", run_command)
    with pytest.raises(ValueError, match="venv.*ensurepip") as error:
        install_linux.install(manifest, dest)
    assert "private diagnostic" not in str(error.value)
    assert ("incomplete" in str(error.value)) is not fails_in_preflight
    assert dest.is_dir() is not fails_in_preflight
