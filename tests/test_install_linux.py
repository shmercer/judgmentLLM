"""Offline subprocess tests of the user-run backend installers."""

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from r_dependencies import require_rscript

from scripts import install_linux

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"
SCRIPT = SCRIPTS / {
    "darwin": "install_macos.py",
    "linux": "install_linux.py",
    "win32": "install_windows.py",
}.get(sys.platform, "install_linux.py")
PAYLOAD = "a" * 64
pytestmark = pytest.mark.skipif(
    sys.platform not in {"darwin", "linux", "win32"}, reason="Offline installers"
)


def fixture(
    directory: Path,
    *,
    requires: str | None = None,
    console_source: str | None = None,
    tag: str = "py3-none-any",
    requires_python: str | None = None,
    extra_wheels: dict[str, str] | None = None,
    payload: str = PAYLOAD,
    launcher: bool = True,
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
    if not launcher:
        del files[f"{dist}/entry_points.txt"]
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


def run(
    manifest: Path, destination: Path, *, macos_entry: Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = {"PATH": os.environ["PATH"], "HOME": str(manifest.parent)}
    if WINDOWS:
        env.update(SystemRoot=os.environ["SystemRoot"], TEMP=str(manifest.parent))
    command = [sys.executable, "-I"]
    if macos_entry is not None and not MACOS:
        # Route the parent through macOS dispatch. Its real pip/venv children
        # still check the host interpreter and wheel tags on Linux.
        command += [
            "-c",
            "import runpy, sys; sys.platform = 'darwin'; "
            "runpy.run_path(sys.argv.pop(1), run_name='__main__')",
        ]
    return subprocess.run(
        [*command, str(macos_entry or SCRIPT), str(manifest), str(destination)],
        text=True,
        capture_output=True,
        env=env,
    )


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="Exercises the original standalone Linux entry point",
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
    bundle = tmp_path / "study bundle"
    bundle.mkdir()
    manifest, _ = fixture(bundle)
    dest = tmp_path / "study backend"
    result = run(manifest, dest)
    assert result.returncode == 0, result.stderr
    console = dest / ("Scripts/judgmentllm.exe" if WINDOWS else "bin/judgmentllm")
    assert console.is_file()
    if WINDOWS or MACOS:
        # Paths may include a non-ASCII user directory on native runners.
        r_path = json.dumps(str(console), ensure_ascii=False)
        r_path = "".join(c if c.isascii() else f"\\U{ord(c):08x}" for c in r_path)
    else:
        r_path = json.dumps(str(console))
    assert (
        f"RUBRICLLM_BACKEND = {r_path}, PAIRWISELLM_BACKEND = {r_path}" in result.stdout
    )
    marker = dest / "keep"
    marker.write_text("existing")
    result = run(manifest, dest)
    assert result.returncode != 0 and "already exists" in result.stderr
    assert marker.read_text() == "existing"


def test_managed_console_keeps_the_installed_tree_stable(tmp_path: Path) -> None:
    profile = "b" * 64
    source = f'''import json, os, subprocess, sys

def main():
    if "installed-identity" in sys.argv:
        print(json.dumps({{"command": "installed-identity", "status": "ok", "data": {{
            "package_version": "1.0", "package_payload_sha256": "{PAYLOAD}",
            "managed_runtime_profile_id": "{profile}"
        }}}}))
        return
    import lazy_module
    subprocess.run([sys.executable, "-c", "import sys; assert sys.dont_write_bytecode"], check=True)
    print(json.dumps([sys.flags.dont_write_bytecode, os.environ["PYTHONDONTWRITEBYTECODE"], sys.argv[1:]]))
    return 17
'''
    path, _ = fixture(tmp_path, console_source=source)
    manifest = json.loads(path.read_text())
    manifest.update(schema_version=2, managed_runtime_profile_id=profile)
    path.write_text(json.dumps(manifest))
    dest = tmp_path / "Café 研究"
    result = run(path, dest)
    assert result.returncode == 0, result.stderr
    console = dest / ("Scripts/judgmentllm.exe" if WINDOWS else "bin/judgmentllm")
    (package,) = dest.glob("**/site-packages/judgmentllm")
    (package.parent / "lazy_module.py").write_text("# loaded only by the raw CLI\n")
    before = set(dest.rglob("*"))
    args = ["--store", "a path/Café 研究", "", 'two "quotes"', "trailing\\"]
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in {"PATH", "SYSTEMROOT", "HOME", "TEMP"}
    }
    raw = subprocess.run([str(console), *args], env=env, text=True, capture_output=True)
    assert raw.returncode == 17, raw.stderr
    assert json.loads(raw.stdout) == [1, "1", args]
    assert set(dest.rglob("*")) == before


def test_managed_bundle_requires_the_expected_runtime_profile(tmp_path: Path) -> None:
    profile = "b" * 64
    source = f"""import json, sys
def main():
 print(json.dumps({{"command": "installed-identity", "status": "ok", "data": {{
  "package_version": "1.0", "package_payload_sha256": "{PAYLOAD}",
  "managed_runtime_profile_id": "{profile}" if "--managed" in sys.argv else None
 }}}}))
"""
    path, _ = fixture(tmp_path, console_source=source)
    manifest = json.loads(path.read_text())
    manifest.update(schema_version=2, managed_runtime_profile_id=profile)
    path.write_text(json.dumps(manifest))
    result = run(path, tmp_path / "matching")
    assert result.returncode == 0, result.stderr
    manifest["managed_runtime_profile_id"] = "c" * 64
    path.write_text(json.dumps(manifest))
    result = run(path, tmp_path / "mismatch")
    assert result.returncode == 1
    assert "identity does not match the manifest" in result.stderr
    assert "RUBRICLLM_BACKEND" not in result.stdout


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


@pytest.mark.skipif(
    sys.platform != "linux", reason="Exercises the original Linux entry point"
)
@pytest.mark.parametrize("fails_in_preflight", [True, False])
def test_bootstrap_failure_reports_prerequisites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails_in_preflight: bool
) -> None:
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


def test_missing_console_leaves_incomplete_install(tmp_path: Path) -> None:
    manifest, _ = fixture(tmp_path, launcher=False)
    dest = tmp_path / "study backend"
    result = run(manifest, dest)
    assert result.returncode == 1
    assert "installed console could not be run" in result.stderr
    assert "incomplete" in result.stderr
    assert "Sys.setenv" not in result.stdout
    assert dest.is_dir()


@pytest.mark.parametrize(
    "script, target, name",
    [
        ("install_windows.py", "win32", "Windows"),
        ("install_macos.py", "darwin", "macOS"),
    ],
)
def test_entry_refuses_wrong_os(
    tmp_path: Path, script: str, target: str, name: str
) -> None:
    if sys.platform == target:
        pytest.skip("Requires a different OS from the entry point")
    dest = tmp_path / "study backend"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPTS / script),
            "absent.json",
            str(dest),
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert result.stderr == f"Installation failed: {name} is required\n"
    assert not result.stdout
    assert not dest.exists()


@pytest.mark.skipif(not WINDOWS, reason="Windows wheel filename rules")
def test_windows_refuses_alternate_stream_wheel(tmp_path: Path) -> None:
    manifest, _ = fixture(tmp_path, extra_wheels={"dep.whl:stream.whl": "b" * 64})
    dest = tmp_path / "backend"
    result = run(manifest, dest)
    assert result.returncode == 1
    assert "invalid wheel name" in result.stderr
    assert not dest.exists()


@pytest.mark.parametrize("script", ["install_macos.py", "install_windows.py"])
def test_entry_reports_missing_companion(tmp_path: Path, script: str) -> None:
    entry = tmp_path / script
    shutil.copyfile(SCRIPTS / entry.name, entry)
    dest = tmp_path / "study backend"
    result = subprocess.run(
        [sys.executable, "-I", str(entry), "absent.json", str(dest)],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert f"keep install_linux.py beside {script}" in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout
    assert not dest.exists()


@pytest.mark.skipif(WINDOWS, reason="Exercises the macOS entry point on POSIX")
@pytest.mark.parametrize(
    "case",
    [
        "success",
        "hash mismatch",
        "wheel tag",
        "incompatible Python",
        "dependency",
        "identity",
    ],
)
def test_macos_preview_entry(tmp_path: Path, case: str) -> None:
    bundle = tmp_path / "Study Bundle"
    bundle.mkdir()
    for script in ("install_macos.py", "install_linux.py"):
        shutil.copyfile(SCRIPTS / script, bundle / script)
    manifest, wheel = fixture(
        bundle,
        tag="py3-none-win_arm64" if case == "wheel tag" else "py3-none-any",
        requires="missing-test-dependency>=1" if case == "dependency" else None,
        requires_python=">=99" if case == "incompatible Python" else None,
        payload="b" * 64 if case == "identity" else PAYLOAD,
    )
    # An unlisted wheel in the handoff directory never reaches pip.
    (bundle / "unlisted-1.0-py3-none-any.whl").write_bytes(b"not a wheel")
    if case == "hash mismatch":
        wheel.write_bytes(b"corrupt")
    dest = tmp_path / "Application Support" / "JudgmentLLM Study Backend"
    dest.parent.mkdir()
    result = run(manifest, dest, macos_entry=bundle / "install_macos.py")
    if case == "success":
        assert result.returncode == 0, result.stderr
        console = dest / "bin" / "judgmentllm"
        assert console.is_file()
        assert str(console) in result.stdout
        assert "RUBRICLLM_BACKEND" in result.stdout
        assert "PAIRWISELLM_BACKEND" in result.stdout
        return
    assert result.returncode == 1
    assert "Sys.setenv" not in result.stdout
    if case == "hash mismatch":
        assert "wheel verification failed" in result.stderr
    elif case in {"wheel tag", "incompatible Python"}:
        diagnostic = (
            "not a supported wheel on this platform"
            if case == "wheel tag"
            else "requires a different Python"
        )
        assert diagnostic in result.stderr
        assert (
            "Python version and architecture specified for this bundle" in result.stderr
        )
    elif case == "dependency":
        assert "missing-test-dependency" in result.stdout.lower()
        assert "incomplete" in result.stderr
    else:
        assert "installed console identity does not match the manifest" in result.stderr
    assert dest.is_dir() is (case in {"dependency", "identity"})


UNICODE_WINDOWS_CONSOLE = r"C:\Study Files\Café 研究 😀\Scripts\judgmentllm.exe"


@pytest.fixture
def legacy_windows_output(monkeypatch: pytest.MonkeyPatch) -> str:
    with (
        io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict") as output,
        monkeypatch.context() as patch,
    ):
        patch.setattr(sys, "stdout", output)
        install_linux.report_installation(UNICODE_WINDOWS_CONSOLE, platform="win32")
        output.seek(0)
        return output.read()


def test_windows_success_report_survives_legacy_output(
    legacy_windows_output: str,
) -> None:
    status, _, selection, next_step = legacy_windows_output.splitlines()
    assert status.startswith("Installed and verified: C:\\Study Files\\Café ")
    assert r"\u7814\u7a76 \U0001f600" in status
    assert selection.isascii()
    assert r"Caf\U000000e9 \U00007814\U00007a76 \U0001f600" in selection
    assert "rubricLLM::check_setup()" in next_step


@pytest.mark.r_interop
def test_windows_r_selection_round_trips_after_legacy_output(
    legacy_windows_output: str,
) -> None:
    selection = legacy_windows_output.splitlines()[2]
    assert_r_selection(selection, UNICODE_WINDOWS_CONSOLE)


@pytest.mark.r_interop
def test_macos_r_selection_round_trips(capsys: pytest.CaptureFixture[str]) -> None:
    console = "/Users/Researcher/Library/Application Support/Café 😀/bin/judgmentllm"
    install_linux.report_installation(console, platform="darwin")
    selection = capsys.readouterr().out.splitlines()[2]
    assert_r_selection(selection, console)


def assert_r_selection(selection: str, console: str) -> None:
    expected = console.encode("utf-8").hex()
    script = (
        selection
        + f"""
for (name in c("RUBRICLLM_BACKEND", "PAIRWISELLM_BACKEND")) {{
  actual <- paste(format(charToRaw(enc2utf8(Sys.getenv(name)))), collapse = "")
  stopifnot(identical(actual, "{expected}"))
}}
"""
    )
    result = subprocess.run(
        [require_rscript(), "--vanilla", "-"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_windows_failure_report_survives_legacy_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_install(manifest: Path, destination: Path, *, platform: str) -> None:
        raise ValueError(f"Installation is incomplete; inspect {destination}")

    monkeypatch.setattr(
        sys, "argv", ["install_windows.py", "manifest.json", UNICODE_WINDOWS_CONSOLE]
    )
    monkeypatch.setattr(install_linux, "install", fail_install)
    with (
        io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict") as output,
        monkeypatch.context() as patch,
    ):
        patch.setattr(sys, "stderr", output)
        assert install_linux.main("win32") == 1
        output.seek(0)
        diagnostic = output.read()
    assert "Installation failed: Installation is incomplete" in diagnostic
    assert r"Café \u7814\u7a76 \U0001f600" in diagnostic
