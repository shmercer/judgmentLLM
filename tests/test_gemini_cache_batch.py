"""Original Gemini Developer Batch named caching through the installed CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from judgmentllm import lifecycle
from judgmentllm.native_batch import export_batch_provenance
from judgmentllm.persistence._authority_io import AuthorityVolumeError
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.hashing import bytes_digest
from scripts.gemini_batch_fixture import CONFIGURED_KEY, Service, write_case


def installed_cli(
    root: Path,
    *args: str,
    credential: tuple[str, str] | None = None,
    expected: int = 0,
    configured: bool = True,
    temporary: Path | None = None,
) -> dict[str, Any]:
    executable = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    fixture = Path(__file__).resolve().parents[1] / "scripts/gemini_batch_fixture.py"
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper()
        in {"PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TEMP", "TMP"}
    }
    env.update(HOME=str(root), USERPROFILE=str(root))
    if temporary is not None:
        env["TMPDIR"] = str(temporary)
    if credential is not None:
        env[credential[0]] = credential[1]
    result = subprocess.run(
        [
            sys.executable,
            str(fixture),
            "configured-cli" if configured else "cli",
            str(root),
            str(executable),
            *args,
            "--json",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == expected, (result.stdout, result.stderr)
    return json.loads(result.stdout) if expected != 73 else {}


def cache_batch_case(root: Path, model: str) -> Path:
    config = write_case(root, count=2)
    values = json.loads(config.read_bytes())
    values["model"] = model
    values["prompt"] = {
        "structured_output": "native",
        "native_mechanism": "gemini.generate_content.response_json_schema",
        "cache_breakpoints": [{"after": "assessment"}],
        "gemini_cache_max_creates": 1,
    }
    values["execution"]["cache_policy"] = "explicit"
    config.write_text(json.dumps(values), encoding="utf-8")
    return config


def test_named_batch_validation_reports_unavailable_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = cache_batch_case(tmp_path, "gemini-compatible-synthetic-vnext")

    def unavailable(_: Path) -> None:
        raise AuthorityVolumeError("Synthetic unsupported volume.")

    monkeypatch.setattr(lifecycle, "qualify_volume", unavailable)
    report = lifecycle.validate_inputs(config)
    assert not report.valid
    issue = report.issues[-1]
    assert issue.field == "storage" and issue.code == "unsupported_capability"
    assert "system temporary directory" in issue.message


@pytest.mark.parametrize("lost_create", [False, True])
def test_named_cache_keeps_the_original_batch_identity(
    tmp_path: Path, lost_create: bool
) -> None:
    try:
        require_authority_runtime()
    except AuthorityRuntimeError:
        pytest.skip("Managed Gemini Batch requires a qualified native runtime")
    model = (
        "gemini-3.5-flash-lite" if lost_create else "gemini-compatible-synthetic-vnext"
    )
    config = cache_batch_case(tmp_path, model)
    service = Service(tmp_path)
    service.set("study_prepare", True)
    service.set("study_pure_success", True)
    service.set("model", f"models/{model}")
    service.set("named_cache", True)
    service.set("shards", 2)
    store = tmp_path / "store"
    ManagedCatalog(store).bootstrap()
    original = ("--store", str(store), "--run", "named-cache-batch")

    unsuitable_scratch = None
    if os.name == "posix" and not lost_create:
        unsuitable_scratch = tmp_path / "untrusted-temporary-files"
        unsuitable_scratch.mkdir()
        unsuitable_scratch.chmod(0o777)
    validation = installed_cli(
        tmp_path,
        "validate",
        "--config",
        str(config),
        temporary=unsuitable_scratch,
    )
    assert validation["data"]["valid"] and not service.calls()
    if unsuitable_scratch is not None:
        assert not list(unsuitable_scratch.iterdir())
    preview = installed_cli(
        tmp_path,
        "templates",
        "preview",
        "--prepared",
        "--config",
        str(config),
        "--item-id",
        "001",
    )
    (selected,) = preview["data"]["requests"]
    assert (
        selected["gemini_named_cache"]["final_provider_wire"]
        == "deferred_until_cache_binding"
    )
    prepared = installed_cli(
        tmp_path,
        "batch",
        "prepare",
        *original,
        "--config",
        str(config),
        "--max-job-requests",
        "1",
        "--max-job-input-bytes",
        "65536",
        configured=True,
    )
    assert not service.calls()
    assert prepared["data"]["batch"]["jobs"] == 2
    assert not prepared["data"].get("gemini_cache_usage")

    credentials = ("GOOGLE_API_KEY", CONFIGURED_KEY)
    if lost_create:
        service.set("configured_cut", "lost_cache")
        installed_cli(
            tmp_path,
            "batch",
            "submit",
            *original,
            configured=True,
            credential=credentials,
            expected=73,
        )
        service.set("configured_cut", None)
        installed_cli(
            tmp_path,
            "batch",
            "submit",
            *original,
            configured=True,
            credential=credentials,
            expected=1,
        )
        current = installed_cli(
            tmp_path, "batch", "status", *original, configured=True
        )["data"]
        assert service.calls() == ["cache"]
        assert current["batch"]["accepted_jobs"] == 0
        assert current["gemini_cache_usage"]["unresolved_creates"] == 1
        return

    dispatched = installed_cli(
        tmp_path, "batch", "submit", *original, configured=True, credential=credentials
    )
    assert dispatched["data"]["batch"]["accepted_jobs"] == 2
    assert service.calls() == ["cache"] + ["start", "finalize", "input", "create"] * 2
    resource = "cachedContents/Synthetic_Cache_1"
    cache = service.get(resource)
    assert cache["model"] == f"models/{model}"
    assert cache["ttl"] == "93600s"
    prefix = cache["contents"][0]["parts"][0]["text"]
    assert (
        bytes_digest(prefix.encode())
        == selected["gemini_named_cache"]["protected_prefix"]["sha256"]
    )
    for slot in range(2):
        (actual,) = service.get("named_rows", slot)
        assert actual["request"]["cachedContent"] == resource
        assert "responseJsonSchema" in actual["request"]["generationConfig"]
        if slot == 0:
            suffix = actual["request"]["contents"][0]["parts"][0]["text"]
            assert prefix + suffix == selected["prompt_text"]

    collected = installed_cli(
        tmp_path, "batch", "resume", *original, configured=True, credential=credentials
    )
    assert collected["run_status"] == "completed"
    result = installed_cli(tmp_path, "results", "export", *original, configured=True)
    assert result["run_status"] == "completed"
    published = export_batch_provenance("named-cache-batch", store=store)
    reopened = installed_cli(
        tmp_path,
        "results",
        "provenance",
        *original,
        "--bundle-id",
        published.manifest.bundle_id,
    )
    assert reopened["data"]["manifest"]["bundle_id"] == published.manifest.bundle_id
    assert service.calls().count("cache") == 1
