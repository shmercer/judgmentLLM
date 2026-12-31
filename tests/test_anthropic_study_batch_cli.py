"""Fresh console processes exercise the sealed study route without external I/O."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import Any

import pytest

from judgmentllm import BatchProgressEventV1
from judgmentllm.persistence.repository import ReadOnlyRepository
from scripts.anthropic_batch_fixture import Service, write_case

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Private Linux store")
ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = ROOT / "tests/fixtures/anthropic_study_batch_cli.py"
BATCH = "/v1/messages/batches"
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
WORKSPACE = "wrkspc_SyntheticStudyCLI"
STUDY_NOW = datetime(2030, 1, 1, tzinfo=UTC)
STUDY_EXPIRY = STUDY_NOW + timedelta(minutes=5)


def cli(
    root: Path,
    *args: str,
    mode: str = "fixture",
    fault: str = "",
    code: int = 0,
    progress: list[BatchProgressEventV1] | None = None,
    timeout: float | None = None,
    wave_sync_fd: int | None = None,
) -> dict[str, Any]:
    wheel = os.environ.get("JUDGMENTLLM_TEST_WHEEL_PYTHON")
    python = Path(wheel or sys.executable)
    command = [
        str(python),
        "-I",
        "-B",
        str(BOOTSTRAP),
        str(python.with_name("judgmentllm")),
        "wheel" if wheel else "development",
        mode,
        fault,
        *args,
        "--json",
    ]
    env = {"HOME": str(root), "TMPDIR": str(root), "PATH": os.defpath}
    if wave_sync_fd is not None:
        env["JUDGMENTLLM_TEST_WAVE_SYNC_FD"] = str(wave_sync_fd)
    if mode == "ambient":
        env["ANTHROPIC_API_KEY"] = "synthetic-anthropic-ambient"
    elif mode in ("ordinary", "ordinary-replaced"):
        env["ANTHROPIC_API_KEY"] = (
            "synthetic-anthropic-carrier-alpha-key"
            if mode == "ordinary"
            else "synthetic-anthropic-replaced-key"
        )
    resource_case = bool(os.environ.get("JUDGMENTLLM_TEST_ANTHROPIC_STUDY_RESOURCE"))
    if resource_case and shutil.which("time"):
        command = [
            "/usr/bin/time",
            "--append",
            "--output",
            str(root / "study-times.log"),
            "--format",
            f"{' '.join(args[:2])} elapsed_seconds=%e peak_rss_kib=%M",
            *command,
        ]
    started = monotonic()
    result = subprocess.run(
        command,
        cwd=root,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout if timeout is not None else (3600 if resource_case else 60),
        pass_fds=() if wave_sync_fd is None else (wave_sync_fd,),
    )
    assert not (root / "forbidden-io").exists()
    for marker in (
        "synthetic-anthropic-carrier",
        "synthetic-anthropic-replaced",
        "synthetic-anthropic-ambient",
        WORKSPACE,
    ):
        assert marker not in result.stdout + result.stderr
    if result.returncode != code:
        try:
            envelope = json.loads(result.stdout)
        except ValueError:
            summary = result.stdout[-1200:]
        else:
            data: dict[str, Any] = envelope.get("data") or {}
            jobs: list[dict[str, Any]] = data.get("original_jobs") or []
            summary = json.dumps(
                {
                    "status": envelope.get("status"),
                    "run_status": envelope.get("run_status"),
                    "error": envelope.get("error"),
                    "batch": data.get("batch"),
                    "collection": data.get("collection"),
                    "original_job_states": [job["state"] for job in jobs],
                }
            )
        pytest.fail(
            f"{' '.join(args[:2])} exited {result.returncode}, expected {code}, "
            f"after {monotonic() - started:.2f}s\n"
            f"{summary}\n{result.stderr[-1800:]}"
        )
    if code == 77:
        assert not result.stdout
        return {}
    envelope = json.loads(result.stdout)
    assert envelope["command"] == " ".join(args[:2])
    assert envelope["status"] == {0: "ok", 1: "error", 2: "error", 3: "partial"}[code]
    for line in result.stderr.splitlines():
        event = json.loads(line)["event"]
        if event == "batch_progress" and progress is not None:
            progress.append(BatchProgressEventV1.model_validate_json(line))
        else:
            assert event in {"diagnostic", "progress"}
    return envelope


def prepare(
    root: Path,
    model: str = HAIKU,
    capture: str = "full",
    workspace: str | None = None,
    tokens: int | None = 4096,
) -> tuple[Service, tuple[str, ...], tuple[str, ...], str]:
    config = write_case(root, capture=capture)
    spec = json.loads(config.read_bytes())
    spec["model"] = model
    spec["prompt"] = {
        "structured_output": "native",
        "native_mechanism": "anthropic.messages.output_config.format",
        "output_order": "together",
    }
    if tokens is not None:
        spec["generation"] = {"max_output_tokens": tokens}
    config.write_text(json.dumps(spec), encoding="utf-8")
    return prepare_study(root, config, model, capture, workspace)


def prepare_study(
    root: Path,
    config: Path,
    model: str,
    capture: str,
    workspace: str | None = None,
    *,
    max_members: int = 2,
) -> tuple[Service, tuple[str, ...], tuple[str, ...], str]:
    store = root / "store"
    store.mkdir(mode=0o700)
    scope = ("--run", "001", "--store", str(store))
    ready = cli(
        root, "batch", "prepare", *scope, "--config", str(config), mode="closed"
    )
    manifest = Path(ready["artifacts"]["manifest"])
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    service = Service(root / "service.sqlite")
    service.enroll(store, "001", "alpha")
    service.set("study_workspace", workspace)
    service.set("study_now", STUDY_NOW.isoformat())
    service.set("study_expires_at", STUDY_EXPIRY.isoformat())
    service.set(
        "study_policy",
        {
            "provider": "anthropic",
            "endpoint": "messages",
            "model": model,
            "jobs": 1,
            "routing": "workspace_header" if workspace else "credential_scoped",
            "capture": capture,
            "max_members": max_members,
            "max_request_bytes": 100_000,
            "max_output_tokens_per_member": 4096,
            "max_result_record_bytes": 65_536,
            "max_result_source_bytes": 1_048_576,
            "approved_spend_microusd": 100_000,
            "bounded_spend_microusd": 80_000,
            "approved_retention_days": 30,
            "bounded_retention_days": 29,
        },
    )
    approval = (
        "batch",
        "approve-anthropic-submit",
        *scope,
        "--credential-selector",
        "provider=anthropic",
        "--manifest-sha256",
        seal,
    )
    return (
        service,
        (*scope, "--anthropic-study-seal", seal),
        approval,
        str(manifest.parent),
    )


def store_bytes(root: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in (root / "store").rglob("*") if p.is_file()}


def read_create_proof(
    root: Path, scope: tuple[str, ...], seal: str, *args: str
) -> dict[str, Any]:
    before = store_bytes(root)
    envelope = cli(
        root,
        "batch",
        "create-proof",
        *scope,
        "--manifest-sha256",
        seal,
        *args,
        mode="closed",
        fault="forbid_ordinary_auth",
    )
    assert store_bytes(root) == before
    assert envelope["run_id"] == "001"
    assert envelope["data"]["proof_version"] == 1
    return envelope["data"]


def assert_collection_session_mismatch(
    root: Path, scope: tuple[str, ...], action: str, commitment: str, fault: str
) -> None:
    error = cli(
        root,
        "batch",
        action,
        *scope,
        "--expected-create-proof-sha256",
        commitment,
        mode="ordinary",
        fault=fault,
        code=2,
    )["error"]
    assert (
        error["category"] == "validation" and "proof does not match" in error["message"]
    )
    assert (root / "drift-create-proof-job").read_text(encoding="utf-8") == action
    with ReadOnlyRepository(root / "store", preserve_files=True) as repository:
        assert repository.get_owner("001") is None


def test_installed_extended_wait_reopens_the_original_receipt(tmp_path: Path) -> None:
    service, scope, approval, run = prepare(tmp_path)
    cli(tmp_path, *approval)
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_batch_operation_receipt",
        code=77,
    )
    (receipt,) = (Path(run) / "batch/operations").glob("*.json")
    original = receipt.read_bytes()
    job = BATCH + "/" + json.loads(original)["remote_id"]
    result = cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--wait-seconds",
        "120",
        "--max-result-rows",
        "1",
        fault="advance_wait_clock",
    )
    assert result["run_status"] == "completed"
    assert result["data"]["batch"]["accepted_jobs"] == 1
    assert receipt.read_bytes() == original
    events = service.events()
    assert [path for method, path in events if method == "POST"] == [BATCH]
    assert [
        event
        for event in events
        if event in (("GET", job + "/results"), ("WAIT", "30"))
    ] == [
        ("GET", job + "/results"),
        ("WAIT", "30"),
        ("GET", job + "/results"),
        ("WAIT", "30"),
        ("GET", job + "/results"),
    ]


def test_installed_study_rejects_stale_or_changed_expiry_before_lookup(
    tmp_path: Path,
) -> None:
    service, scope, approval, run = prepare(tmp_path)
    snapshot = store_bytes(tmp_path)
    service.set("study_now", STUDY_EXPIRY.isoformat())
    error = cli(tmp_path, *approval, code=2)["error"]
    assert "approval has expired" in error["message"]
    assert service.events() == []
    assert store_bytes(tmp_path) == snapshot

    service.set("study_now", STUDY_NOW.isoformat())
    cli(tmp_path, *approval)
    approved = json.loads(
        (Path(run) / "batch/anthropic-study-approval.json").read_bytes()
    )
    assert datetime.fromisoformat(approved["expires_at"]) == STUDY_EXPIRY
    snapshot = store_bytes(tmp_path)
    service.set("study_expires_at", (STUDY_EXPIRY + timedelta(minutes=1)).isoformat())
    cli(tmp_path, "batch", "submit", *scope, code=1)
    service.set("study_expires_at", STUDY_EXPIRY.isoformat())
    service.set("study_now", STUDY_EXPIRY.isoformat())
    cli(tmp_path, "batch", "submit", *scope, code=2)
    assert service.events() == [("LOOKUP", "initial")]
    assert store_bytes(tmp_path) == snapshot

    service.set("study_now", STUDY_NOW.isoformat())
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_batch_operation_receipt",
        code=77,
    )
    snapshot = store_bytes(tmp_path)
    events = service.events()
    service.set("study_now", STUDY_EXPIRY.isoformat())
    for action in (("collect",), ("collect", "--wait"), ("resume",)):
        error = cli(tmp_path, "batch", *action, *scope, code=2)["error"]
        assert "approval has expired" in error["message"]
    assert service.events() == events
    assert store_bytes(tmp_path) == snapshot


def test_installed_study_expiry_after_intent_blocks_forward(tmp_path: Path) -> None:
    service, scope, approval, run = prepare(tmp_path)
    cli(tmp_path, *approval)
    error = cli(
        tmp_path, "batch", "submit", *scope, fault="expire_before_forward", code=2
    )["error"]
    assert "approval has expired" in error["message"]
    assert service.events() == [("LOOKUP", "initial"), ("LOOKUP", "original")]
    assert not list((Path(run) / "batch/operations").glob("*.json"))
    cli(tmp_path, "batch", "submit", *scope, code=1)
    unresolved = cli(tmp_path, "batch", "resume", *scope, code=3)["data"]["batch"]
    assert unresolved["unresolved_operations"] == 1
    assert service.events() == [("LOOKUP", "initial"), ("LOOKUP", "original")]


def test_installed_study_preserves_an_expiry_with_offset_seconds(
    tmp_path: Path,
) -> None:
    service, scope, approval, run = prepare(tmp_path)
    issued = "2030-01-01T00:05:00+00:00:30"
    cutoff = datetime(2030, 1, 1, 0, 4, 30, tzinfo=UTC)
    service.set("study_expires_at", issued)
    cli(tmp_path, *approval)
    approved = json.loads(
        (Path(run) / "batch/anthropic-study-approval.json").read_bytes()
    )
    assert approved["expires_at"] == "2030-01-01T00:04:30Z"
    # The original offset still identifies the committed UTC instant.
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_batch_operation_receipt",
        code=77,
    )
    snapshot = store_bytes(tmp_path)
    events = service.events()
    service.set("study_expires_at", approved["expires_at"])
    service.set("study_now", cutoff.isoformat())
    error = cli(tmp_path, "batch", "collect", *scope, "--wait", code=2)["error"]
    assert "approval has expired" in error["message"]

    # A later grant using the rounded timestamp must fail the scope check.
    service.set("study_expires_at", STUDY_EXPIRY.isoformat())
    cli(tmp_path, "batch", "collect", *scope, "--wait", code=1)
    assert service.events() == events
    assert store_bytes(tmp_path) == snapshot


@pytest.mark.parametrize(
    ("fault", "code", "idle"),
    [("advance_wait_clock", 2, "15"), ("drift_wait_receipt", 1, "30")],
)
def test_installed_extended_wait_denies_expiry_or_a_changed_receipt_pin(
    tmp_path: Path,
    fault: str,
    code: int,
    idle: str,
) -> None:
    service, scope, approval, run = prepare(tmp_path)
    cli(tmp_path, *approval)
    cli(tmp_path, "batch", "submit", *scope)
    (receipt,) = (Path(run) / "batch/operations").glob("*.json")
    original = receipt.read_bytes()
    job = BATCH + "/" + json.loads(original)["remote_id"]
    if code == 2:
        service.set("study_now", (STUDY_EXPIRY - timedelta(seconds=15)).isoformat())
    before = service.events()
    progress: list[BatchProgressEventV1] = []
    error = cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        "--wait-seconds",
        "120",
        "--max-result-rows",
        "1",
        "--progress-jsonl",
        fault=fault,
        code=code,
        progress=progress,
    )["error"]
    assert error["category"] == ("validation" if code == 2 else "execution")
    assert progress[0].stage == "started"
    assert progress[-1].stage == ("approval_expired" if code == 2 else "failed")
    if code == 2:
        assert "approval has expired" in error["message"]
    after = service.events()[len(before) :]
    assert [event for event in after if event[0] == "LOOKUP"] == [
        ("LOOKUP", "original")
    ]
    assert [event for event in after if event[0] in ("GET", "WAIT")] == [
        ("GET", job),
        ("GET", job),
        ("GET", job + "/results"),
        ("WAIT", idle),
    ]
    assert not [event for event in after if event[0] == "POST"]
    assert receipt.read_bytes() == original


@pytest.mark.parametrize(
    ("model", "capture", "workspace"),
    [(HAIKU, "full", None), (SONNET, "minimal", WORKSPACE)],
)
def test_installed_study_receipt_first_collection(
    tmp_path: Path, model: str, capture: str, workspace: str | None
) -> None:
    service, scope, approval, run = prepare(tmp_path, model, capture, workspace)
    cli(tmp_path, *approval, mode="closed", code=2)
    cli(tmp_path, "batch", "submit", *scope, mode="closed", code=2)
    cli(tmp_path, "batch", "submit", *scope[:-2], code=2)
    cli(tmp_path, "batch", "submit", *scope, code=1)
    assert service.events() == []
    assert cli(tmp_path, *approval)["data"]["approved"] is True
    assert service.events() == [("LOOKUP", "initial")]
    cli(tmp_path, "batch", "submit", *scope, mode="wrong-key", code=1)
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="after_batch_operation_receipt",
        code=77,
    )
    (receipt,) = (Path(run) / "batch/operations").glob("*.json")
    original = receipt.read_bytes()
    job = BATCH + "/" + json.loads(original)["remote_id"]
    wire = json.loads(service.body())["requests"]
    assert len(wire) == 2
    for row in wire:
        params = row["params"]
        assert params["model"] == model and params["max_tokens"] == 4096
        assert params["output_config"]["format"]["type"] == "json_schema"
        assert not {"thinking", "temperature", "top_p"} & params.keys()
    before = service.events()
    policy = service.get("study_policy")
    service.set("study_policy", policy | {"approved_retention_days": 31})
    cli(tmp_path, "batch", "collect", *scope, "--wait", code=1)
    denied = cli(tmp_path, "batch", "submit", *scope, code=1)
    assert denied["error"]["category"] == "execution"
    assert service.events() == before
    service.set("study_policy", policy)
    elapsed = cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--wait",
        fault="elapsed_preflight",
        code=3,
    )
    assert elapsed["data"]["batch"]["accepted_jobs"] == 0
    assert service.events() == before
    unfit = cli(
        tmp_path, "batch", "collect", *scope, "--wait", "--max-io-steps", "100", code=3
    )["data"]["collection"]
    assert unfit["selection_pending"] and unfit["codes"] == ["collection_budget_unfit"]
    assert ("GET", job + "/results") not in service.events()
    partial = cli(
        tmp_path, "batch", "collect", *scope, "--max-result-rows", "1", code=3
    )
    assert partial["data"]["batch"]["accepted_jobs"] == 1
    completed = cli(tmp_path, "batch", "collect", *scope, "--wait", "--max-polls", "1")
    assert completed["run_status"] == "completed"
    events = service.events()
    assert [path for method, path in events if method == "POST"] == [BATCH]
    assert [path for method, path in events if method == "GET"].count(
        job + "/results"
    ) == 2
    cli(tmp_path, "batch", "resume", *scope)
    status = cli(tmp_path, "batch", "status", *scope[:-2], mode="closed")
    assert status["run_status"] == "completed"
    assert [e for e in service.events() if e[0] in ("GET", "POST")] == [
        e for e in events if e[0] in ("GET", "POST")
    ]
    assert receipt.read_bytes() == original
    report = cli(tmp_path, "results", "provenance", *scope[:-2])
    manifest = Path(report["data"]["manifest_path"])
    approval_record = json.loads(
        (Path(run) / "batch/anthropic-study-approval.json").read_bytes()
    )
    private = [b"synthetic-anthropic-carrier-alpha-key", WORKSPACE.encode()]
    for data in store_bytes(tmp_path).values():
        for needle in private:
            assert (
                needle not in data
                and hashlib.sha256(needle).hexdigest().encode() not in data
            )
    for exported in [
        manifest,
        *(
            Path(run) / f["artifact"]["relative_path"]
            for f in json.loads(manifest.read_bytes())["files"]
        ),
    ]:
        data = exported.read_bytes()
        assert approval_record["key_mac"].encode() not in data
        assert approval_record["nonce"].encode() not in data


@pytest.mark.parametrize("fault", ["after_batch_intent", "lost_ack"])
def test_installed_study_unknown_acceptance_stays_unresolved(
    tmp_path: Path, fault: str
) -> None:
    service, scope, approval, _ = prepare(tmp_path)
    cli(tmp_path, *approval)
    cli(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault=fault,
        code=77 if fault == "after_batch_intent" else 3,
    )
    snapshot, events = store_bytes(tmp_path), service.events()
    assert events.count(("POST", BATCH)) == (fault == "lost_ack")
    recovered = cli(tmp_path, "batch", "resume", *scope, code=3)["data"]["batch"]
    assert recovered["accepted_jobs"] == 0 and recovered["unresolved_operations"] == 1
    cli(tmp_path, "batch", "submit", *scope, code=1)
    assert (store_bytes(tmp_path), service.events()) == (snapshot, events)


def test_installed_study_reports_result_conflict_as_error(tmp_path: Path) -> None:
    service, scope, approval, _ = prepare(tmp_path)
    cli(tmp_path, *approval)
    cli(tmp_path, "batch", "submit", *scope)
    requests = json.loads(service.body())["requests"]
    duplicate = service.result_rows(1, requests, canceled=False)[-1]
    content = duplicate["result"]["message"]["content"][0]
    assessment = json.loads(content["text"])
    assessment["scores"][0]["category_label"] = "top"
    content["text"] = json.dumps(assessment)
    service.set("duplicate", True)
    service.set("last_wire_row", json.dumps(duplicate))
    result = cli(tmp_path, "batch", "collect", *scope, "--wait", code=1)
    assert result["data"]["batch"]["conflicts"] == 1
    assert service.events().count(("POST", BATCH)) == 1


def test_installed_study_denies_scope_and_budget_before_lookup(tmp_path: Path) -> None:
    service, scope, approval, _ = prepare(tmp_path)
    snapshot = store_bytes(tmp_path)
    cli(tmp_path, *approval, mode="ambient", code=2)
    cli(tmp_path, *approval[:-3], "provider=gemini", *approval[-2:], code=2)
    cli(tmp_path, "batch", "submit", *scope[:-1], "0" * 64, code=2)
    cli(tmp_path, "batch", "cancel", *scope, code=2)
    cli(tmp_path, "batch", "status", *scope, "--refresh", code=2)
    cli(
        tmp_path,
        "batch",
        "resume",
        *scope,
        "--retry-task",
        "001",
        "--retry-id",
        "001",
        code=2,
    )
    policy = service.get("study_policy")
    for override in (
        {"model": SONNET},
        {"endpoint": "chat"},
        {"jobs": 2},
        {"capture": "minimal"},
        {"max_members": 1},
        {"max_request_bytes": 1},
        {"max_output_tokens_per_member": 4095},
        {"max_result_record_bytes": 8_388_608},
        {"bounded_spend_microusd": 100_001},
        {"bounded_retention_days": 31},
    ):
        service.set("study_policy", policy | override)
        cli(
            tmp_path,
            *approval,
            code=1
            if override.keys()
            & {
                "model",
                "capture",
                "max_members",
                "max_request_bytes",
                "max_output_tokens_per_member",
            }
            else 2,
        )
    assert service.events() == []
    assert store_bytes(tmp_path) == snapshot


def test_installed_study_requires_an_explicit_output_limit(tmp_path: Path) -> None:
    service, _, approval, _ = prepare(tmp_path, tokens=None)
    cli(tmp_path, *approval, code=1)
    assert service.events() == []


@pytest.mark.parametrize(
    "record_limit, source_limit, failure",
    [(32, 65_536, "source_framing"), (64, 64, "source_limit")],
)
def test_installed_study_enforces_result_byte_limits(
    tmp_path: Path, record_limit: int, source_limit: int, failure: str
) -> None:
    service, scope, approval, _ = prepare(tmp_path)
    service.set(
        "study_policy",
        service.get("study_policy")
        | {
            "max_result_record_bytes": record_limit,
            "max_result_source_bytes": source_limit,
        },
    )
    cli(tmp_path, *approval)
    cli(tmp_path, "batch", "submit", *scope)
    result = cli(tmp_path, "batch", "collect", *scope, "--wait", code=1)
    assert result["data"]["batch"]["missing_members"] == 2
    assert result["data"]["collection"]["failed_sources"] == 1
    assert result["data"]["collection"]["codes"] == [failure]


@pytest.mark.r_interop
@pytest.mark.parametrize(("model", "capture"), [(HAIKU, "full"), (SONNET, "minimal")])
def test_installed_study_exports_in_r(tmp_path: Path, model: str, capture: str) -> None:
    _, scope, approval, _ = prepare(tmp_path, model, capture)
    cli(tmp_path, *approval)
    cli(tmp_path, "batch", "submit", *scope)
    cli(tmp_path, "batch", "collect", *scope, "--wait")
    report = cli(tmp_path, "results", "provenance", *scope[:-2])
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(ROOT / "examples/anthropic_batch_interoperability.R"),
            report["data"]["manifest_path"],
            capture,
            "rubric",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
