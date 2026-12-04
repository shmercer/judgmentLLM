"""Fresh-process proof at Gemini Batch's physical and durable boundaries."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_gemini_batch import accept, facts, prepare_shards

from judgmentllm import native_batch
from scripts.gemini_batch_fixture import Service, installed, write_case

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts" / "gemini_batch_fixture.py"


def cut(directory: Path, verb: str, checkpoint: str) -> None:
    env = {
        name: value
        for name, value in os.environ.items()
        if name.upper()
        in {"PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TEMP", "TMP"}
    }
    env["PYTHONPATH"] = str(ROOT / "src")
    child = subprocess.run(
        [sys.executable, "-B", str(HELPER), "cut", str(directory), verb, checkpoint],
        cwd=directory,
        env=env,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert child.returncode == 73, child.stderr.decode(errors="replace")


@pytest.mark.serial
def test_gemini_dead_owners_consume_unforwarded_media_admissions(
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    native_batch.prepare_batch(
        write_case(tmp_path), store=root, run_id="001", enable_remote=True
    )
    service = Service(tmp_path)
    with installed(service):
        accept(root)
    for _ in range(3):
        cut(tmp_path, "collect", "after_gemini_batch_media_admission")
    assert [fact["sequence"] for fact in facts(root, "gemini-admission:")] == [1, 2, 3]
    assert "media" not in service.calls()
    with installed(service):
        failed = native_batch.collect_batch("001", store=root)
    assert failed.outcome == "error"
    assert facts(root, "gemini-failure:")[0]["code"] == "collection_no_progress"
    assert "media" not in service.calls()


@pytest.mark.serial
@pytest.mark.parametrize(
    "stage", ["intent", "upload-receipt", "create-headers", "create-receipt"]
)
def test_gemini_fresh_process_receipt_only_recovery(tmp_path: Path, stage: str) -> None:
    root = tmp_path / "store"
    native_batch.prepare_batch(
        write_case(tmp_path), store=root, run_id="001", enable_remote=True
    )
    checkpoint = {
        "intent": "after_batch_intent",
        "upload-receipt": "after_batch_operation_receipt:finalize",
        "create-headers": "after_gemini_batch_headers:create",
        "create-receipt": "after_batch_operation_receipt:create",
    }[stage]
    cut(tmp_path, "submit", checkpoint)
    service = Service(tmp_path)
    with installed(service):
        if stage == "intent":
            assert native_batch.submit_batch("001", store=root).outcome == "partial"
            assert service.calls() == []
        elif stage == "upload-receipt":
            assert native_batch.resume_batch("001", store=root).batch.accepted_jobs == 0
            assert service.calls() == ["start", "finalize"]
            assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
        elif stage == "create-headers":
            assert native_batch.resume_batch("001", store=root).batch.accepted_jobs == 1
            assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 1
            assert [
                record["phase"]
                for record in facts(root, "gemini-http:")
                if record["stage"] == "create"
            ] == ["headers"]
        else:
            assert native_batch.resume_batch("001", store=root).batch.accepted_jobs == 1
    assert service.calls().count("start") == int(stage != "intent")
    assert service.calls().count("create") == int(stage != "intent")


@pytest.mark.serial
@pytest.mark.parametrize(
    "stage",
    [
        "after_gemini_batch_eof",
        "after_batch_member_receipt",
        "after_batch_member_observation",
        "during_batch_results",
        "before_gemini_batch_cursor",
    ],
)
def test_gemini_fresh_process_member_recovery(tmp_path: Path, stage: str) -> None:
    root = tmp_path / "store"
    native_batch.prepare_batch(
        write_case(tmp_path), store=root, run_id="001", enable_remote=True
    )
    service = Service(tmp_path)
    with installed(service):
        accept(root)
    cut(tmp_path, "collect", stage)
    assert service.calls().count("media") == 1
    assert not facts(root, "gemini-source:")
    with installed(service):
        assert native_batch.resume_batch("001", store=root).outcome == "ok"
    assert len(facts(root, "gemini-eof:")) == 1
    if stage == "after_gemini_batch_eof":
        assert [record["stalls"] for record in facts(root, "gemini-admission:")] == [
            1,
            1,
        ]
    assert facts(root, "gemini-source:")[-1]["position"] == 2
    assert service.calls().count("create") == 1


@pytest.mark.serial
@pytest.mark.parametrize("before", ["mark", "prelude", "dispatch"])
def test_gemini_selection_mark_survives_only_the_committed_cut(
    tmp_path: Path, before: str
) -> None:
    root, service = prepare_shards(tmp_path)
    with installed(service):
        assert native_batch.submit_batch("001", store=root).batch.accepted_jobs == 2
        assert native_batch.poll_batch("001", store=root).outcome == "ok"
    calls = service.calls()
    checkpoint = {
        "mark": "before_gemini_batch_selection",
        "prelude": "after_gemini_batch_selection",
        "dispatch": "after_gemini_batch_media_admission",
    }[before]
    cut(tmp_path, "collect", checkpoint)
    assert service.calls()[len(calls) :] == (
        ["job", "file"] if before == "dispatch" else []
    )
    assert len(facts(root, "gemini-selection:")) == int(before != "mark")
    assert len(facts(root, "gemini-admission:")) == int(before == "dispatch")
    assert "media" not in service.calls()
    with installed(service):
        assert native_batch.collect_batch("001", store=root).outcome == "partial"
        assert service.calls(int(before != "mark")).count("media") == 1
        assert native_batch.resume_batch("001", store=root).outcome == "ok"
    assert service.calls(0).count("media") == service.calls(1).count("media") == 1
    assert [mark["ordinal"] for mark in facts(root, "gemini-selection:")] == (
        [0, 1] if before == "mark" else [0, 1, 0]
    )
    assert len(facts(root, "gemini-admission:")) == 2 + (before == "dispatch")
    assert (
        native_batch.export_batch_provenance(
            "001", store=root
        ).manifest.cut.member_receipt_count
        == 18
    )
