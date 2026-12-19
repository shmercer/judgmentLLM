"""Installed, local reopening of configured Gemini rubric Batch coverage."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_gemini_batch_study import MODELS, audit_file, installed_cli, jsonl
from test_openai_direct_batch_cli import snapshot

from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.repository import Repository
from judgmentllm.planning import stable_id
from judgmentllm.results import RubricResult
from scripts.gemini_batch_fixture import CONFIGURED_KEY, JOB, Service, write_case


def _response(key: str, explanations: bool, *, tokens: int) -> dict[str, Any]:
    assessment = {
        "scores": [
            {"trait_id": trait, "category_label": label}
            | (
                {"explanation": f"Synthetic explanation for trait {trait}."}
                if explanations
                else {}
            )
            for trait, label in (("01", "top"), ("02", "001"))
        ]
    }
    return {
        "key": key,
        "response": {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "role": "model",
                        "parts": [{"text": json.dumps(assessment)}],
                    },
                }
            ],
            "usageMetadata": {
                "promptTokenCount": tokens,
                "candidatesTokenCount": 0,
                "totalTokenCount": tokens,
            },
        },
    }


@pytest.mark.serial
@pytest.mark.parametrize(
    ("version", "model", "capture", "explanations", "prepare_flag"),
    [
        (16, MODELS[0], "minimal", False, ()),
        (18, MODELS[1], "full", False, ("--gemini-expanded-result-file",)),
        (19, MODELS[0], "minimal", False, ("--gemini-stream-result-file",)),
        pytest.param(
            19,
            MODELS[1],
            "full",
            True,
            ("--gemini-stream-result-file",),
            marks=pytest.mark.r_interop,
        ),
    ],
    ids=("v16-minimal", "v18-full", "v19-minimal", "v19-full"),
)
def test_configured_rubric_schedule_reopens_original_plan(
    tmp_path: Path,
    version: int,
    model: str,
    capture: str,
    explanations: bool,
    prepare_flag: tuple[str, ...],
) -> None:
    config = write_case(tmp_path, count=3, capture=capture)
    values = json.loads(config.read_bytes())
    for trait in values["rubric"]["traits"]:
        trait["description"] = f"Assess the evidence for criterion {trait['trait_id']}."
        for level, description in zip(
            trait["levels"],
            (
                "No specific evidence.",
                "One relevant example.",
                "Two supported examples.",
            ),
            strict=True,
        ):
            level["description"] = description
    template = tmp_path / "prompt.txt"
    template.write_text(
        "Apply the authored criteria to this synthetic essay.\n"
        "{{ rubric }}\n{{ response }}\n{{ output_instructions }}",
        encoding="utf-8",
    )
    values.update(
        model=model,
        prompt={
            "file": str(template),
            "structured_output": "native",
            "native_mechanism": "gemini.generate_content.response_json_schema",
        },
    )
    values["execution"]["explanations"] = explanations
    values["generation"] = {"max_output_tokens": 2048}
    if version != 18:
        values["generation"]["reasoning"] = {
            "effort": "minimal" if model == MODELS[0] else "medium",
        }
    config.write_bytes(canonical_bytes(values))
    service = Service(tmp_path)
    service.set("model", f"models/{model}")
    service.set("native_prompt_prefix", "Apply the authored criteria")
    store = tmp_path / "store"
    selection = ("--run", "001", "--store", str(store))

    def cli(*args: str, expected: int = 0, remote: bool = False) -> dict[str, Any]:
        return installed_cli(
            tmp_path,
            *args,
            *selection,
            fixture=remote or args[:2] == ("batch", "prepare"),
            configured=remote,
            credential=("GEMINI_API_KEY", CONFIGURED_KEY) if remote else None,
            expected=expected,
        )

    prepared = cli(
        "batch", "prepare", "--enable-remote", *prepare_flag, "--config", str(config)
    )
    manifest = Path(prepared["artifacts"]["manifest"])
    assert json.loads(manifest.read_bytes())["schema_version"] == version
    seal = bytes_digest(manifest.read_bytes())
    remote = ("--gemini-developer-seal", seal)

    def publish() -> dict[str, Any]:
        return cli("results", "provenance")["data"]

    destination = tmp_path / "schedule"
    destination.mkdir()
    rejected = tmp_path / "rejected"
    rejected.mkdir()

    def schedule(
        audit: dict[str, Any],
        *options: str,
        expected: int = 0,
    ) -> dict[str, Any]:
        before = snapshot(store), service.calls()
        reply = cli(
            "batch",
            "rubric-schedule",
            "--source-manifest-sha256",
            seal,
            "--bundle-id",
            audit["manifest"]["bundle_id"],
            "--audit-manifest-sha256",
            bytes_digest(Path(audit["manifest_path"]).read_bytes()),
            "--destination",
            str(rejected if expected else destination),
            *options,
            expected=expected,
        )
        assert (snapshot(store), service.calls()) == before
        if expected:
            assert reply["status"] == "error" and not list(rejected.iterdir())
        return reply

    v19_full = version == 19 and capture == "full"
    missing_member = version == 19 and capture == "minimal"
    if v19_full:
        schedule(publish(), expected=1)
    cli("batch", "submit", *remote, remote=True)
    (receipt,) = (
        path
        for path in (manifest.parent / "batch/operations").glob("*.json")
        if json.loads(path.read_bytes())["remote_id"] == JOB
    )
    receipt_raw = receipt.read_bytes()
    receipt_sha = bytes_digest(receipt_raw)
    zero = publish()
    assert not jsonl(audit_file(zero, "results.jsonl"))
    assert schedule(zero)["data"]["row_count"] == 6
    keys = service.get("keys")
    rows = [
        _response(keys[2], explanations, tokens=10),
        _response(keys[0], explanations, tokens=0),
    ]
    if not missing_member:
        rows.insert(
            1,
            {
                "key": keys[1],
                "status": {"code": 13, "message": "Internal error encountered."},
            },
        )
    service.set("result", "".join(json.dumps(row) + "\n" for row in rows))
    cli("batch", "resume", *remote, "--max-result-rows", "1", expected=3, remote=True)
    partial = publish()
    assert [row["item_id"] for row in jsonl(audit_file(partial, "results.jsonl"))] == [
        "003",
        "003",
    ]
    cli("batch", "resume", *remote, expected=3, remote=True)
    settled = publish()
    assert service.calls().count("create") == 1
    for original in (config, template, Path(values["input"])):
        original.unlink()

    settled_options = () if missing_member else ("--require-settled",)
    replies = [
        schedule(zero),
        schedule(partial),
        schedule(settled, *settled_options, "--create-receipt-sha256", receipt_sha),
    ]
    prepared_members = jsonl(audit_file(zero, "members.jsonl"))
    for audit, reply in zip((zero, partial, settled), replies, strict=True):
        report = reply["data"]
        assert reply["run_id"] == "001" and reply["run_status"] is None
        assert (report["rubric_schedule_version"], report["row_schema"]) == (
            1,
            "batch-rubric-task-v1",
        )
        assert report["audit_manifest"] == audit["manifest"]
        assert report["audit"]["cut"] == audit["manifest"]["cut"]
        assert report["create_receipt_sha256"] == receipt_sha
        assert report["requested_model"] == model
        path = Path(reply["artifacts"]["rubric_schedule"])
        assert report["file"]["sha256"] == bytes_digest(path.read_bytes())
        assert jsonl(path) == [
            {
                "task_id": stable_id("task", "rubric", item, trait),
                "item_id": item,
                "trait_id": trait,
                **{
                    field: member["preparation"][field]
                    for field in ("request_uid", "member_key", "shard_id")
                },
                "score_requested": True,
                "explanation_requested": explanations,
            }
            for item, member in zip(
                ("001", "002", "003"), prepared_members, strict=True
            )
            for trait in ("01", "02")
        ]
    assert len({reply["data"]["file"]["sha256"] for reply in replies}) == 1
    assert len({reply["data"]["audit"]["bundle_id"] for reply in replies}) == 3
    members = jsonl(audit_file(settled, "members.jsonl"))
    assert (members[1]["evidence"] is None) == missing_member
    observed = [row["evidence"] for row in members if row["evidence"] is not None]
    assert [evidence["usage"]["total_tokens"] for evidence in observed] == (
        [0, 10] if missing_member else [0, None, 10]
    )
    assert [
        evidence["retained"]["relative_path"] is not None for evidence in observed
    ] == [capture == "full"] * len(observed)
    results = jsonl(audit_file(settled, "results.jsonl"))
    admitted = [row for row in results if row["status"] == "complete"]
    assert [(row["item_id"], row["primary_score"]) for row in admitted] == [
        ("003", 7.0),
        ("003", 1.0),
        ("001", 7.0),
        ("001", 1.0),
    ]
    assert all(bool(row["explanation"]) == explanations for row in admitted)
    assert {row["status"] for row in results if row["item_id"] == "002"} == (
        set() if missing_member else {"errored"}
    )
    if missing_member:
        schedule(settled, "--require-settled", expected=1)

    if v19_full:
        schedule(partial, "--require-settled", expected=1)
        schedule(partial, "--create-receipt-sha256", "0" * 64, expected=1)
        schedule(
            partial,
            "--audit-manifest-sha256",
            replies[2]["data"]["audit"]["manifest_sha256"],
            expected=1,
        )
        for path in (receipt, audit_file(partial, "results.jsonl")):
            raw = path.read_bytes()
            path.write_bytes(b"x" + raw[1:])
            try:
                schedule(partial, expected=1)
            finally:
                path.write_bytes(raw)
        with Repository(store) as repository:
            artifact = ArtifactStore(repository.run_directory("001")).put(
                b"later local artifact"
            )
            repository.register_artifact("001", artifact)
            assert (store / "registry.sqlite3-wal").stat().st_size > 0
            assert schedule(partial) == replies[1]
        for watermark in ("event_high_water_mark", "fact_high_water_mark"):
            forged = _unmatched_cut(store, settled, watermark)
            cli("results", "provenance", "--bundle-id", forged["manifest"]["bundle_id"])
            schedule(forged, expected=1)
        with Repository(store) as repository, repository.transaction():
            (trigger,) = repository.connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='results_no_update'"
            ).fetchone()
            seq, raw = repository.connection.execute(
                "SELECT result_seq,record_json FROM results WHERE run_id='001' ORDER BY result_seq LIMIT 1"
            ).fetchone()
            changed = RubricResult.model_validate_json(raw).model_copy(
                update={"item_id": "001"}
            )
            repository.connection.execute("DROP TRIGGER results_no_update")
            repository.connection.execute(
                "UPDATE results SET record_json=?,record_sha256=? WHERE result_seq=?",
                (
                    canonical_bytes(changed).decode(),
                    semantic_digest("normalized-result", changed),
                    seq,
                ),
            )
            repository.connection.execute(trigger)
        schedule(settled, expected=1)
        # Publish the wrong normalized association with fresh companion hashes.
        schedule(publish(), expected=1)
        _r_proof(tmp_path, replies)


def _unmatched_cut(
    store: Path, audit: dict[str, Any], watermark: str
) -> dict[str, Any]:
    manifest = audit["manifest"].copy()
    cut = manifest["cut"] | {watermark: manifest["cut"][watermark] + 10_000}
    bundle = semantic_digest("native-batch-audit-v1", ["001", cut])
    manifest.update(cut=cut, bundle_id=bundle)
    with Repository(store) as repository:
        artifacts = ArtifactStore(repository.run_directory("001"))
        identity = artifacts.put(canonical_bytes(manifest), "application/json")
        repository.register_artifact("001", identity)
        reference = f"batch/audits/{bundle}.json"
        artifacts.publish_reference(identity, reference)
    return {
        "manifest": manifest,
        "manifest_path": str(artifacts.reference_path(reference)),
    }


def _r_proof(directory: Path, replies: list[dict[str, Any]]) -> None:
    scripts = Path(__file__).with_name("r")
    paths: list[str] = []
    for index, reply in enumerate(replies):
        path = directory / f"coverage-{index}.json"
        path.write_bytes(canonical_bytes(reply))
        paths.append(str(path))
    subprocess.run(
        ["Rscript", "--vanilla", str(scripts / "gemini-rubric-schedule.R"), *paths],
        check=True,
        cwd=directory,
        timeout=30,
    )
