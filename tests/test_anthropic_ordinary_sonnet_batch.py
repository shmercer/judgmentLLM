"""Exercise ordinary direct Messages Batch through separate offline processes."""

import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_anthropic_batch_controls import direct_config
from test_anthropic_comparative_batch_cli import MECHANISM, study_spec
from test_anthropic_haiku_keyring import ITEM, KEY, TRAIT
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_study_batch_cli import (
    BATCH,
    HAIKU,
    ROOT,
    SONNET,
    assert_collection_session_mismatch,
    cli,
    read_create_proof,
    store_bytes,
)
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import (
    PACKAGE,
    companion,
    records,
    replace_companions,
)
from test_openai_responses_batch_study import archived_previews as archived_previews

from judgmentllm import BatchProgressEventV1, export_batch_rubric_schedule
from judgmentllm.config import load_run_spec
from judgmentllm.io import export_results_csv, write_results_jsonl
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import (
    bytes_digest,
    canonical_bytes,
    semantic_digest,
)
from judgmentllm.persistence.models import NotFoundError
from judgmentllm.persistence.native_batch import register
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.planning import stable_id
from judgmentllm.r_exports import export_rubric_r_csv
from judgmentllm.results import RubricResult
from scripts.anthropic_batch_fixture import Service, write_case

DirectRun = tuple[Path, dict[str, Any], dict[str, Any], list[str], dict[str, Any], int]


def independent_spec(model: str = SONNET) -> dict[str, Any]:
    stem = model.replace("-", "_")
    source = PACKAGE / "sources/rubric/configs" / f"{stem}__one_trait_score_only.yaml"
    spec = load_run_spec(source).model_dump(mode="json")
    spec["rubric"]["traits"] = [
        trait for trait in spec["rubric"]["traits"] if trait["trait_id"] == TRAIT
    ]
    spec["prompt"].update(structured_output="native", native_mechanism=MECHANISM)
    spec["execution"]["mode"] = "batch_native"
    return spec | {"generation": {"max_output_tokens": 2048}}


def prepare_case(
    root: Path, spec: dict[str, Any]
) -> tuple[Service, tuple[str, ...], Path]:
    config = root / "config.json"
    config.write_text(
        json.dumps(spec | {"output_path": str(root / "output")}), encoding="utf-8"
    )
    scope = ("--run", "001", "--store", str(root / "store"))
    prepared = cli(
        root, "batch", "prepare", *scope, "--config", str(config), mode="closed"
    )
    assert prepared["data"]["batch"]["accepted_jobs"] == 0
    return (
        Service(root / "service.sqlite"),
        scope,
        Path(prepared["artifacts"]["manifest"]),
    )


@pytest.mark.parametrize(
    ("model", "capture", "explanations"),
    [(HAIKU, "minimal", False), (SONNET, "full", True)],
)
def test_ordinary_messages_schedule_reopens_the_sealed_plan(
    tmp_path: Path, model: str, capture: str, explanations: bool
) -> None:
    spec = json.loads(write_case(tmp_path, capture=capture).read_bytes())
    spec["model"] = model
    spec["prompt"] = {
        "structured_output": "native",
        "native_mechanism": MECHANISM,
        "output_order": "together",
    }
    traits = ("02", "01")
    spec["execution"].update(groups=[traits], explanations=explanations)
    spec["generation"] = {"max_output_tokens": 2048}
    service, scope, manifest = prepare_case(tmp_path, spec)
    store = tmp_path / "store"
    seal = bytes_digest(manifest.read_bytes())
    output, denied = tmp_path / "schedule", tmp_path / "denied"
    output.mkdir()
    denied.mkdir()
    service.set(
        "message_override",
        json.dumps(
            {
                "scores": [
                    {"trait_id": trait, "category_label": "top"}
                    | (
                        {"explanation": "Synthetic result explanation"}
                        if explanations
                        else {}
                    )
                    for trait in traits
                ]
            }
        ),
    )

    def audit(*options: str) -> dict[str, Any]:
        return cli(tmp_path, "results", "provenance", *scope, *options, mode="closed")[
            "data"
        ]

    def schedule(
        report: dict[str, Any],
        *options: str,
        code: int = 0,
    ) -> dict[str, Any]:
        before, traffic = store_bytes(tmp_path), service.events()
        envelope = cli(
            tmp_path,
            "batch",
            "rubric-schedule",
            *scope,
            "--source-manifest-sha256",
            seal,
            "--bundle-id",
            report["manifest"]["bundle_id"],
            "--audit-manifest-sha256",
            bytes_digest(Path(report["manifest_path"]).read_bytes()),
            "--destination",
            str(denied if code else output),
            *options,
            mode="closed",
            code=code,
        )
        assert (store_bytes(tmp_path), service.events()) == (before, traffic)
        return envelope

    prepared = audit()
    ordinary(tmp_path, "batch", "submit", *scope)
    proof = read_create_proof(tmp_path, scope, seal)
    zero = audit()
    collect = (
        *scope,
        "--wait",
        "--publish-settled-cut",
        "--expected-create-proof-sha256",
        proof["create_proof_sha256"],
    )
    ordinary(tmp_path, "batch", "collect", *collect, "--max-result-rows", "1", code=3)
    partial = audit()
    settled = ordinary(tmp_path, "batch", "collect", *collect)["data"]["settled_cut"]
    final = audit(
        "--bundle-id",
        settled["bundle_id"],
        "--settled-audit-sha256",
        settled["audit_manifest_sha256"],
    )
    Path(spec["input"]).unlink()
    (tmp_path / "config.json").unlink()
    original = records(companion(prepared, "members.jsonl"))
    assert len(original) == 2
    keys = [entry["custom_id"] for entry in json.loads(service.body())["requests"]]
    assert keys == [entry["preparation"]["member_key"] for entry in original]
    expected = [
        {
            "item_id": item,
            "trait_id": trait,
            "task_id": stable_id("task", "rubric", item, trait),
            "request_uid": entry["preparation"]["request_uid"],
            "shard_id": entry["preparation"]["shard_id"],
            "member_key": key,
            "score_requested": True,
            "explanation_requested": explanations,
        }
        for item, key, entry in zip(("001", "002"), keys, original, strict=True)
        for trait in traits
    ]
    schedule_paths: set[Path] = set()
    cuts: tuple[tuple[dict[str, Any], set[str], tuple[str, ...]], ...] = (
        (zero, {"001", "002"}, ()),
        (partial, {"001"}, ()),
        (final, set(), ("--require-settled",)),
    )
    for report, missing, options in cuts:
        result = schedule(report, *options)
        descriptor = result["data"]
        assert (result["run_id"], result["run_status"]) == ("001", None)
        assert (descriptor["rubric_schedule_version"], descriptor["row_schema"]) == (
            1,
            "batch-rubric-task-v1",
        )
        assert (descriptor["row_count"], descriptor["requested_model"]) == (4, model)
        assert descriptor["audit"] == {
            "schema_version": 1,
            "bundle_id": report["manifest"]["bundle_id"],
            "manifest_sha256": bytes_digest(Path(report["manifest_path"]).read_bytes()),
            "cut": report["manifest"]["cut"],
        }
        path = Path(result["artifacts"]["rubric_schedule"])
        schedule_paths.add(path)
        raw = path.read_bytes()
        assert descriptor["file"]["sha256"] == bytes_digest(raw)
        assert descriptor["file"]["byte_length"] == len(raw)
        assert path.is_relative_to(output) and records(path) == expected
        by_task = {row["task_id"]: row for row in expected}
        observed = records(companion(report, "results.jsonl"))
        for row in observed:
            assert all(
                row[field] == by_task[row["task_id"]][field]
                for field in ("item_id", "trait_id", "request_uid")
            )
        assert {
            row["item_id"]
            for row in expected
            if row["task_id"]
            not in {observed_row["task_id"] for observed_row in observed}
        } == missing
        assert len(observed) == 2 * (2 - len(missing))
    assert len(schedule_paths) == 1
    schedule(prepared, code=1)
    schedule(partial, "--require-settled", code=1)
    for option, pin in (
        ("--source-manifest-sha256", "0" * 64),
        ("--bundle-id", "0" * 64),
        ("--audit-manifest-sha256", settled["audit_manifest_sha256"]),
    ):
        schedule(partial, option, pin, code=1)

    if capture == "full":
        working = tmp_path / "historical"
        copied = working / "store"
        shutil.copytree(store, copied)
        partial_manifest = Path(partial["manifest_path"])
        copied_manifest = copied / partial_manifest.relative_to(store)
        before = store_bytes(working)
        copied_schedule = export_batch_rubric_schedule(
            "001",
            store=copied,
            destination=output,
            source_manifest_sha256=seal,
            bundle_id=partial["manifest"]["bundle_id"],
            audit_manifest_sha256=bytes_digest(copied_manifest.read_bytes()),
        )
        assert copied_schedule.file.sha256 == bytes_digest(
            next(iter(schedule_paths)).read_bytes()
        )
        assert store_bytes(working) == before

        # Keep the V3 publication and pins valid while mislinking another member's results.
        forged = partial | {"manifest_path": str(copied_manifest)}
        member_rows = records(companion(partial, "members.jsonl"))
        member_rows[0]["result_ids"] = member_rows[1]["result_ids"]
        replace_companions(copied, forged, "members", member_rows)
        before = store_bytes(working)
        reopened = audit(
            "--store", str(copied), "--bundle-id", partial["manifest"]["bundle_id"]
        )
        assert reopened["manifest_path"] == str(copied_manifest)
        rejected = schedule(reopened, "--store", str(copied), code=1)
        assert rejected["error"]["category"] == "execution"
        assert store_bytes(working) == before

        def reject_inconsistent(
            bundle: dict[str, Any], replacement: Path | None = None
        ) -> None:
            # Anchor the synthetic audit and any replacement companion under their exact digests.
            run_id = bundle["run_id"]
            reference = f"batch/audits/{bundle['bundle_id']}.json"
            with Repository(copied) as repository, repository.transaction():
                artifacts = ArtifactStore(
                    repository.run_directory(run_id), create=False
                )
                if replacement is not None:
                    entry = next(
                        file
                        for file in bundle["files"]
                        if file["name"] == replacement.name
                    )
                    value = artifacts.put(
                        replacement.read_bytes(), entry["artifact"]["media_type"]
                    )
                    register(repository, run_id, value)
                    entry["artifact"] = value.model_dump(mode="json")
                identity = artifacts.put(canonical_bytes(bundle), "application/json")
                register(repository, run_id, identity)
                artifacts.reference_path(reference).unlink(missing_ok=True)
                artifacts.publish_reference(identity, reference)
            snapshot = store_bytes(working)
            named = audit("--store", str(copied), "--bundle-id", bundle["bundle_id"])
            assert (
                bytes_digest(Path(named["manifest_path"]).read_bytes())
                == identity.sha256
            )
            assert (
                schedule(named, "--store", str(copied), code=1)["error"]["category"]
                == "execution"
            )
            assert store_bytes(working) == snapshot

        # A valid, differently scored result can keep every original row identity, count and size.
        changed = records(companion(partial, "results.jsonl"))
        assert changed[0]["primary_score"] == 7
        changed[0].update(
            category_label="001", numeric_category_value=1, primary_score=1
        )
        scores = [RubricResult.model_validate(row) for row in changed]
        for name, write_view in (
            ("results.jsonl", write_results_jsonl),
            ("results.csv", export_results_csv),
            ("results_r.csv", export_rubric_r_csv),
        ):
            replacement = working / name
            assert write_view(replacement, scores) == len(scores)
            assert replacement.stat().st_size == companion(partial, name).stat().st_size
            reject_inconsistent(copy.deepcopy(partial["manifest"]), replacement)

        # Both watermarks are authentic, and the donor controls match the fact watermark.
        for event_report, fact_report in ((partial, zero), (zero, partial)):
            mixed = copy.deepcopy(event_report["manifest"])
            fact_bundle = fact_report["manifest"]
            mixed["cut"]["fact_high_water_mark"] = fact_bundle["cut"][
                "fact_high_water_mark"
            ]
            controls = {
                f["name"]: f
                for f in fact_bundle["files"]
                if f["name"].startswith("controls.")
            }
            mixed["files"] = [controls.get(f["name"], f) for f in mixed["files"]]
            mixed["bundle_id"] = semantic_digest(
                "native-batch-audit-v1", [mixed["run_id"], mixed["cut"]]
            )
            reject_inconsistent(mixed)
    assert list(denied.iterdir()) == []


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(
            (
                SONNET,
                True,
                "explanations_first",
                8192,
                {"effort": "high", "mode": "adaptive"},
            ),
            id="sonnet-grouped",
        ),
        pytest.param((SONNET, False, None, 2048, None), id="sonnet-independent"),
        pytest.param((HAIKU, True, None, 4096, None), id="haiku-grouped-scores"),
        pytest.param(
            (HAIKU, True, "together", 8192, {"mode": "adaptive"}),
            id="haiku-grouped-together",
        ),
        pytest.param(
            (
                HAIKU,
                True,
                "explanations_first",
                8192,
                {"effort": "max", "mode": "adaptive"},
            ),
            id="haiku-grouped-explanations-first",
        ),
        pytest.param(
            (HAIKU, False, None, 2048, {"effort": "medium"}),
            id="haiku-independent-explicit-default",
        ),
        pytest.param(
            (HAIKU, False, "scores_first", 4096, {"effort": "low", "mode": "adaptive"}),
            id="haiku-independent-scores-first",
        ),
    ],
)
def direct_lifecycle(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> DirectRun:
    model, grouped, layout, cap, requested_reasoning = request.param
    reasoning: dict[str, str] = requested_reasoning or {}
    root = tmp_path_factory.mktemp("direct")
    if grouped or layout is not None:
        condition = (
            "all_12_score_only"
            if layout is None
            else "all_12_score_explanation"
            if grouped
            else "one_trait_score_explanation"
        )
        spec = direct_config(root, model, layout or "together", condition)
        if not grouped:
            spec["rubric"]["traits"] = [
                trait
                for trait in spec["rubric"]["traits"]
                if trait["trait_id"] == TRAIT
            ]
    else:
        spec = independent_spec(model)
    spec["generation"]["max_output_tokens"] = cap
    if reasoning:
        spec["generation"]["reasoning"] = reasoning
    traits = [trait["trait_id"] for trait in spec["rubric"]["traits"]]
    if grouped:
        for exemplar, label in zip(spec["exemplars"], ("2", "0"), strict=True):
            exemplar["scores"] = dict.fromkeys(traits, label)
    service, scope, manifest = prepare_case(root, spec)
    scores = [{"trait_id": trait, "category_label": "2"} for trait in traits]
    explanations = [
        {"trait_id": trait, "text": f"Synthetic explanation for {trait}."}
        for trait in traits
    ]
    assessment: dict[str, object] = {"scores": scores}
    if layout == "explanations_first":
        assessment = {"explanations": explanations, "scores": scores}
    elif layout == "scores_first":
        assessment["explanations"] = explanations
    elif layout == "together":
        for score, explanation in zip(scores, explanations, strict=True):
            score["explanation"] = explanation["text"]
    service.set("message_override", json.dumps(assessment))
    original_manifest = manifest.read_bytes()
    seal = hashlib.sha256(original_manifest).hexdigest()
    original = cli(root, "results", "provenance", *scope, mode="closed")["data"]
    (prepared_member,) = records(companion(original, "members.jsonl"))
    assert prepared_member["evidence"] is None
    (prepared_job,) = records(companion(original, "jobs.jsonl"))

    ordinary(
        root, "batch", "submit", *scope, fault="after_batch_operation_receipt", code=77
    )
    run = manifest.parent
    (receipt_path,) = (run / "batch/operations").glob("*.json")
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    assert (
        cli(root, "batch", "status", *scope, mode="closed")["data"]["batch"][
            "accepted_jobs"
        ]
        == 0
    )
    assert service.events() == [("POST", BATCH)]
    proof = read_create_proof(root, scope, seal)
    assert proof["state"] == "accepted"
    assert proof["acceptance"] == {
        "schema_version": 1,
        "run_id": "001",
        "source_manifest_sha256": seal,
        "shard_id": prepared_job["preparation"]["shard_id"],
        "submission_id": receipt["instance_id"],
        "create_receipt": receipt,
    }
    expected = ("--expected-create-proof-sha256", proof["create_proof_sha256"])
    assert read_create_proof(root, scope, seal, *expected) == proof
    if grouped:
        assert_collection_session_mismatch(
            root,
            scope,
            "collect",
            proof["create_proof_sha256"],
            "drift_unprojected_receipt",
        )
        status = cli(root, "batch", "status", *scope, mode="closed")["data"]
        assert status["batch"]["accepted_jobs"] == 0
        assert read_create_proof(root, scope, seal, *expected) == proof
        assert service.events() == [("POST", BATCH)]
    body = service.body()
    assert (
        hashlib.sha256(body).hexdigest()
        == prepared_job["preparation"]["input"]["sha256"]
    )
    (member,) = json.loads(body)["requests"]
    assert member["custom_id"] == prepared_member["preparation"]["member_key"]
    params = member["params"]
    assert params["model"] == model and params["service_tier"] == "standard_only"
    assert params["max_tokens"] == cap
    assert params["output_config"].get("effort") == reasoning.get("effort")
    if "effort" not in reasoning:
        assert "effort" not in params["output_config"]
    if "mode" in reasoning:
        assert params["thinking"] == {"type": "adaptive"}
    else:
        assert "thinking" not in params
    assert {"temperature", "top_p", "cache_control"}.isdisjoint(params)
    schema = params["output_config"]["format"]["schema"]
    prompt = params["messages"][0]["content"]
    keys = list(assessment)
    assert list(schema["properties"]) == schema["required"] == keys
    if len(keys) == 2:
        first, last = keys
        assert f'Include "{first}" before "{last}".' in prompt
    assert len(traits) == (12 if grouped else 1)
    items = schema["properties"]["scores"]["items"]
    members = items.get("anyOf", [items])
    assert [part["properties"]["trait_id"]["enum"][0] for part in members] == traits
    for part in members:
        assert part["properties"]["category_label"]["enum"] == ["0", "1", "2"]
        fields = ["trait_id", "category_label"]
        if layout == "together":
            fields.append("explanation")
        assert list(part["properties"]) == part["required"] == fields
    if spec["exemplars"]:
        assert all(exemplar["text"] in prompt for exemplar in spec["exemplars"])
        assert prompt.index(spec["exemplars"][0]["text"]) < prompt.index(
            spec["exemplars"][1]["text"]
        )
        for exemplar in spec["exemplars"]:
            scores = json.dumps(exemplar["scores"], ensure_ascii=False, sort_keys=True)
            assert f"Scores: {scores}" in prompt
        assert "It introduces the topic." in prompt

    output_tokens = cap - 1 if model == HAIKU and reasoning else 3
    if model == HAIKU and reasoning:
        (result,) = service.result_rows(1, [member], False)
        message = result["result"]["message"]
        message["usage"]["output_tokens"] = output_tokens
        message["content"].insert(
            0, {"type": "thinking", "thinking": "private-thought-witness"}
        )
        service.set("wire_overrides", {"0": json.dumps(result)})

    if not grouped:
        recovered = cli(root, "batch", "submit", *scope, mode="closed")["data"]
        assert recovered["create_receipt"] == receipt
    cli(root, "batch", "status", *scope, "--refresh", mode="ordinary-replaced", code=2)
    assert service.events() == [("POST", BATCH)]
    progress: list[BatchProgressEventV1] = []
    partial = ordinary(
        root,
        "batch",
        "collect",
        *scope,
        *expected,
        "--wait",
        "--max-result-rows",
        "1",
        "--progress-jsonl",
        progress=progress,
        code=3,
    )
    assert partial["data"]["batch"]["accepted_jobs"] == 1
    assert partial["data"]["create_proof_sha256"] == proof["create_proof_sha256"]
    assert read_create_proof(root, scope, seal, *expected) == proof
    assert progress[0].stage == "started" and progress[-1].stage == "partial"
    partial_audit = cli(root, "results", "provenance", *scope, mode="closed")["data"]
    settled = ordinary(root, "batch", "resume", *scope, *expected)
    assert settled["run_status"] == "completed"
    assert settled["data"]["create_proof_sha256"] == proof["create_proof_sha256"]
    assert read_create_proof(root, scope, seal, *expected) == proof
    assert (
        receipt_path.read_bytes() == receipt_bytes
        and manifest.read_bytes() == original_manifest
    )
    job = f"{BATCH}/{receipt['remote_id']}"
    assert [path for method, path in service.events() if method == "POST"] == [BATCH]
    reads = [path for method, path in service.events() if method == "GET"]
    assert set(reads) == {job, job + "/results"} and reads.count(job + "/results") == 2
    final = cli(root, "results", "provenance", *scope, mode="closed")["data"]
    before = store_bytes(root)
    for cut in (partial_audit, final):
        named = cli(
            root,
            "results",
            "provenance",
            *scope,
            "--bundle-id",
            cut["manifest"]["bundle_id"],
            mode="closed",
            fault="forbid_ordinary_auth",
        )["data"]
        assert named == cut and store_bytes(root) == before
    (root / "create-proof.json").write_text(
        json.dumps({"proof": proof, "partial": partial, "settled": settled}),
        encoding="utf-8",
    )
    return root, final, receipt, traits, spec, output_tokens


def test_ordinary_direct_keeps_original_member_and_usage(
    direct_lifecycle: DirectRun,
    archived_previews: tuple[dict[str, Any], list[dict[str, Any]]],
) -> None:
    root, report, receipt, traits, spec, output_tokens = direct_lifecycle
    (operation,) = records(companion(report, "operations.jsonl"))
    (member,) = records(companion(report, "members.jsonl"))
    results = records(companion(report, "results.jsonl"))
    assert operation["intent"]["sequence"] == 1 and operation["receipt"] == receipt
    assert sorted(row["trait_id"] for row in results) == sorted(traits)
    assert {row["attempt_id"] for row in results} == {
        member["preparation"]["attempt_id"]
    }
    assert all(
        row["item_id"] == ITEM and row["category_label"] == "2" for row in results
    )
    usage = member["evidence"]["usage"]
    model = spec["model"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (
        7,
        output_tokens,
        None,
    )
    assert usage.get("reasoning_tokens") is None and usage["reported_model"] == model
    assert b"key_mac" not in companion(report, "controls.jsonl").read_bytes()
    for raw in store_bytes(root).values():
        assert KEY not in raw and hashlib.sha256(KEY).hexdigest().encode() not in raw
        assert b"private-thought-witness" not in raw
    if model == SONNET and len(traits) == 1:
        (archived,) = [
            row["files"]["00.payload.json"]
            for row in archived_previews[1]
            if (row["model"], row["scenario"], row["tier"])
            == (SONNET, "independent_scores", "standard_only")
            and f"Trait ID: `{TRAIT}`" in row["files"]["00.prompt.txt"]
        ]
        key = json.dumps(member["preparation"]["member_key"]).encode()
        assert Service(root / "service.sqlite").body() == (
            b'{"requests":[{"custom_id":'
            + key
            + b',"params":'
            + archived.encode()
            + b"}]}"
        )


@pytest.mark.r_interop
def test_ordinary_direct_exports_in_r(
    direct_lifecycle: DirectRun,
) -> None:
    root, report, receipt, traits, spec, output_tokens = direct_lifecycle
    model = spec["model"]
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Required local Rscript is unavailable"
    process = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(ROOT / "tests/fixtures/anthropic_sonnet_batch.R"),
            report["manifest_path"],
            receipt["remote_id"],
            ITEM,
            model,
            spec["capture"],
            str(spec["execution"]["explanations"]).lower(),
            str(output_tokens),
            *traits,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr


@pytest.mark.parametrize("scope_kind", ["text", "over_cap_comparative", "other_model"])
def test_ordinary_sonnet_rejects_unsupported_scope_before_dispatch(
    tmp_path: Path, scope_kind: str
) -> None:
    if scope_kind == "over_cap_comparative":
        spec = study_spec(SONNET)
        spec["generation"]["max_output_tokens"] = 2049
    else:
        spec = independent_spec()
        spec["prompt"].update(structured_output="text", native_mechanism=None)
    if scope_kind == "other_model":
        spec["model"] = "claude-sonnet-4-6"
    service, scope, manifest = prepare_case(tmp_path, spec)
    before = store_bytes(tmp_path)
    for args in (("submit", *scope), ("collect", *scope, "--wait")):
        error = cli(tmp_path, "batch", *args, mode="closed", code=2)["error"]
        assert error["category"] == "unsupported_capability"
    if scope_kind == "over_cap_comparative":
        error = cli(
            tmp_path,
            "batch",
            "create-proof",
            *scope,
            "--manifest-sha256",
            hashlib.sha256(manifest.read_bytes()).hexdigest(),
            mode="closed",
            fault="forbid_ordinary_auth",
            code=2,
        )["error"]
        assert error["category"] == "unsupported_capability"
    assert service.events() == [] and store_bytes(tmp_path) == before


@pytest.mark.parametrize("cap", [None, 8193])
def test_ordinary_haiku_requires_bounded_explicit_cap(
    tmp_path: Path, cap: int | None
) -> None:
    spec = direct_config(tmp_path, HAIKU, "scores_first")
    generation: dict[str, Any] = {"reasoning": {"effort": "medium"}}
    if cap is not None:
        generation["max_output_tokens"] = cap
    spec["generation"] = generation
    service, scope, _ = prepare_case(tmp_path, spec)
    before = store_bytes(tmp_path)
    for args in (("submit", *scope), ("collect", *scope, "--wait")):
        error = cli(
            tmp_path,
            "batch",
            *args,
            mode="closed",
            fault="forbid_ordinary_auth",
            code=2,
        )["error"]
        assert error["category"] == "unsupported_capability"
    assert service.events() == [] and store_bytes(tmp_path) == before


@pytest.mark.parametrize("model", [SONNET, HAIKU])
def test_ordinary_direct_lost_ack_remains_unresolved(
    tmp_path: Path, model: str
) -> None:
    spec = independent_spec(model)
    if model == HAIKU:
        spec["generation"]["reasoning"] = {"effort": "medium"}
    service, scope, manifest = prepare_case(tmp_path, spec)
    lost = ordinary(tmp_path, "batch", "submit", *scope, fault="lost_ack", code=3)
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    proof = read_create_proof(tmp_path, scope, seal)
    assert proof["state"] == "unresolved"
    assert proof["acceptance"] is None and proof["create_proof_sha256"] is None
    cli(
        tmp_path,
        "batch",
        "collect",
        *scope,
        "--expected-create-proof-sha256",
        "0" * 64,
        mode="ordinary",
        fault="forbid_ordinary_auth",
        code=2,
    )
    for response in (
        lost,
        cli(tmp_path, "batch", "submit", *scope, mode="closed", code=3),
        cli(tmp_path, "batch", "resume", *scope, mode="closed", code=3),
        cli(tmp_path, "batch", "collect", *scope, "--wait", mode="closed", code=3),
    ):
        data = response["data"]
        assert data.get("create_receipt") is None
        assert data["batch"]["accepted_jobs"] == 0
        assert data["batch"]["unresolved_operations"] == 1
    assert service.events() == [("POST", BATCH)]
    assert not list((manifest.parent / "batch/operations").glob("*.json"))


def test_ordinary_sonnet_rejects_divergent_saved_proofs(tmp_path: Path) -> None:
    service, scope, manifest = prepare_case(tmp_path, independent_spec())
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    submitted = ordinary(tmp_path, "batch", "submit", *scope)["data"]
    assert submitted["batch"]["accepted_jobs"] == 1
    accepted = read_create_proof(tmp_path, scope, seal)["acceptance"]
    assert accepted["create_receipt"] == submitted["create_receipt"]
    assert read_create_proof(tmp_path, scope, "0" * 64)["state"] == "mismatch"
    before = store_bytes(tmp_path)
    for variant in ("timestamp", "shard", "submission_and_remote"):
        changed = copy.deepcopy(accepted)
        if variant == "timestamp":
            changed["create_receipt"]["expires_at"] = "2030-01-03T00:00:00Z"
        elif variant == "shard":
            changed["shard_id"] = "2" * 64
        else:
            changed["submission_id"] = changed["create_receipt"]["instance_id"] = (
                "3" * 64
            )
            changed["create_receipt"]["remote_id"] = "msgbatch_2"
        digest = semantic_digest("anthropic-batch-create-proof-v1", changed)
        expected = ("--expected-create-proof-sha256", digest)
        mismatch = read_create_proof(tmp_path, scope, seal, *expected)
        assert mismatch["state"] == "mismatch" and mismatch["acceptance"] is None
        error = ordinary(
            tmp_path,
            "batch",
            "collect",
            *scope,
            *expected,
            fault="forbid_ordinary_auth",
            code=2,
        )["error"]
        assert (
            error["category"] == "validation"
            and "proof does not match" in error["message"]
        )
        assert service.events() == [("POST", BATCH)] and store_bytes(tmp_path) == before

    # A change visible only in the collection session also stops before auth.
    proof = read_create_proof(tmp_path, scope, seal)
    for action in ("collect", "resume"):
        assert_collection_session_mismatch(
            tmp_path,
            scope,
            action,
            proof["create_proof_sha256"],
            "drift_create_proof_job",
        )
    assert service.events() == [("POST", BATCH)]
    assert read_create_proof(tmp_path, scope, seal) == proof


@pytest.mark.parametrize("model", [SONNET, HAIKU])
def test_ordinary_uncommitted_create_binding_remains_unresolved(
    tmp_path: Path, model: str
) -> None:
    service, scope, manifest = prepare_case(
        tmp_path, independent_spec() | {"model": model}
    )
    ordinary(
        tmp_path,
        "batch",
        "submit",
        *scope,
        fault="before_ordinary_create_binding_commit",
        code=77,
    )
    batch = manifest.parent / "batch"
    (binding,) = batch.glob("anthropic-ordinary-*-create.json")
    binding_bytes = binding.read_bytes()
    proof = json.loads(binding_bytes)
    assert not list((batch / "operations").glob("*.json"))
    assert service.events() == [("POST", BATCH)]
    seal = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert read_create_proof(tmp_path, scope, seal)["state"] == "unresolved"
    with ReadOnlyRepository(tmp_path / "store") as repository:
        for digest in (
            hashlib.sha256(binding_bytes).hexdigest(),
            proof["receipt_sha256"],
        ):
            with pytest.raises(NotFoundError):
                repository.get_artifact("001", digest)

    for command in (("submit",), ("status", "--refresh"), ("collect",), ("resume",)):
        data = cli(tmp_path, "batch", *command, *scope, mode="closed", code=3)["data"]
        assert data.get("create_receipt") is None
        assert data["batch"]["accepted_jobs"] == 0
        assert data["batch"]["unresolved_operations"] == 1
    assert binding.read_bytes() == binding_bytes
    assert not list((batch / "operations").glob("*.json"))
    assert service.events() == [("POST", BATCH)]


@pytest.mark.parametrize("model", [SONNET, HAIKU])
@pytest.mark.parametrize("fault", ["wrong_model", "shared_message"])
def test_ordinary_direct_refuses_unattributable_member(
    tmp_path: Path, fault: str, model: str
) -> None:
    input_path = tmp_path / "responses.csv"
    input_path.write_text(
        "item_id,text\n001,First response.\n002,Second response.\n", encoding="utf-8"
    )
    spec = independent_spec(model)
    spec["input"]["path"] = str(input_path)
    service, scope, _ = prepare_case(tmp_path, spec)
    service.set(
        "message_override",
        json.dumps({"scores": [{"trait_id": TRAIT, "category_label": "2"}]}),
    )
    receipt = ordinary(tmp_path, "batch", "submit", *scope)["data"]["create_receipt"]
    requests = json.loads(service.body())["requests"]
    first, last = service.result_rows(1, requests, False)
    if fault == "wrong_model":
        last["result"]["message"]["model"] = HAIKU if model == SONNET else SONNET
    else:
        last["result"]["message"]["id"] = first["result"]["message"]["id"]
    service.set("last_wire_row", json.dumps(last))
    ordinary(
        tmp_path, "batch", "collect", *scope, "--wait", "--max-result-rows", "1", code=3
    )
    ordinary(tmp_path, "batch", "resume", *scope, code=1)
    final = cli(tmp_path, "results", "provenance", *scope, mode="closed")["data"]
    (row,) = records(companion(final, "results.jsonl"))
    assert row["item_id"] == "002" and row["status"] == "complete"
    members = records(companion(final, "members.jsonl"))
    accepted = [m for m in members if m["evidence"] is not None]
    assert len(members) == 2 and len(accepted) == 1
    assert accepted[0]["preparation"]["member_key"] == first["custom_id"]
    assert (
        accepted[0]["evidence"]["identity"]["submission_id"] == receipt["instance_id"]
    )
    assert [p for m, p in service.events() if m == "POST"] == [BATCH]
