"""Prove the ordinary direct Anthropic byte envelope against a synthetic stream."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_anthropic_batch import records as facts
from test_anthropic_ordinary_comparative_batch import comparative_case
from test_anthropic_ordinary_haiku_batch import ordinary
from test_anthropic_ordinary_sonnet_batch import prepare_case
from test_anthropic_study_batch_cli import BATCH, HAIKU, SONNET, cli, read_create_proof
from test_anthropic_study_batch_cli import pytestmark as pytestmark
from test_openai_responses_batch_study import companion, records

from judgmentllm import BatchProgressEventV1, plan_batch_jobs
from judgmentllm.anthropic_batch_transport import batch_capabilities
from judgmentllm.output_contracts import (
    RubricOutputContract,
    validate_rubric_contract_output,
)
from judgmentllm.preparation import open_prepared_run
from judgmentllm.preparation.batch import iter_verified_batch_shards, reconstruct
from judgmentllm.preparation.manifest import ExecutableRunManifestV14
from judgmentllm.providers.anthropic_batch import AnthropicBatchAdapter
from scripts.anthropic_batch_fixture import Service, write_case

SOURCE_BYTES = 8_388_608
RECORD_BYTES = 65_536
OUTPUT_CAP = 8192
OUTPUT_TOKENS = 7800
SOURCE_CURSORS = "kind='cursor' AND json_extract(record_json,'$.position') IS NOT NULL"
TOPICS = (
    (
        "upstream baseline",
        "the spring could already have been unusually clear",
        "take paired readings above and below each planting site",
    ),
    (
        "storm timing",
        "the samples may miss the peak runoff period",
        "sample on the rising and falling sides of several storms",
    ),
    (
        "seasonality",
        "summer readings cannot identify a winter effect",
        "repeat the same measurements after the first winter rains",
    ),
    (
        "site selection",
        "volunteer sites might have better access and maintenance",
        "select comparison sites using the same eligibility rule",
    ),
    (
        "instrument agreement",
        "two meters could disagree at low concentrations",
        "compare both meters against the same reference sample",
    ),
    (
        "observer effects",
        "knowledge of the planting could affect the recorded reading",
        "record the site condition separately from the sample label",
    ),
    (
        "missing records",
        "lost observations could cluster in periods of flooding",
        "publish the sampling calendar alongside the successful readings",
    ),
    (
        "soil differences",
        "one bank may absorb rain faster even without vegetation",
        "record soil class and compare banks within each class",
    ),
    (
        "plant survival",
        "some of the planted cover may have died before sampling",
        "record live cover at the same locations as the water measurements",
    ),
    (
        "maintenance",
        "a separate cleanup may have removed sediment from some reaches",
        "log other work activities before interpreting the difference",
    ),
    (
        "measurement units",
        "a change in scale could make equal readings look different",
        "preserve original units and show the conversion used",
    ),
    (
        "small sample",
        "one large change could dominate the group average",
        "show the individual site changes and their spread",
    ),
    (
        "downstream use",
        "clearer water alone does not establish drinking-water safety",
        "keep clarity and the independent safety indicators separate",
    ),
    (
        "decision threshold",
        "the observed change might be too small to affect management",
        "specify a decision threshold before observing the results",
    ),
)


def explanation(item: str, trait: str) -> str:
    paragraphs: list[str] = []
    for label, objection, remedy in TOPICS:
        if trait == "01":
            paragraph = (
                f"For response {item}, the {label} question tests the evidence behind the stated change. "
                f"The answer offers a directional observation, although {objection}. "
                f"A concrete follow-up would be to {remedy}. This would link the evidence "
                "to a comparison the reader could audit, including places or dates that did not fit the "
                "initial pattern. The existing observation still earns credit because it states what "
                "changed and in which direction. The missing comparison makes it hard to distinguish "
                "ordinary variation from a result of the intervention. A stronger explanation would "
                "state which evidence would count against the claim as clearly as it states what would support it."
            )
        else:
            paragraph = (
                f"The recommendation in response {item} is conditional when considered against {label}. "
                f"The suggested planting program may be reasonable, but {objection}. "
                f"Before treating the inference as established, the next team could {remedy}. "
                "That action has a practical decision use: it lets the team decide whether to continue "
                "a small trial, revise the sampling plan, or withhold a broader recommendation. "
                "The answer deserves credit for linking the intervention to a relevant downstream "
                "observation. It would deserve a stronger score if it distinguished a trial worth "
                "conducting from a conclusion that could justify permanent implementation."
            )
        paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)


def prepare_grouped(root: Path, count: int) -> tuple[Service, tuple[str, ...], Path]:
    spec = json.loads(write_case(root, capture="full", count=count).read_bytes())
    template = root / "prompt.txt"
    template.write_text(
        "Score both traits.\n{{ rubric }}\n{{ response }}\n{{ output_instructions }}\n",
        encoding="utf-8",
    )
    spec.update(
        model=SONNET,
        generation={"max_output_tokens": OUTPUT_CAP},
        prompt={
            "file": str(template),
            "structured_output": "native",
            "native_mechanism": "anthropic.messages.output_config.format",
        },
    )
    spec["execution"]["explanations"] = True
    evidence, decision = spec["rubric"]["traits"]
    evidence.update(
        name="Evidence", description="Assess support for the stated change."
    )
    decision.update(
        name="Decision", description="Assess how well the conclusion supports action."
    )
    (root / "responses.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "item_id": f"{position:03}",
                    "text": "After bank planting, water looked clearer downstream. I recommend a trial at nearby sites.",
                },
                separators=(",", ":"),
            )
            + "\n"
            for position in range(1, count + 1)
        ),
        encoding="utf-8",
    )
    return prepare_case(root, spec)


def submit_and_pin(
    root: Path,
    scope: tuple[str, ...],
    manifest: Path,
) -> tuple[dict[str, Any], dict[str, Any], tuple[str, str]]:
    receipt = ordinary(root, "batch", "submit", *scope)["data"]["create_receipt"]
    proof = read_create_proof(
        root, scope, hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    assert (
        proof["state"] == "accepted"
        and proof["acceptance"]["create_receipt"] == receipt
    )
    return (
        receipt,
        proof,
        ("--expected-create-proof-sha256", proof["create_proof_sha256"]),
    )


def test_ordinary_direct_collects_above_previous_source_ceiling(tmp_path: Path) -> None:
    count = 50
    service, scope, manifest_path = prepare_grouped(tmp_path, count)
    store = tmp_path / "store"
    plan = plan_batch_jobs("001", store=store)
    limits = plan.route_limits
    assert limits is not None
    assert (limits.input.max_requests, limits.input.max_input_bytes) == (128, 100_000)
    assert (limits.max_result_record_bytes, limits.max_result_source_bytes) == (
        RECORD_BYTES,
        SOURCE_BYTES,
    )
    contracts: dict[str, tuple[str, RubricOutputContract]] = {}
    with open_prepared_run(
        "001", store=store, capability_resolver=batch_capabilities
    ) as prepared:
        manifest = prepared.manifest
        assert isinstance(manifest, ExecutableRunManifestV14)
        ((shard, members),) = iter_verified_batch_shards(prepared.repository, manifest)
        assert len(members) == count and shard.input.byte_length == 89_364
        adapter = AnthropicBatchAdapter(manifest.batch_context)
        for member in members:
            dependency, wire = reconstruct(prepared, adapter, member)
            contract = wire.output_commitment.contract
            assert isinstance(contract, RubricOutputContract) and contract.explanations
            assert dependency.request.response is not None
            contracts[member.member_key] = (
                dependency.request.response.item_id,
                contract,
            )

    receipt, proof, pin = submit_and_pin(tmp_path, scope, manifest_path)
    body = service.body()
    assert len(body) == shard.input.byte_length
    assert hashlib.sha256(body).hexdigest() == shard.input.sha256
    requests = json.loads(body)["requests"]
    assert len(requests) == count
    assert all(request["params"]["max_tokens"] == OUTPUT_CAP for request in requests)
    assert 0 < OUTPUT_TOKENS <= OUTPUT_CAP
    wire_rows: dict[str, str] = {}
    expected: dict[str, tuple[str, dict[str, str]]] = {}
    for position, row in enumerate(service.result_rows(1, requests, False)):
        key = row["custom_id"]
        item, contract = contracts[key]
        explanations = {
            trait.trait_id: explanation(item, trait.trait_id)
            for trait in contract.traits
        }
        assessment = json.dumps(
            {
                "scores": [
                    {"trait_id": trait, "category_label": "middle", "explanation": text}
                    for trait, text in explanations.items()
                ]
            },
            separators=(",", ":"),
        )
        validate_rubric_contract_output(assessment, contract)
        message = row["result"]["message"]
        message["content"][0]["text"] = assessment
        message["usage"]["output_tokens"] = OUTPUT_TOKENS
        wire_rows[str(position)] = json.dumps(row, separators=(",", ":"))
        expected[key] = (item, explanations)
    frames = [len(row.encode()) + 1 for row in wire_rows.values()]
    assert max(frames) <= RECORD_BYTES
    assert 1_048_576 < sum(frames) == 1_070_140 <= SOURCE_BYTES
    service.set("wire_overrides", wire_rows)
    service.set("track_result_reads", True)

    progress: list[BatchProgressEventV1] = []
    partial = ordinary(
        tmp_path,
        "batch",
        "collect",
        *scope,
        *pin,
        "--max-result-rows",
        "2",
        "--progress-jsonl",
        progress=progress,
        code=3,
    )["data"]
    assert partial["create_proof_sha256"] == pin[1]
    assert partial["batch"]["missing_members"] == count - 2
    assert [event.stage for event in progress] == ["started", "partial"]
    cursor = facts(tmp_path, SOURCE_CURSORS)[-1]
    assert cursor["position"] == 2 and not cursor.get("exhausted", False)
    checkpoint = cli(tmp_path, "results", "provenance", *scope, mode="closed")["data"]
    saved_results = companion(checkpoint, "results.jsonl")
    saved_members = companion(checkpoint, "members.jsonl")
    checkpoint_bytes = (saved_results.read_bytes(), saved_members.read_bytes())
    assert len(records(saved_results)) == 4

    settled = ordinary(tmp_path, "batch", "resume", *scope, *pin)
    assert settled["run_status"] == "completed"
    assert settled["data"]["create_proof_sha256"] == pin[1]
    assert settled["data"]["batch"]["missing_members"] == 0
    assert settled["data"]["collection"]["codes"] == []
    final_cursor = facts(tmp_path, SOURCE_CURSORS)[-1]
    assert final_cursor["position"] == count and final_cursor["exhausted"]
    assert final_cursor["source_id"] == cursor["source_id"]
    assert final_cursor["submission_id"] == receipt["instance_id"]
    report = cli(tmp_path, "results", "provenance", *scope, mode="closed")["data"]
    (operation,) = records(companion(report, "operations.jsonl"))
    assert operation["receipt"] == receipt and operation["intent"]["sequence"] == 1
    result_rows = records(companion(report, "results.jsonl"))
    assert len(result_rows) == 2 * count
    by_attempt: dict[str, list[dict[str, Any]]] = {}
    for row in result_rows:
        assert row["status"] == "complete" and row["numeric_category_value"] == 2
        by_attempt.setdefault(row["attempt_id"], []).append(row)
    observed: set[str] = set()
    members = records(companion(report, "members.jsonl"))
    assert {
        member["preparation"]["member_key"] for member in members
    } == expected.keys()
    for member in members:
        item, explanations = expected[member["preparation"]["member_key"]]
        usage = member["evidence"]["usage"]
        assert usage["submission_id"] == receipt["instance_id"]
        assert (
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        ) == (7, OUTPUT_TOKENS, None)
        observed.add(usage["observation_id"])
        results = by_attempt[usage["attempt_id"]]
        assert {row["item_id"] for row in results} == {item}
        assert {row["trait_id"]: row["explanation"] for row in results} == explanations
    assert len(members) == len(observed) == len(by_attempt) == count
    with closing(sqlite3.connect(store / "registry.sqlite3")) as registry:
        assert registry.execute("SELECT count(*) FROM observations").fetchone() == (
            count,
        )

    reopened = cli(
        tmp_path,
        "results",
        "provenance",
        *scope,
        "--bundle-id",
        checkpoint["manifest"]["bundle_id"],
        mode="closed",
    )["data"]
    assert reopened == checkpoint
    assert (saved_results.read_bytes(), saved_members.read_bytes()) == checkpoint_bytes
    assert all(row in result_rows for row in records(saved_results))
    assert all(
        row in members for row in records(saved_members) if row["evidence"] is not None
    )
    traffic = service.events()
    assert traffic.count(("POST", BATCH)) == 1
    assert traffic.count(("READ", "/results")) == 2
    ordinary(tmp_path, "batch", "resume", *scope, *pin)
    assert service.events() == traffic
    assert (
        read_create_proof(tmp_path, scope, proof["source_manifest_sha256"], *pin)
        == proof
    )


def test_ordinary_direct_rejects_oversize_source_before_body(tmp_path: Path) -> None:
    service, scope, manifest = prepare_grouped(tmp_path, 2)
    receipt, proof, pin = submit_and_pin(tmp_path, scope, manifest)
    service.set("track_result_reads", True)
    service.set("declared_length", SOURCE_BYTES + 1)
    result = ordinary(tmp_path, "batch", "collect", *scope, *pin, code=1)["data"]
    assert result["create_proof_sha256"] == pin[1]
    assert result["collection"]["codes"] == ["source_limit"]
    assert result["batch"]["missing_members"] == 2
    admissions = facts(tmp_path, "entity_id LIKE 'anthropic-admission:%'")
    assert [row["code"] for row in admissions] == ["admitted", "source_limit"]
    assert admissions[-1]["frontier"] == 0
    (completion,) = [
        row
        for row in facts(tmp_path)
        if row["stage"] == "results_content" and row["phase"] == "completion"
    ]
    assert completion["interruption"] == "body_limit"
    assert completion["submission_id"] == receipt["instance_id"]
    traffic = service.events()
    assert traffic.count(("POST", BATCH)) == 1
    assert ("GET", f"{BATCH}/{receipt['remote_id']}/results") in traffic
    assert ("READ", "/results") not in traffic
    service.set("declared_length", None)
    resumed = ordinary(tmp_path, "batch", "resume", *scope, *pin, code=1)["data"]
    assert resumed["collection"] == result["collection"]
    assert service.events() == traffic
    assert (
        read_create_proof(tmp_path, scope, proof["source_manifest_sha256"], *pin)
        == proof
    )


@pytest.mark.parametrize("case", ["direct", "comparative", "unterminated"])
def test_ordinary_collection_bounds_one_oversized_record(
    tmp_path: Path, case: str
) -> None:
    if case == "direct":
        service, scope, manifest = prepare_grouped(tmp_path, 3)
    else:
        service, scope, manifest, _ = comparative_case(tmp_path, HAIKU)
    receipt, proof, pin = submit_and_pin(tmp_path, scope, manifest)
    requests = json.loads(service.body())["requests"]
    wire_rows = service.result_rows(1, requests, False)
    expected_explanations: dict[tuple[str, str], str] = {}
    if case == "direct":
        for item, row in zip(("003", "002", "001"), wire_rows, strict=True):
            explanations = {trait: explanation(item, trait) for trait in ("01", "02")}
            expected_explanations.update(
                {(item, trait): value for trait, value in explanations.items()}
            )
            message = row["result"]["message"]
            message["content"][0]["text"] = json.dumps(
                {
                    "scores": [
                        {
                            "trait_id": trait,
                            "category_label": "middle",
                            "explanation": value,
                        }
                        for trait, value in explanations.items()
                    ]
                }
            )
            message["usage"]["output_tokens"] = OUTPUT_TOKENS
    over_index = 2 if case == "unterminated" else 1
    marker = "msg_oversized_private_result_canary"
    wire_rows[over_index]["result"]["message"]["id"] = marker
    encoded = [json.dumps(row, separators=(",", ":")) for row in wire_rows]
    record_limit = 24 * 1024 if case == "direct" else 1024
    assert max(len(row.encode()) for row in encoded) < record_limit
    sizes = [record_limit] * len(encoded)
    # Direct discards across multiple reads. Comparative is one byte over the
    # framed limit. The unterminated case exceeds the limit before EOF.
    sizes[over_index] = {
        "direct": record_limit * 2 + 7,
        "comparative": record_limit + 1,
        "unterminated": record_limit + 2,
    }[case]
    service.set("reduced_result_record_limit", record_limit)
    service.set("frame_size", sizes)
    service.set("wire_overrides", dict(enumerate(encoded)))
    service.set("track_result_reads", True)
    fragment_bytes = 4093
    service.set("fragment_bytes", fragment_bytes)
    service.set("cut_final_newline", case == "unterminated")
    trace = "trace_result_budget" if case == "direct" else ""

    ordinary(
        tmp_path, "batch", "collect", *scope, *pin, fault="after_batch_cursor", code=77
    )
    (cursor,) = facts(tmp_path, SOURCE_CURSORS)
    assert cursor["position"] == 1 and not cursor.get("exhausted", False)
    assert cursor["submission_id"] == receipt["instance_id"]
    if case != "unterminated":
        partial = ordinary(
            tmp_path,
            "batch",
            "resume",
            *scope,
            *pin,
            "--max-result-rows",
            "1",
            fault=trace,
            code=3,
        )["data"]
        assert partial["batch"]["missing_members"] == 2
        checkpoint = facts(tmp_path, SOURCE_CURSORS)[-1]
        assert checkpoint["position"] == 2 and not checkpoint.get("exhausted", False)

    result = ordinary(
        tmp_path,
        "batch",
        "resume",
        *scope,
        *pin,
        "--max-result-rows",
        "2",
        fault=trace,
        code=1 if case == "unterminated" else 3,
    )["data"]
    assert result["create_proof_sha256"] == pin[1]
    assert result["batch"]["missing_members"] == 1
    final = facts(tmp_path, SOURCE_CURSORS)[-1]
    assert (final["source_id"], final["submission_id"]) == (
        cursor["source_id"],
        receipt["instance_id"],
    )
    if case == "unterminated":
        assert result["collection"]["codes"] == ["source_framing"]
        assert final["position"] == 2 and not final.get("exhausted", False)
    else:
        assert result["collection"]["codes"] == []
        assert final["position"] == 3 and final["exhausted"]

    report = cli(tmp_path, "results", "provenance", *scope, mode="closed")["data"]
    assert (
        cli(
            tmp_path,
            "results",
            "provenance",
            *scope,
            "--bundle-id",
            report["manifest"]["bundle_id"],
            mode="closed",
        )["data"]
        == report
    )
    (operation,) = records(companion(report, "operations.jsonl"))
    assert operation["receipt"] == receipt
    withheld = [
        row
        for row in records(companion(report, "controls.jsonl"))
        if row["kind"] == "withheld"
    ]
    if case == "unterminated":
        assert withheld == []
    else:
        (bounded,) = withheld
        assert bounded["entity_id"] == f"{cursor['source_id']}:{over_index}"
        assert bounded["record"] == {"schema_version": 1, "code": "limit_exhausted"}
    evidence = {
        row["preparation"]["member_key"]: row["evidence"]
        for row in records(companion(report, "members.jsonl"))
    }
    assert set(evidence) == {row["custom_id"] for row in wire_rows}
    assert evidence[wire_rows[over_index]["custom_id"]] is None
    results = records(companion(report, "results.jsonl"))
    assert len(results) == (4 if case == "direct" else 2)
    attempts: set[str] = set()
    observations: set[str] = set()
    for index, row in enumerate(wire_rows):
        if index == over_index:
            continue
        retained = evidence[row["custom_id"]]
        assert retained["source_position"] == index
        usage = retained["usage"]
        assert usage["submission_id"] == receipt["instance_id"]
        assert usage["remote_response_id"] == row["result"]["message"]["id"]
        assert (usage["input_tokens"], usage["output_tokens"]) == (
            7,
            OUTPUT_TOKENS if case == "direct" else 3,
        )
        attempts.add(usage["attempt_id"])
        observations.add(usage["observation_id"])
    assert len(attempts) == len(observations) == 2
    assert {row["attempt_id"] for row in results} == attempts
    with closing(sqlite3.connect(tmp_path / "store" / "registry.sqlite3")) as registry:
        assert registry.execute("SELECT count(*) FROM observations").fetchone() == (2,)
    if case == "direct":
        assert {
            (row["item_id"], row["trait_id"]): row["explanation"] for row in results
        } == {
            key: value
            for key, value in expected_explanations.items()
            if key[0] != "002"
        }
    raw = encoded[over_index].encode().ljust(sizes[over_index] - 1)
    rejected = hashlib.sha256(raw).hexdigest()
    for path in (tmp_path / "store").rglob("*"):
        if path.is_file():
            payload = path.read_bytes()
            assert marker.encode() not in payload
            assert rejected != path.name and rejected.encode() not in payload
    traffic = service.events()
    assert traffic.count(("POST", BATCH)) == 1
    assert traffic.count(("READ", "/results")) == (2 if case == "unterminated" else 3)
    if case == "direct":
        samples = [json.loads(value) for event, value in traffic if event == "BUDGET"]
        first_admission, second_cursor, second_admission, final_cursor = samples
        for admitted, committed, frames in (
            (first_admission, second_cursor, sizes[:2]),
            (second_admission, final_cursor, sizes),
        ):
            assert (admitted["stage"], committed["stage"]) == (
                "after_anthropic_batch_admission",
                "after_batch_cursor",
            )
            # At the first new cursor, replay has consumed transfer bytes and
            # transport steps from this pass, while the new-row count is zero.
            assert admitted["rows"] == committed["rows"] == 0
            assert committed["bytes"] - admitted["bytes"] == sum(frames)
            fragments = sum(
                (size + fragment_bytes - 1) // fragment_bytes for size in frames
            )
            assert committed["steps"] - admitted["steps"] >= 2 * fragments
            assert admitted["deadline"] == committed["deadline"]
            assert 0 < committed["remaining"] < admitted["remaining"]
        confirmations = [
            row["interruption"]
            for row in facts(tmp_path)
            if (row["stage"], row["phase"]) == ("results_confirmation", "completion")
        ]
        assert confirmations == [None]
    assert (
        read_create_proof(tmp_path, scope, proof["source_manifest_sha256"], *pin)
        == proof
    )
