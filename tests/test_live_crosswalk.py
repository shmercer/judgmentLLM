"""Comparative occurrence binding through the console and public cut files."""

from __future__ import annotations

import csv
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from test_bulk_live_sdk import _console  # pyright: ignore[reportPrivateUsage]

from judgmentllm import iter_requests
from judgmentllm.config import RunSpecV3, load_run_spec
from judgmentllm.preparation import prepare_run
from judgmentllm.providers.openai import OpenAIAdapter

ORIGINAL = ["001", "002"]
REVERSED = ORIGINAL[::-1]
UIDS = ("0009", "0013", "0004", "0027", "0016")


def _schedule(root: Path, mode: str) -> tuple[Path, list[dict[str, Any]]]:
    items = root / "items.jsonl"
    items.write_text(
        "".join(
            json.dumps({"item_id": item, "text": f"Synthetic text {item}"}) + "\n"
            for item in ORIGINAL
        ),
        encoding="utf-8",
    )
    pairs = root / "pairs.jsonl"
    schedule = [
        dict(
            pair_id="007",
            pair_uid=uid,
            trait_id="005",
            left_item_id="001",
            right_item_id="002",
            original_order=ORIGINAL,
            presented_order=REVERSED if i == 1 else ORIGINAL,
            source_pair_uid=UIDS[0] if i else None,
            repetition_index=max(i - 1, 0),
            is_reversal=i == 1,
            reversal_group="008",
        )
        for i, uid in enumerate(UIDS)
    ]
    pairs.write_text(
        "".join(json.dumps(row) + "\n" for row in schedule), encoding="utf-8"
    )
    config = root / "run.json"
    config.write_text(
        json.dumps(
            dict(
                schema_version=3,
                task_kind="pairwise",
                provider="openai",
                endpoint="responses",
                model="gpt-6-luna",
                capture="minimal",
                input=str(items),
                pairs=str(pairs),
                criteria=[
                    {
                        "trait_id": "005",
                        "name": "Quality",
                        "description": "Compare quality.",
                    }
                ],
                prompt={"structured_output": "text"},
                execution=dict(
                    mode=mode, grouping="independent", concurrency=1, cache_policy="off"
                ),
            )
        ),
        encoding="utf-8",
    )
    return config, schedule


def _read_cut(
    root: Path, run_id: str, directory: Path
) -> tuple[dict[str, Any], Path, dict[str, Path]]:
    report = _console(root, "results", "provenance", "--run", run_id)["data"]
    manifest = report["manifest"]
    path = Path(report["manifest_path"])
    assert json.loads(path.read_bytes()) == manifest
    assert manifest["run_id"] == run_id
    files: dict[str, Path] = {}
    for file in manifest["files"]:
        identity = file["artifact"]
        companion = directory / identity["relative_path"]
        data = companion.read_bytes()
        assert len(data) == identity["byte_length"]
        assert sha256(data).hexdigest() == identity["sha256"]
        if file["name"] == "physical.csv":
            with companion.open(encoding="utf-8", newline="") as stream:
                rows = [
                    {name: json.loads(value) for name, value in row.items()}
                    for row in csv.DictReader(stream)
                ]
            assert rows == _lines(files["physical.jsonl"])
        else:
            rows = _lines(companion)
        assert len(rows) == file["rows"]
        files[file["name"]] = companion
    assert set(files) == {"physical.csv", "physical.jsonl", "occurrences.jsonl"}
    return manifest, path, files


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _check_live_cuts(tmp_path: Path, mode: str) -> tuple[Path, Path, Path]:
    config, schedule = _schedule(tmp_path, mode)
    spec = load_run_spec(config)
    adapter = OpenAIAdapter(spec.endpoint, spec.model)
    planned = list(iter_requests(spec, capabilities=adapter.capabilities(spec)))
    run = _console(
        tmp_path, "run", "--config", str(config), key_name="OPENAI_API_KEY", ok=False
    )
    assert run["run_status"] == "partial", run
    ref = ("--run", run["run_id"])
    directory = Path(run["artifacts"]["run_directory"])
    seal = Path(run["artifacts"]["manifest"]).read_bytes()
    before, before_path, before_files = _read_cut(tmp_path, run["run_id"], directory)
    assert before["source_manifest_sha256"] == sha256(seal).hexdigest()
    assert before["kind"] == (
        "generative_bulk_live" if mode == "bulk_live" else "generative_live"
    )
    assert (
        before["result_high_water_mark"] == 3 and before["usage_high_water_mark"] == 5
    )
    before_bytes = before_path.read_bytes()
    original_attempts = _lines(before_files["physical.jsonl"])
    occurrences = _lines(before_files["occurrences.jsonl"])
    assert len({row["task_id"] for row in occurrences}) == len(UIDS)
    assert len({row["request_uid"] for row in occurrences}) == len(UIDS)
    assert [row["pair"] for row in occurrences] == [
        dict(schema_version=1, **pair) for pair in schedule
    ]
    for row, request in zip(occurrences, planned, strict=True):
        (task,) = request.tasks
        assert (row["pair"]["pair_uid"], row["task_id"], row["request_uid"]) == (
            task.pair_uid,
            task.task_id,
            request.request_uid,
        )
    by_request = {row["request_uid"]: row for row in occurrences}
    before_export = _console(tmp_path, "results", "export", *ref)
    before_results = Path(before_export["artifacts"]["export"]).read_bytes()
    invalid = next(
        row
        for row in _lines(Path(before_export["artifacts"]["export"]))
        if row["status"] == "invalid"
    )
    assert invalid["pair_uid"] == UIDS[-1]

    retried = _console(
        tmp_path,
        "resume",
        *ref,
        "--config",
        str(config),
        "--retry-task",
        invalid["task_id"],
        "--retry-id",
        "offline-retry",
        key_name="OPENAI_API_KEY",
        ok=False,
    )
    assert retried["run_id"] == run["run_id"] and retried["run_status"] == "partial"
    assert len(_lines(tmp_path / "wire.jsonl")) == 6
    for name in ("items.jsonl", "pairs.jsonl", "run.json"):
        (tmp_path / name).unlink()

    after, _, files = _read_cut(tmp_path, run["run_id"], directory)
    assert _read_cut(tmp_path, run["run_id"], directory)[0] == after
    assert after["bundle_id"] != before["bundle_id"]
    assert after["event_high_water_mark"] > before["event_high_water_mark"]
    assert after["source_manifest_sha256"] == before["source_manifest_sha256"]
    assert after["result_high_water_mark"] == 4 and after["usage_high_water_mark"] == 6
    assert before_path.read_bytes() == before_bytes
    assert files["occurrences.jsonl"] == before_files["occurrences.jsonl"]
    assert _lines(before_files["physical.jsonl"]) == original_attempts
    export = _console(tmp_path, "results", "export", *ref, "--high-water-mark", "3")
    assert Path(export["artifacts"]["export"]).read_bytes() == before_results
    export = _console(tmp_path, "results", "export", *ref, "--high-water-mark", "4")
    result_path = Path(export["artifacts"]["export"])
    results = {
        (row["attempt_id"], row["request_uid"], row["task_id"]): row
        for row in _lines(result_path)
    }
    assert len(results) == 4
    attempts = _lines(files["physical.jsonl"])
    assert len({row["attempt_id"] for row in attempts}) == len(attempts) == 6
    assert [row for row in attempts if row["attempt_number"] == 1] == original_attempts
    expected = {
        (UIDS[0], 1): ("complete", "001"),
        (UIDS[1], 1): ("complete", "001"),
        (UIDS[2], 1): ("uncertain", None),
        (UIDS[3], 1): ("uncertain", None),
        (UIDS[4], 1): ("invalid", None),
        (UIDS[4], 2): ("complete", "001"),
    }
    for attempt in attempts:
        (member,) = attempt["members"]
        occurrence = by_request[attempt["request_uid"]]
        pair = occurrence["pair"]
        status, winner = expected.pop((pair["pair_uid"], attempt["attempt_number"]))
        assert member["task_id"] == occurrence["task_id"]
        assert attempt["run_id"] == run["run_id"]
        assert attempt["authorization_id"] == (
            "offline-retry" if attempt["attempt_number"] == 2 else None
        )
        usage = attempt["selected_usage"]
        assert (usage["attempt_id"], usage["request_uid"]) == (
            attempt["attempt_id"],
            occurrence["request_uid"],
        )
        if mode == "bulk_live":
            assert (
                usage["invocation_kind"] == "managed_bulk_live"
                and attempt["reservation"] is not None
            )
        else:
            assert usage["invocation_kind"] == "live"
            assert attempt["reservation"] is None
        if status == "uncertain":
            assert (
                attempt["attempt_state"] == "uncertain"
                and attempt["certainty"] == "unknown"
            )
            assert (
                member["result_seq"]
                is member["result_sha256"]
                is usage["input_tokens"]
                is None
            )
            continue
        assert 0 < member["result_seq"] <= after["result_high_water_mark"]
        result = results.pop(
            (attempt["attempt_id"], attempt["request_uid"], member["task_id"])
        )
        record_bytes = json.dumps(
            [1, "normalized-result", result],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        assert member["result_sha256"] == sha256(record_bytes).hexdigest()
        assert result["manifest_sha256"] == after["source_manifest_sha256"]
        for key in (
            "pair_uid",
            "pair_id",
            "trait_id",
            "original_order",
            "presented_order",
        ):
            assert result[key] == pair[key]
        assert (result["status"], result["winner_id"]) == (status, winner)
        assert result["p_left"] is result["p_right"] is result["confidence"] is None
        assert (usage["input_tokens"], usage["output_tokens"]) == (20, 10)
    assert not expected and not results
    return files["occurrences.jsonl"], files["physical.jsonl"], result_path


@pytest.mark.parametrize("mode", ["bulk_live", "live"])
def test_installed_comparative_live_cuts(tmp_path: Path, mode: str) -> None:
    _check_live_cuts(tmp_path, mode)


@pytest.mark.r_interop
def test_r_joins_comparative_bulk_cut_from_public_files(tmp_path: Path) -> None:
    paths = _check_live_cuts(tmp_path, "bulk_live")
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            """
            args <- commandArgs(trailingOnly = TRUE)
            records <- function(path) lapply(readLines(path), jsonlite::fromJSON,
                                              simplifyVector = FALSE)
            occurrences <- records(args[[1]])
            attempts <- rev(records(args[[2]]))
            results <- rev(records(args[[3]]))
            stopifnot(length(occurrences) == 5L, length(attempts) == 6L, length(results) == 4L)
            uncertain <- character()
            for (a in attempts) {
              member <- a$members[[1]]
              links <- Filter(function(x) identical(x$request_uid, a$request_uid) &&
                          identical(x$task_id, member$task_id), occurrences)
              stopifnot(length(links) == 1L)
              pair <- links[[1]]$pair
              stopifnot(identical(unlist(pair$original_order), c('001', '002')),
                        identical(pair$pair_id, '007'), identical(pair$trait_id, '005'))
              if (is.null(member$result_seq)) {
                stopifnot(is.null(member$result_sha256), identical(a$certainty, 'unknown'),
                          is.null(a$selected_usage$input_tokens),
                          identical(pair$source_pair_uid, '0009'),
                          identical(unlist(pair$presented_order), c('001', '002')))
                uncertain <- c(uncertain, pair$pair_uid)
              } else {
                rows <- Filter(function(r) identical(r$run_id, a$run_id) &&
                                      identical(r$attempt_id, a$attempt_id) &&
                                      identical(r$request_uid, a$request_uid) &&
                                      identical(r$task_id, member$task_id), results)
                stopifnot(length(rows) == 1L, identical(rows[[1]]$pair_uid, pair$pair_uid),
                          identical(rows[[1]]$presented_order, pair$presented_order),
                          is.null(rows[[1]]$p_left), is.null(rows[[1]]$confidence),
                          a$selected_usage$input_tokens == 20L,
                          a$selected_usage$output_tokens == 10L)
                if (pair$is_reversal) {
                  stopifnot(identical(unlist(pair$presented_order), c('002', '001')),
                            identical(rows[[1]]$winner_id, '001'))
                }
                if (a$attempt_number == 2L) {
                  stopifnot(identical(pair$pair_uid, '0016'),
                            identical(a$authorization_id, 'offline-retry'),
                            identical(rows[[1]]$status, 'complete'))
                }
              }
            }
            stopifnot(identical(sort(uncertain), c('0004', '0027')))
            """,
            *map(str, paths),
        ],
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("missing_transport", [False, True])
def test_installed_comparative_cut_before_any_submission(
    tmp_path: Path, missing_transport: bool
) -> None:
    config, schedule = _schedule(tmp_path, "bulk_live")
    spec = load_run_spec(config)
    assert isinstance(spec, RunSpecV3)
    adapter = OpenAIAdapter(spec.endpoint, spec.model)
    with prepare_run(
        spec,
        run_id="001",
        store=tmp_path / "store",
        capabilities=adapter.capabilities(spec),
        transport_context=adapter.transport_context,
    ) as prepared:
        directory = prepared.store.root
    for name in ("items.jsonl", "pairs.jsonl", "run.json"):
        (tmp_path / name).unlink()
    if missing_transport:
        next((directory / "transports").glob("*.json")).unlink()
        failed = _console(tmp_path, "results", "provenance", "--run", "001", ok=False)
        assert failed["error"]["category"] == "execution"
        assert not list((directory / "bulk-provenance").glob("*.json"))
        return
    manifest, _, files = _read_cut(tmp_path, "001", directory)
    assert manifest["result_high_water_mark"] == manifest["usage_high_water_mark"] == 0
    attempts = _lines(files["physical.jsonl"])
    occurrences = _lines(files["occurrences.jsonl"])
    assert [row["pair"]["pair_uid"] for row in occurrences] == [
        pair["pair_uid"] for pair in schedule
    ]
    for occurrence, attempt in zip(occurrences, attempts, strict=True):
        (member,) = attempt["members"]
        assert (occurrence["request_uid"], occurrence["task_id"]) == (
            attempt["request_uid"],
            member["task_id"],
        )
        assert attempt["attempt_state"] == "prepared"
        assert (
            attempt["selected_usage"]
            is attempt["reservation"]
            is attempt["submission_id"]
            is None
        )
        assert member["result_seq"] is member["result_sha256"] is None

    files["occurrences.jsonl"].write_bytes(b"{}\n")
    failed = _console(tmp_path, "results", "provenance", "--run", "001", ok=False)
    assert (
        failed["error"]["category"] == "execution" and "bundle_id" not in failed["data"]
    )


def test_bulk_cut_without_initial_transport_index_keeps_legacy_contract(
    tmp_path: Path,
) -> None:
    config, _ = _schedule(tmp_path, "bulk_live")
    document = json.loads(config.read_bytes())
    document.update(
        schema_version=2, provider="mock", endpoint="synthetic", model="mock-v1"
    )
    config.write_text(json.dumps(document), encoding="utf-8")
    with prepare_run(config, run_id="001", store=tmp_path / "store"):
        pass
    proof = _console(tmp_path, "results", "provenance", "--run", "001")["data"][
        "manifest"
    ]
    assert proof["kind"] == "generative_bulk_live"
    assert [file["name"] for file in proof["files"]] == [
        "physical.jsonl",
        "physical.csv",
    ]
