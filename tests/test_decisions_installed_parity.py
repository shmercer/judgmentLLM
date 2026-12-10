"""Compare single Python runs and packed console runs through the pinned SDKs."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import pytest
from test_decisions_contracts import pair_spec
from test_decisions_lifecycle import native_spec

from judgmentllm import AutoRequestGroupingV1, RunSpecV4, export_run_results
from judgmentllm.config import load_rubric
from judgmentllm.decisions.provenance import export_decisions_provenance

_FIXTURE = Path(__file__).resolve().parent / "fixtures/decisions_parity"
_ROUTES = [
    ("openai", "decisions", "gpt-6-luna"),
    ("typesafe", "systemone", "jev-1.14.0"),
    ("gemini", "decisions", "gemini-decision-1"),
]


def _grouped(spec: RunSpecV4, maximum: int) -> RunSpecV4:
    return spec.model_copy(
        update={
            "execution": spec.execution.model_copy(
                update={
                    "request_grouping": AutoRequestGroupingV1(
                        mode="auto", max_questions_per_request=maximum
                    )
                }
            )
        }
    )


def _launch_offline(
    root: Path,
    command: list[str],
    env: dict[str, str],
    *,
    bootstrap: Path = _FIXTURE / "bootstrap.py",
) -> subprocess.CompletedProcess[str]:
    safe_env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "LANG",
            "LC_ALL",
            "SystemRoot",
            "WINDIR",
            "TEMP",
            "TMP",
            "TMPDIR",
        )
        if key in os.environ
    }
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(_FIXTURE / "run_offline.py"),
            str(bootstrap),
            *command,
        ],
        cwd=root,
        env=safe_env | {"HOME": str(root)} | env,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    "source,error",
    [
        (None, "FileNotFoundError"),
        ("raise RuntimeError('synthetic bootstrap failure')\n", "RuntimeError"),
        (
            "import socket\n"
            "def forbidden(*args, **kwargs):\n"
            "    raise AssertionError('synthetic socket guard')\n"
            "socket.getaddrinfo = socket.create_connection = forbidden\n",
            "RuntimeError",
        ),
    ],
    ids=["missing", "failed", "missing-transport"],
)
def test_offline_launcher_refuses_unready_bootstrap(
    tmp_path: Path, source: str | None, error: str
) -> None:
    bootstrap = tmp_path / "bootstrap.py"
    if source is not None:
        bootstrap.write_text(source, encoding="utf-8")
    target = tmp_path / "console.py"
    target.write_text(
        "from pathlib import Path\nPath('entered-cli').touch()\n", encoding="utf-8"
    )
    result = _launch_offline(tmp_path, [str(target)], {}, bootstrap=bootstrap)
    assert result.returncode == 1
    assert result.stderr.strip() == f"Decisions offline bootstrap failed ({error})"
    assert not (tmp_path / "entered-cli").exists()


def _sdk_fixture(provider: str, root: Path) -> tuple[dict[str, str], Path]:
    env = {"DECISIONS_PARITY_PROVIDER": provider}
    if provider == "openai":
        env.update(
            OPENAI_API_KEY="synthetic-decisions-key", DECISIONS_FIXTURE_ROOT=str(root)
        )
        forward_log = root / "forwarding.jsonl"
    elif provider == "typesafe":
        env.update(
            TYPESAFE_API_KEY="synthetic-jev-key",
            JLLM_TYPESAFE_FIXTURE_ROOT=str(root),
            JLLM_TYPESAFE_FIXTURE_FAULT="",
            JLLM_TYPESAFE_FIXTURE_RESPONSE="clean",
        )
        forward_log = root / "forwards"
    else:
        assert provider == "gemini"
        env.update(
            GOOGLE_API_KEY="SYNTHETIC_CLI_GEMINI_KEY",
            JLLM_GEMINI_DECISIONS_ROOT=str(root),
            JLLM_GEMINI_DECISIONS_FAULT="",
            JLLM_GEMINI_DECISIONS_SCENARIO="clean",
            GOOGLE_GENAI_HTTP_CLIENT="httpx",
        )
        forward_log = root / "forwards"
    return env, forward_log


def _console() -> str:
    return str(
        Path(sys.executable).with_name(
            "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
        )
    )


def _run(
    spec: RunSpecV4,
    root: Path,
    *,
    console: bool,
    study_probabilities: dict[str, list[float]] | None = None,
    prepared_command: Literal["start", "resume"] | None = None,
) -> tuple[str, int]:
    root.mkdir()
    config = root / "run.json"
    config.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    store = root / "store"
    env, forward_log = _sdk_fixture(spec.provider, root)
    if study_probabilities is not None:
        env["DECISIONS_PARITY_STUDY_PROBABILITIES"] = json.dumps(study_probabilities)
    preparation = None
    if prepared_command is not None:
        identity = ["--run", "001", "--store", str(store), "--json"]
        prepared = _launch_offline(
            root,
            [_console(), "runs", "prepare", "--config", str(config), *identity],
            env
            | {"OPENAI_API_KEY": "", "DECISIONS_FIXTURE_DENY_CREDENTIAL_LOOKUP": "1"},
        )
        assert prepared.returncode == 0, (prepared.stdout, prepared.stderr)
        preparation = json.loads(prepared.stdout)["data"]["preparation"]
        assert not forward_log.exists()
        assert not (root / "unexpected-credential-lookup").exists()
        command = [_console(), "runs", prepared_command, *identity]
    elif console:
        command = [
            _console(),
            "run",
            "--config",
            str(config),
            "--store",
            str(store),
            "--json",
        ]
    else:
        command = ["--python", str(config), str(store)]
    result = _launch_offline(root, command, env)
    assert result.returncode == 0, (result.stdout, result.stderr)
    reply = json.loads(result.stdout)
    if preparation is not None:
        assert reply["run_id"] == "001" and reply["data"]["preparation"] == preparation
    return str(reply["run_id"]), len(forward_log.read_text().splitlines())


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _observe(
    spec: RunSpecV4, root: Path, sizes: tuple[int, ...], *, console: bool
) -> tuple[dict[str, tuple[object, ...]], int]:
    presentation_count = 1 if spec.task_kind == "rubric" else 4
    run_id, forwards = _run(spec, root, console=console)
    wire_rows = _rows(root / "wire.jsonl")
    wire = {frozenset(row["keys"]): row for row in wire_rows}
    assert len(wire_rows) == len(wire) == forwards == presentation_count * len(sizes)
    store = root / "store"
    export = export_run_results(run_id, store=store)
    results = {r["task_id"]: r for r in _rows(Path(export.files[0].path))}
    assert export.row_count == len(results) == 12

    bundle = export_decisions_provenance(run_id, store=store).manifest
    (run_root,) = (store / "runs").iterdir()
    companions: dict[str, list[dict[str, Any]]] = {}
    for file in bundle.files:
        if file.name.endswith(".jsonl"):
            assert file.artifact.relative_path is not None
            companions[file.name] = _rows(run_root / file.artifact.relative_path)
    physical = {r["identity"]["attempt_id"]: r for r in companions["physical.jsonl"]}
    assert len(companions["physical.jsonl"]) == len(physical) == forwards
    assert bundle.totals.known_invocations == forwards
    assert bundle.usage_high_water_mark == forwards
    assert bundle.totals.input_tokens == 120 * forwards
    assert all(p["selected_usage"]["input_tokens"] == 120 for p in physical.values())
    if spec.execution.mode == "bulk_live":
        assert all(
            p["selected_usage"]["invocation_kind"] == "managed_bulk_live"
            and p["reservation"]["receipt"]["requests"] == 1
            for p in physical.values()
        )

    members: dict[str, tuple[object, ...]] = {}
    keys_by_attempt: dict[str, set[str]] = defaultdict(set)
    distinct_by_attempt: dict[str, set[str]] = defaultdict(set)
    presentations: dict[str, set[str | None]] = defaultdict(set)
    questions = companions["questions.jsonl"]
    distinct_trait = "05" if spec.task_kind == "rubric" else "02"
    assert len(questions) == 12
    assert len({q["question"]["key"] for q in questions}) == 12
    for row in questions:
        question, identity = row["question"], row["identity"]
        task, attempt = question["task_id"], identity["attempt_id"]
        result = results[task]
        assert row["answer"]["key"] == question["key"]
        assert row["status"] == result["status"] == "complete"
        assert question["trait_id"] == result["trait_id"]
        assert result["attempt_id"] == attempt
        assert result["request_uid"] == identity["request_uid"]
        assert physical[attempt]["identity"] == identity
        assert physical[attempt]["shared_input_sha256"] == row["shared_input_sha256"]
        assert result["input_tokens"] is None and result["output_tokens"] is None
        keys_by_attempt[attempt].add(question["key"])
        if result["trait_id"] == distinct_trait:
            distinct_by_attempt[attempt].add(question["key"])
        presentations[attempt].add(row["presentation_id"])
        members[task] = (
            question["key"],
            row["source_record_id"],
            row["source_presentation_id"],
            row["presentation_id"],
            result["trait_id"],
            result.get("pair_uid"),
            result.get("reversal_group"),
            result["confidence"],
        )
    assert members.keys() == results.keys()
    assert keys_by_attempt.keys() == physical.keys()
    counts_by_presentation: dict[str | None, list[int]] = defaultdict(list)
    for attempt, keys in keys_by_attempt.items():
        (presentation,) = presentations[attempt]
        counts_by_presentation[presentation].append(len(keys))
        observed = wire.pop(frozenset(keys))
        assert set(observed["distinct"]) == distinct_by_attempt[attempt]
        assert (
            physical[attempt]["shared_input_byte_length"]
            == observed["shared_input_bytes"]
        )
    assert not wire
    assert len(counts_by_presentation) == presentation_count
    assert all(
        tuple(sorted(counts)) == sizes for counts in counts_by_presentation.values()
    )

    if spec.task_kind == "rubric":
        assert {r["trait_id"] for r in results.values()} == {
            f"{i:02d}" for i in range(12)
        }
        for row in results.values():
            distinct = row["trait_id"] == distinct_trait
            index, mapped = (0.45, 1.85) if distinct else (1.55, 5.15)
            assert row["item_id"] == "000"
            assert row["provider_expected_index"] == pytest.approx(index)
            assert (
                row["primary_score"] == row["expected_value"] == pytest.approx(mapped)
            )
            assert row["primary_score_kind"] == "expected"
            assert row["category_label"] is None
            assert row["modal_category_label"] == ("00" if distinct else "02")
            probabilities = (0.65, 0.25, 0.1) if distinct else (0.1, 0.25, 0.65)
            assert [
                (p["level_label"], p["probability"]) for p in row["probabilities"]
            ] == list(zip(("00", "01", "02"), probabilities, strict=True))
            assert [level["numeric_value"] for level in row["resolved_levels"]] == [
                1,
                2,
                7,
            ]
    else:
        assert None not in counts_by_presentation
        assert {
            (r["trait_id"], r["repetition_index"], r["is_reversal"])
            for r in results.values()
        } == {
            (trait, repeat, reversal)
            for trait in ("01", "02", "03")
            for repeat in (0, 1)
            for reversal in (False, True)
        }
        r_export = export_run_results(run_id, store=store, format="csv", view="r")
        with Path(r_export.files[0].path).open(encoding="utf-8", newline="") as source:
            audit = {r["task_id"]: r for r in csv.DictReader(source)}
        assert audit.keys() == results.keys()
        for task, row in results.items():
            assert row["original_order"] == ["001", "002"]
            assert row["source_pair_uid"] == f"criterion-{row['trait_id']}"
            order = ["001", "002"] if row["is_reversal"] else ["002", "001"]
            assert row["presented_order"] == order
            distinct = row["trait_id"] == distinct_trait
            first, second = (0.8, 0.2) if distinct else (0.2, 0.8)
            assert row["winner_id"] == order[0 if distinct else 1]
            assert (row["p_left"], row["p_right"]) == (
                (first, second) if row["is_reversal"] else (second, first)
            )
            assert row["tie"] is False and row["p_tie"] is None
            assert (audit[task]["p_first"], audit[task]["p_second"]) == (
                str(first),
                str(second),
            )
    return members, sum(row["shared_input_bytes"] for row in wire_rows)


@pytest.mark.parametrize(
    "provider,endpoint,model", _ROUTES, ids=[r[0] for r in _ROUTES]
)
def test_installed_decisions_packing_parity(
    tmp_path: Path, provider: str, endpoint: str, model: str
) -> None:
    for name, base, group_size in (
        ("r", native_spec(tmp_path / "rubric", traits=12, maximum=None), 12),
        ("p", pair_spec(tmp_path / "pair", maximum=None), 3),
    ):
        spec = RunSpecV4.model_validate(
            {
                **base.model_dump(),
                "provider": provider,
                "endpoint": endpoint,
                "model": model,
            }
        )
        single, single_bytes = _observe(
            spec, tmp_path / f"s-{name}", (1,) * group_size, console=False
        )
        grouped, grouped_bytes = _observe(
            _grouped(spec, 32), tmp_path / f"g-{name}", (group_size,), console=True
        )
        assert grouped == single
        packed = _grouped(spec, 32 if spec.task_kind == "rubric" else 2)
        bulk = RunSpecV4.model_validate(
            packed.model_dump()
            | {"execution": packed.execution.model_dump() | {"mode": "bulk_live"}}
        )
        bulk_members, bulk_bytes = _observe(
            bulk,
            tmp_path / f"bulk-{name}",
            (group_size,) if spec.task_kind == "rubric" else (1, 2),
            console=True,
        )
        assert bulk_members == single
        assert bulk_bytes == grouped_bytes * (1 if spec.task_kind == "rubric" else 2)
        assert grouped_bytes > 0
        assert single_bytes == grouped_bytes * group_size
        if spec.task_kind == "pairwise":
            split, split_bytes = _observe(
                _grouped(spec, 2), tmp_path / "split", (1, 2), console=True
            )
            assert split == single
            assert split_bytes == grouped_bytes * 2


def _original_study(
    tmp_path: Path, provider: str, endpoint: str, model: str
) -> tuple[RunSpecV4, dict[str, str], str, dict[str, list[float]]]:
    source = (
        Path(__file__).resolve().parents[1] / "examples/study-native/sources/rubric"
    )
    responses = source / "responses_demo.csv"
    with responses.open(encoding="utf-8", newline="") as stream:
        (essay,) = csv.DictReader(stream)
    rubric = load_rubric(source / "rubric_12_traits.yaml")
    original = (source / "prompts/one_trait_score_only.txt").read_text(encoding="utf-8")
    context, _ = original.split("{{ rubric }}", 1)
    # Each native question keeps the original assessment context. The SDK sends
    # the essay separately and the Score primitive owns the response format.
    prompt = tmp_path / "question.txt"
    prompt.write_text(
        context + "{{ rubric }}\n\n{{ output_instructions }}", encoding="utf-8"
    )
    spec = RunSpecV4.model_validate(
        dict(
            schema_version=4,
            task_kind="rubric",
            input=responses,
            rubric=rubric,
            prompt={"file": prompt},
            provider=provider,
            endpoint=endpoint,
            model=model,
            execution={"concurrency": 1, "request_grouping": {"mode": "single"}},
        )
    )
    traits = [trait.trait_id for trait in rubric.traits]
    assert len(traits) == 12 and essay["item_id"] == "essay_demo_001"
    study_probabilities = {
        trait: [low / 100, 0.2, (80 - low) / 100]
        for trait, low in zip(traits, range(10, 82, 6), strict=True)
    }
    return spec, essay, context, study_probabilities


def _check_study_wire(
    wire: list[dict[str, Any]],
    spec: RunSpecV4,
    essay_text: str,
    context: str,
    sizes: list[int],
) -> dict[str, str]:
    rubric = spec.rubric
    assert rubric is not None
    provider = spec.provider
    url, shared_field = {
        "openai": ("https://api.openai.com/v1/decisions", "input"),
        "typesafe": ("https://api.typesafe.ai/v1/systemone", "state"),
        "gemini": (
            "https://generativelanguage.googleapis.com/v1beta/decisions",
            "input",
        ),
    }[provider]
    assert len(wire) == len(sizes)
    sent: list[tuple[str, dict[str, Any]]] = []
    for row, size in zip(wire, sizes, strict=True):
        body = row["body"]
        assert row["url"] == url and body["model"] == spec.model
        assert body[shared_field] == essay_text
        fields = {"model", shared_field, "questions"}
        if provider == "openai":
            fields.add("prompt_cache_options")
            assert body["prompt_cache_options"] == {"mode": "explicit"}
        assert set(body) == fields
        questions = body["questions"]
        members = (
            [(question["name"], question) for question in questions]
            if provider == "openai"
            else list(questions.items())
        )
        assert len(members) == size and [key for key, _ in members] == row["keys"]
        sent.extend(members)

    trait_by_key: dict[str, str] = {}
    for (key, question), trait in zip(sent, rubric.traits, strict=True):
        assert key not in trait_by_key
        trait_by_key[key] = trait.trait_id
        assert question["type"] == "score"
        instructions = question["instructions"]
        assert instructions.startswith(context)
        assert instructions.count("Trait ID:") == 1
        assert f"Trait ID: `{trait.trait_id}`" in instructions
        assert "Do not generate an explanation." in instructions
        assert essay_text not in instructions
        assert [level.label for level in trait.levels] == ["0", "1", "2"]
        assert all(level.description in instructions for level in trait.levels)
        levels = [
            dict(label=level.label, description=level.description)
            for level in trait.levels
        ]
        if provider == "gemini":
            assert question["criteria"] == [
                f"{level['label']}: {level['description']}" for level in levels
            ]
        else:
            assert question["levels" if provider == "openai" else "criteria"] == levels
    return trait_by_key


@pytest.mark.parametrize(
    "provider,endpoint,model", _ROUTES, ids=[r[0] for r in _ROUTES]
)
def test_original_study_decisions_scores(
    tmp_path: Path, provider: str, endpoint: str, model: str
) -> None:
    spec, essay, context, study_probabilities = _original_study(
        tmp_path, provider, endpoint, model
    )
    traits = list(study_probabilities)
    assert len({tuple(values) for values in study_probabilities.values()}) == len(
        traits
    )
    keyed_questions: list[list[str]] = []
    openai_questions: list[list[dict[str, Any]]] = []
    for condition, config, sizes in (
        ("single", spec, [1] * 12),
        ("grouped", _grouped(spec, 12), [12]),
    ):
        root = tmp_path / condition
        run_id, forwards = _run(
            config,
            root,
            console=True,
            study_probabilities=study_probabilities,
            prepared_command="resume" if provider == "openai" else None,
        )
        assert forwards == len(sizes)
        wire = _rows(root / "wire.jsonl")
        trait_by_key = _check_study_wire(wire, config, essay["text"], context, sizes)
        keyed_questions.append(list(trait_by_key))
        if provider == "openai":
            openai_questions.append(
                [question for call in wire for question in call["body"]["questions"]]
            )

        store = root / "store"
        export = export_run_results(run_id, store=store)
        results = _rows(Path(export.files[0].path))
        assert [row["trait_id"] for row in results] == traits
        assert len({row["request_uid"] for row in results}) == forwards
        by_task = {row["task_id"]: row for row in results}
        bundle = export_decisions_provenance(run_id, store=store).manifest
        (run_root,) = (store / "runs").iterdir()
        (question_file,) = (
            file for file in bundle.files if file.name == "questions.jsonl"
        )
        assert question_file.artifact.relative_path is not None
        members = _rows(run_root / question_file.artifact.relative_path)
        assert len(members) == len(traits)
        for member in members:
            question = member["question"]
            key = question["key"]
            trait = trait_by_key.pop(key)
            row = by_task.pop(question["task_id"])
            assert member["answer"]["key"] == key
            assert row["trait_id"] == question["trait_id"] == trait
            assert row["attempt_id"] == member["identity"]["attempt_id"]
            assert row["request_uid"] == member["identity"]["request_uid"]

            probabilities = study_probabilities[trait]
            expected = sum(
                code * probability for code, probability in enumerate(probabilities)
            )
            modal = probabilities.index(max(probabilities))
            assert row["status"] == "complete" and row["item_id"] == essay["item_id"]
            assert row["primary_score_kind"] == "expected"
            assert row["provider_expected_index"] == pytest.approx(expected)
            assert (
                row["primary_score"] == row["expected_value"] == pytest.approx(expected)
            )
            assert row["modal_category_label"] == str(modal)
            assert row["modal_numeric_category_value"] == modal
            assert row["confidence"] == probabilities[modal]
            assert row["resolved_levels"] == [
                {"label": str(code), "numeric_value": code} for code in range(3)
            ]
            assert row["probabilities"] == [
                {"level_label": str(code), "probability": probability}
                for code, probability in enumerate(probabilities)
            ]
            for field in (
                "category_label",
                "numeric_category_value",
                "explanation",
                "input_tokens",
                "output_tokens",
            ):
                assert row[field] is None
        assert not trait_by_key and not by_task
        assert (
            bundle.totals.known_invocations == bundle.usage_high_water_mark == forwards
        )
        assert bundle.totals.input_tokens == 120 * forwards
    assert keyed_questions[0] == keyed_questions[1]
    if provider == "openai":
        assert openai_questions[0] == openai_questions[1]


def _open_study_handoff(
    root: Path, run_id: str, store: Path, env: dict[str, str]
) -> dict[str, Any]:
    def call(
        command: str, *options: str, at: Path = store
    ) -> subprocess.CompletedProcess[str]:
        scope = ["--run", run_id, "--store", str(at), "--json"]
        return _launch_offline(
            root, [_console(), "results", command, *scope, *options], env
        )

    def handoff(command: str, *options: str) -> dict[str, Any]:
        result = call(command, *options)
        assert result.returncode == 0, (result.stdout, result.stderr)
        control = json.loads(result.stdout)
        assert (
            control["schema_version"] == 1
            and control["command"] == f"results {command}"
        )
        assert control["run_id"] == run_id == "001"
        return control

    copy = root / "copied-store"
    shutil.copytree(store, copy)
    rejected = call("publish-decisions", at=copy)
    assert rejected.returncode == 1 and json.loads(rejected.stdout)["artifacts"] == {}
    published = handoff("publish-decisions")
    assert published["data"]["handoff_version"] == 1
    pin = published["data"]["handoff_sha256"]
    before = {path: path.read_bytes() for path in store.rglob("*") if path.is_file()}
    reopened = handoff("open-decisions", "--handoff-sha256", pin)
    assert reopened == {**published, "command": "results open-decisions"}
    assert before == {
        path: path.read_bytes() for path in store.rglob("*") if path.is_file()
    }
    receipt_path = Path(reopened["artifacts"]["handoff"])
    receipt_bytes = receipt_path.read_bytes()
    assert sha256(receipt_bytes).hexdigest() == pin
    receipt = json.loads(receipt_bytes)
    directory = receipt_path.parents[2]

    def verified_file(descriptor: dict[str, Any]) -> Path:
        path = directory / descriptor["relative_path"]
        raw = path.read_bytes()
        assert len(raw) == descriptor["byte_length"]
        assert sha256(raw).hexdigest() == descriptor["sha256"]
        return path

    provenance_path = verified_file(receipt["provenance_manifest"])
    manifest = json.loads(provenance_path.read_bytes())
    assert receipt["source_manifest_sha256"] == manifest["source_manifest_sha256"]
    assert receipt["result_high_water_mark"] == manifest["result_high_water_mark"] == 12
    for file in manifest["files"]:
        if file["name"] in {"questions.jsonl", "physical.jsonl"}:
            verified_file(file["artifact"])
    return {
        "handoff_sha256": pin,
        "provenance": {"run_directory": str(directory), "manifest": manifest},
        "canonical": {"files": [{"path": str(verified_file(receipt["results"]))}]},
    }


@pytest.mark.r_interop
@pytest.mark.parametrize(
    "provider,endpoint,model", _ROUTES, ids=[r[0] for r in _ROUTES]
)
def test_original_study_bulk_live_evidence_in_r(
    tmp_path: Path, provider: str, endpoint: str, model: str
) -> None:
    rscript = shutil.which("Rscript")
    assert rscript is not None, "Original study Decisions acceptance requires Rscript"
    spec, essay, context, probabilities = _original_study(
        tmp_path, provider, endpoint, model
    )
    bulk = RunSpecV4.model_validate(
        spec.model_dump()
        | {"execution": spec.execution.model_dump() | {"mode": "bulk_live"}}
    )
    report: dict[str, Any] = {
        "provider": provider,
        "endpoint": endpoint,
        "model": model,
        "item_id": essay["item_id"],
        "shared_input_sha256": sha256(essay["text"].encode("utf-8")).hexdigest(),
        "probabilities": probabilities,
        "runs": {},
    }
    # These are fixture partitions for the same essay, independent of study design.
    for name, config, sizes in (
        ("single", bulk, [1] * 12),
        ("grouped", _grouped(bulk, 12), [12]),
    ):
        root = tmp_path / name
        run_id, forwards = _run(
            config,
            root,
            console=True,
            study_probabilities=probabilities,
            prepared_command="start" if provider == "openai" else None,
        )
        assert forwards == len(sizes)
        wire_members = _check_study_wire(
            _rows(root / "wire.jsonl"), config, essay["text"], context, sizes
        )
        scope = ["--run", run_id, "--store", str(root / "store"), "--json"]
        env, forward_log = _sdk_fixture(provider, root)
        if provider == "openai":
            env.pop("OPENAI_API_KEY")
            env["DECISIONS_FIXTURE_DENY_CREDENTIAL_LOOKUP"] = "1"
        before = forward_log.read_bytes()
        if provider == "openai" and name == "single" and sys.platform == "linux":
            report["runs"][name] = _open_study_handoff(
                root, run_id, root / "store", env
            ) | {"wire_keys": list(wire_members)}
            assert forward_log.read_bytes() == before
            assert not (root / "unexpected-credential-lookup").exists()
            continue
        provenance = _launch_offline(
            root, [_console(), "results", "provenance", *scope], env
        )
        assert provenance.returncode == 0, (provenance.stdout, provenance.stderr)
        bundle = json.loads(provenance.stdout)["data"]
        bundle["run_directory"] = str(Path(bundle["manifest_path"]).parents[1])
        cut = str(bundle["manifest"]["result_high_water_mark"])
        canonical = _launch_offline(
            root,
            [_console(), "results", "export", *scope, "--high-water-mark", cut],
            env,
        )
        assert canonical.returncode == 0, (canonical.stdout, canonical.stderr)
        assert forward_log.read_bytes() == before
        report["runs"][name] = {
            "provenance": bundle,
            "canonical": json.loads(canonical.stdout)["data"],
            "wire_keys": list(wire_members),
        }

    path = tmp_path / "exports.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    checked = subprocess.run(
        [rscript, "--vanilla", str(_FIXTURE / "study_interop.R"), str(path)],
        cwd=tmp_path,
        env={
            key: os.environ[key]
            for key in ("PATH", "SystemRoot", "WINDIR", "R_LIBS_USER")
            if key in os.environ
        }
        | {"HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert checked.returncode == 0, (checked.stdout, checked.stderr)
