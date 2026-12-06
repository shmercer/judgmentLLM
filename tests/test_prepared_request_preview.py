"""Installed CLI inspection against independent, credential-free preparations."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import IO, Any

import pytest
from gemini_fixture import batch_preparation_case
from test_decisions_contracts import pair_spec, presentation
from test_decisions_lifecycle import native_spec

from judgmentllm.config import (
    GenerationSpec,
    RunSpecification,
    RunSpecV2,
    RunSpecV3,
    RunSpecV4,
)
from judgmentllm.decisions.records import project_presentation
from judgmentllm.io import read_pairs
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.artifacts import ArtifactStore
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import ArtifactIdentity
from judgmentllm.preparation import open_prepared_run, prepare_run
from judgmentllm.preparation.batch import iter_verified_batch_shards
from judgmentllm.preparation.decisions import DecisionsPreparedRun
from judgmentllm.preparation.manifest import (
    ExecutableRunManifestV15,
    ExecutableRunManifestV16,
)
from judgmentllm.prepared_preview import preview_prepared_request

_DECISIONS = (
    ("openai", "decisions", "gpt-6-luna"),
    ("typesafe", "systemone", "jev-1.14.0"),
    ("gemini", "decisions", "gemini-decision-1"),
)


def _config(directory: Path, spec: RunSpecification) -> Path:
    config = directory / "run.json"
    config.write_text(spec.model_dump_json(exclude_unset=True), encoding="utf-8")
    return config


def _console(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    console = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TEMP", "TMP")
        if key in os.environ
    }
    home = directory / "empty-home"
    home.mkdir(exist_ok=True)
    return subprocess.run(
        [str(console), *args],
        cwd=directory,
        env=env | {"HOME": str(home), "USERPROFILE": str(home)},
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )


def _cli(
    directory: Path, *args: str, status: int = 0, private: str | None = None
) -> dict[str, Any]:
    completed = _console(directory, *args, "--json")
    assert completed.returncode == status, (completed.stdout, completed.stderr)
    assert len(completed.stdout.splitlines()) == 1
    report = json.loads(completed.stdout)
    assert report["schema_version"] == 1
    assert str(directory) not in completed.stderr
    for line in completed.stderr.splitlines():
        assert json.loads(line)["event"] in {"progress", "diagnostic"}
    if private is not None:
        assert private not in completed.stderr
        assert private not in json.dumps(report, ensure_ascii=False)
    return report


def _preview(
    config: Path,
    *selector: str,
    rendered: bool = False,
    status: int = 0,
    private: str | None = None,
) -> dict[str, Any]:
    report = _cli(
        config.parent,
        "templates",
        "preview",
        "--config",
        str(config),
        *(() if rendered else ("--prepared",)),
        *selector,
        status=status,
        private=private,
    )
    assert report["command"] == "templates preview"
    assert report["artifacts"] == {} and report["run_id"] is None
    assert str(config.parent) not in json.dumps(report, ensure_ascii=False)
    return report


def _native_batch(directory: Path) -> RunSpecV3:
    spec = batch_preparation_case(directory)
    return spec.model_copy(
        update=dict(
            model="gemini-3.5-flash-lite",
            prompt=spec.prompt.model_copy(
                update=dict(
                    structured_output="native",
                    output_order="together",
                    native_mechanism="gemini.generate_content.response_json_schema",
                )
            ),
            generation=GenerationSpec(max_output_tokens=128),
        )
    )


def _provider(spec: RunSpecV4, provider: str, endpoint: str, model: str) -> RunSpecV4:
    return RunSpecV4.model_validate(
        spec.model_dump(exclude_unset=True)
        | dict(provider=provider, endpoint=endpoint, model=model)
    )


@pytest.mark.parametrize("pairwise", [False, True])
def test_installed_gemini_batch_rendered_preview_matches_preparation(
    tmp_path: Path, pairwise: bool
) -> None:
    if pairwise:
        spec = batch_preparation_case(tmp_path, pairwise=True).model_copy(
            update={"capture": "full"}
        )
        assert spec.pairs is not None
        (pair,) = read_pairs(spec.pairs)
        selector = ("--pair-uid", pair.pair_uid)
    else:
        spec = _native_batch(tmp_path)
        selector = ("--item-id", "001", "--trait", "02")
    config = _config(tmp_path, spec)
    rendered = _preview(config, *selector, rendered=True)["data"]
    assert rendered["gemini_batch_preview_version"] == 1
    assert set(rendered) == {"gemini_batch_preview_version", "text", "availability"}
    assert rendered["availability"] == "exact"
    disabled = _preview(config, *selector, status=2)
    assert disabled["error"]["category"] == "unsupported_capability"
    assert disabled["data"] == {}

    run_id = "preview"
    store = tmp_path / "independent"
    _cli(
        tmp_path,
        "batch",
        "prepare",
        *(() if pairwise else ("--enable-remote",)),
        "--config",
        str(config),
        "--store",
        str(store),
        "--run",
        run_id,
    )
    with open_prepared_run(run_id, store=store) as frozen:
        assert isinstance(frozen.manifest, ExecutableRunManifestV15)
        assert isinstance(frozen.manifest, ExecutableRunManifestV16) is (not pairwise)
        prompt = rendered["text"].encode("utf-8")
        prompt_digest = bytes_digest(prompt)
        ((shard, member),) = [
            (shard, member)
            for shard, members in iter_verified_batch_shards(
                frozen.repository, frozen.manifest
            )
            for member in members
            if member.prompt.sha256 == prompt_digest
        ]
        assert prompt == frozen.store.read(member.prompt)
        actual = frozen.store.read(member.payload)
        body = json.loads(actual)
        assert body["contents"][0]["parts"][0]["text"] == rendered["text"]
        dep = frozen.dependency_for_request(member.request_uid)
        if pairwise:
            assert "responseJsonSchema" not in body.get("generationConfig", {})
            assert dep.request.pair is not None
            assert dep.request.pair.original_order == ["001", "002"]
            assert dep.request.pair.presented_order == ["002", "001"]
        else:
            assert [task.trait_id for task in dep.request.tasks] == ["01", "02"]
            assert all(task.item_id == "001" for task in dep.request.tasks)
            generation = body["generationConfig"]
            assert generation["responseMimeType"] == "application/json"
            assert generation["maxOutputTokens"] == 128
            assert "temperature" not in generation and "topP" not in generation
            assert "low 雪" in json.dumps(
                generation["responseJsonSchema"], ensure_ascii=False
            )
        (row,) = [
            line
            for line in frozen.store.read(shard.input).splitlines(keepends=True)
            if json.loads(line)["key"] == member.member_key
        ]
        assert (bytes_digest(row), len(row)) == (member.row_sha256, member.row_bytes)
        assert (
            row
            == b'{"key":"'
            + member.member_key.encode()
            + b'","request":'
            + actual
            + b"}\n"
        )


def test_installed_gemini_batch_prepared_preview_fails_before_preparation_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _native_batch(tmp_path)
    assert spec.capture == "full"
    size = 16 * 1024 * 1024
    spec.input.path.write_text(
        '{"item_id":"001","text":"synthetic-oversized-source ' + "x" * size + '"}\n',
        encoding="utf-8",
    )
    assert spec.input.path.stat().st_size > size
    # Even referenced configuration documents must stay unopened.
    rubric = tmp_path / "rubric.json"
    assert spec.rubric is not None
    rubric.write_text(spec.rubric.model_dump_json(), encoding="utf-8")
    config = tmp_path / "run.json"
    config.write_text(
        json.dumps(
            spec.model_dump(mode="json", exclude_unset=True) | {"rubric": str(rubric)}
        ),
        encoding="utf-8",
    )
    report = _preview(
        config, "--item-id", "001", status=2, private="synthetic-oversized-source"
    )
    assert report["error"]["category"] == "unsupported_capability"
    message = report["error"]["message"]
    assert "full Batch verification has no preview read bound" in message
    assert report["data"] == {}

    path_open = Path.open

    def open_config_only(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[Any]:
        assert path == config.resolve()
        return path_open(path, mode, buffering, encoding, errors, newline)

    def reject_artifact_access(*args: Any, **kwargs: Any) -> None:
        pytest.fail("disabled Gemini Batch preview attempted to access an artifact")

    monkeypatch.setattr(Path, "open", open_config_only)
    monkeypatch.setattr(ArtifactStore, "verify", reject_artifact_access)
    monkeypatch.setattr(ArtifactStore, "read", reject_artifact_access)
    with pytest.raises(LifecycleError) as error:
        preview_prepared_request(config, item_id="001")
    assert (error.value.category, str(error.value)) == (
        "unsupported_capability",
        message,
    )


def _check_decisions_artifacts(
    config: Path, preview: dict[str, Any], store: Path
) -> None:
    run_id = preview["preparation_run_id"]
    with prepare_run(config, store=store, run_id=run_id) as frozen:
        assert isinstance(frozen, DecisionsPreparedRun)
        assert preview["wire_format"] == frozen.context().protocol
        for entry in preview["requests"]:
            attempt_id = entry["attempt_id"]
            receipt = frozen.transport_for_attempt(attempt_id)
            assert entry["request_uid"] == receipt.identity.request_uid
            assert entry["dependency_sha256"] == receipt.dependency_sha256
            assert entry["membership_sha256"] == receipt.membership_sha256
            assert entry["batch_member"] is None
            assert entry["output_format"] == "native_questions"
            assert entry["decisions"]["commitment_sha256"] == receipt.commitment_sha256
            assert entry["decisions"]["questions"] == [
                question.model_dump(mode="json") for question in receipt.questions
            ]
            assert entry["decisions"]["shared_input"] == {
                "sha256": receipt.shared_input_sha256,
                "byte_length": receipt.shared_input_byte_length,
            }
            for name in ("prompt", "payload"):
                artifact = frozen.repository.get_artifact(
                    run_id, getattr(receipt, f"{name}_sha256")
                )
                raw = frozen.store.read(artifact)
                assert entry[name] == {
                    "sha256": bytes_digest(raw),
                    "byte_length": len(raw),
                }
                if name == "payload":
                    assert entry["payload_text"].encode("utf-8") == raw


@pytest.mark.parametrize("provider,endpoint,model", _DECISIONS)
def test_installed_decisions_maps_actual_ordinal_and_choice_partitions(
    tmp_path: Path, provider: str, endpoint: str, model: str
) -> None:
    rubric = _provider(
        native_spec(tmp_path / "rubric", maximum=2), provider, endpoint, model
    )
    config = _config(tmp_path / "rubric", rubric)
    preview = _preview(config, "--item-id", "000")["data"]
    assert preview["availability"] == "exact" and preview["provider"] == provider
    assert [
        [task["trait_id"] for task in entry["tasks"]] for entry in preview["requests"]
    ] == [["00", "01"], ["02"]]
    for entry in preview["requests"]:
        for question in entry["decisions"]["questions"]:
            assert question["scale_mapping"] == [
                {"label": "00", "numeric_value": 1},
                {"label": "01", "numeric_value": 2},
                {"label": "02", "numeric_value": 7},
            ]
            assert question["pair"] is None
        assert entry["decisions"]["choice_aliases"] is None
    by_trait = _preview(config, "--item-id", "000", "--trait", "02")["data"]
    assert by_trait["requests"] == [preview["requests"][1]]
    _check_decisions_artifacts(config, preview, tmp_path / "rubric-store")

    spec = _provider(pair_spec(tmp_path / "cj", maximum=2), provider, endpoint, model)
    spec = spec.model_copy(
        update={"execution": spec.execution.model_copy(update={"mode": "bulk_live"})}
    )
    config = _config(tmp_path / "cj", spec)
    comparison_reports: list[dict[str, Any]] = []
    orders: set[tuple[str, ...]] = set()
    for scheduled in list(project_presentation(presentation()))[:2]:
        selector = scheduled.members[1]
        comparison = _preview(config, "--pair-uid", selector.pair_uid)["data"]
        comparison_reports.append(comparison)
        assert comparison["mode"] == "bulk_live"
        (entry,) = comparison["requests"]
        info = entry["decisions"]
        assert info["source_presentation_id"] == scheduled.source_presentation_id
        assert info["presentation_id"] == scheduled.presentation_id
        assert [q["trait_id"] for q in info["questions"]] == ["01", "02"]
        assert all(
            q["pair"]["presented_order"] == selector.presented_order
            for q in info["questions"]
        )
        orders.add(tuple(selector.presented_order))
        assert all(
            q["pair"]["original_order"] == ["001", "002"] for q in info["questions"]
        )
        assert info["choice_aliases"] == ["essay_01", "essay_02"]
        body = json.loads(entry["payload_text"])
        first = info["questions"][0]["key"]
        choices = (
            [choice["value"] for choice in body["questions"][0]["choices"]]
            if provider == "openai"
            else list(body["questions"][first]["criteria"])
        )
        assert choices == info["choice_aliases"]
        assert all(q["scale_mapping"] == [] for q in info["questions"])
    assert orders == {("001", "002"), ("002", "001")}
    _check_decisions_artifacts(
        config,
        comparison_reports[0]
        | {"requests": [report["requests"][0] for report in comparison_reports]},
        tmp_path / "pair-store",
    )


@pytest.mark.parametrize(
    "marker",
    [
        "sk-syntheticpreviewmarker",
        "AIzaSyntheticPreviewMarker",
        "api_key=synthetic-preview-sentinel",
        "GEMINI_API_KEY=synthetic-preview-sentinel",
        "/tmp/synthetic path/user.txt",
        r"C:\Users\private\synthetic.txt",
        r"\\private\share\synthetic.txt",
        "//private/share/synthetic.txt",
    ],
)
def test_gemini_batch_rendered_preview_withholds_private_text(
    tmp_path: Path, marker: str
) -> None:
    spec = _native_batch(tmp_path)
    spec.input.path.write_text(
        json.dumps({"item_id": "001", "text": f"Synthetic input {marker}"}) + "\n",
        encoding="utf-8",
    )
    config = _config(tmp_path, spec)
    display = _preview(config, "--item-id", "001", rendered=True, private=marker)
    assert display["data"]["availability"] == "withheld"
    assert display["data"]["text"] == "[withheld]"


@pytest.mark.parametrize(
    "marker",
    [
        "`/synthetic/fixture/essay.txt`",
        r"`C:\Synthetic\Fixture\essay.txt`",
        "“/synthetic/fixture/essay.txt”",
        r"‘\\synthetic\fixture\essay.txt’",
    ],
)
def test_installed_preview_withholds_delimited_paths_and_exact_commitments(
    tmp_path: Path, marker: str
) -> None:
    batch_dir = tmp_path / "batch"
    batch = batch_preparation_case(batch_dir)
    spec = _provider(native_spec(tmp_path, traits=1), *_DECISIONS[2])
    record = json.dumps({"item_id": "001", "text": f"Synthetic input {marker}"}) + "\n"
    for path in (batch.input.path, spec.input.path):
        path.write_text(record, encoding="utf-8")
    config = _config(tmp_path, spec)
    with prepare_run(spec, store=tmp_path / "independent", run_id="preview") as frozen:
        assert isinstance(frozen, DecisionsPreparedRun)
        (dependency,) = frozen.iter_request_dependencies()
        attempt = frozen.repository.get_attempt_for_request(
            "preview", dependency.request.request_uid, attempt_number=1
        )
        assert attempt is not None
        receipt = frozen.transport_for_attempt(attempt.attempt_id)
        payload = frozen.repository.get_artifact("preview", receipt.payload_sha256)
        raw = frozen.store.read(payload).decode("utf-8")
        assert marker in json.loads(raw)["input"]

    report = _preview(config, "--item-id", "001", private=marker)
    assert report["data"]["availability"] == "withheld"
    assert report["data"]["requests"] == []
    serialized = json.dumps(report, ensure_ascii=False)
    assert "payload_text" not in serialized and json.dumps(raw) not in serialized
    for commitment in (
        receipt.prompt_sha256,
        receipt.payload_sha256,
        receipt.dependency_sha256,
        receipt.membership_sha256,
        receipt.commitment_sha256,
        receipt.shared_input_sha256,
    ):
        assert commitment not in serialized
    rendered = _preview(
        _config(batch_dir, batch), "--item-id", "001", rendered=True, private=marker
    )
    assert rendered["data"]["availability"] == "withheld"
    assert rendered["data"]["text"] == "[withheld]"


def test_installed_rendered_preview_rejects_gemini_v2_batch(tmp_path: Path) -> None:
    spec = batch_preparation_case(tmp_path)
    legacy = RunSpecV2.model_validate(
        spec.model_dump(exclude={"prompt", "account_scope"}) | {"schema_version": 2}
    )
    config = _config(tmp_path, legacy)
    report = _preview(config, "--item-id", "001", rendered=True, status=2)
    human = _console(
        tmp_path, "templates", "preview", "--config", str(config), "--item-id", "001"
    )
    assert report["error"]["category"] == "unsupported_capability"
    assert report["data"] == {}
    assert human.returncode == 2 and not human.stdout
    assert human.stderr.strip() == f"Error: {report['error']['message']}"


@pytest.mark.parametrize("rendered", [False, True])
@pytest.mark.parametrize(
    "field", ["strict_capabilities", "execution.tier", "rubric.traits.levels"]
)
def test_installed_openai_preview_rejects_local_incompatibilities(
    tmp_path: Path, rendered: bool, field: str
) -> None:
    spec = _provider(native_spec(tmp_path), *_DECISIONS[0]).model_dump()
    sentinel = "synthetic-preview-selection-value"
    if field == "strict_capabilities":
        spec[field] = True
    elif field == "execution.tier":
        spec["execution"]["tier"] = sentinel
    else:
        spec["rubric"]["traits"][0]["levels"] = [
            dict(label=f"{i:02d}", description=sentinel, numeric_value=i)
            for i in range(11)
        ]
    config = _config(tmp_path, RunSpecV4.model_validate(spec))
    report = _preview(
        config, "--item-id", "000", rendered=rendered, status=2, private=sentinel
    )
    assert report["error"]["category"] == "validation"
    assert field in report["error"]["message"]
    assert report["data"] == {}
    if rendered and field == "strict_capabilities":
        human = _console(
            tmp_path,
            "templates",
            "preview",
            "--config",
            str(config),
            "--item-id",
            "000",
        )
        assert human.returncode == 2 and not human.stdout
        assert human.stderr.strip() == f"Error: {report['error']['message']}"


def test_installed_prepared_preview_bounds_selection_before_body_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _provider(native_spec(tmp_path, traits=12, maximum=None), *_DECISIONS[2])
    text = "Synthetic wide selection. " + "x" * 210_000 + "雪"
    spec.input.path.write_text(
        json.dumps({"item_id": "000", "text": text}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    config = _config(tmp_path, spec)
    report = _preview(config, "--item-id", "000", status=2, private=text[:100])
    assert report["error"]["category"] == "validation"
    assert "--trait" in report["error"]["message"] and report["data"] == {}

    narrow = _preview(config, "--item-id", "000", "--trait", "00")["data"]
    assert narrow["availability"] == "exact"
    (entry,) = narrow["requests"]
    assert [task["trait_id"] for task in entry["tasks"]] == ["00"]
    assert (
        bytes_digest(entry["payload_text"].encode("utf-8"))
        == entry["payload"]["sha256"]
    )

    selected_digests = {entry[name]["sha256"] for name in ("prompt", "payload")}
    read = ArtifactStore.read

    def reject_body_read(store: ArtifactStore, identity: ArtifactIdentity) -> bytes:
        assert identity.sha256 not in selected_digests
        return read(store, identity)

    monkeypatch.setattr(ArtifactStore, "read", reject_body_read)
    with pytest.raises(LifecycleError, match="--trait"):
        preview_prepared_request(config, item_id="000")


def test_minimal_capture_missing_selector_and_unsupported_route(tmp_path: Path) -> None:
    minimal = pair_spec(tmp_path, maximum=2).model_copy(update={"capture": "minimal"})
    config = _config(tmp_path, _provider(minimal, *_DECISIONS[2]))
    pair = next(iter(project_presentation(presentation()))).members[0]
    report = _preview(config, "--pair-uid", pair.pair_uid)["data"]
    assert report["availability"] == "minimal_capture" and report["requests"] == []
    missing = _preview(config, "--pair-uid", "/private/synthetic-missing", status=2)
    assert missing["error"]["category"] == "not_found"
    assert "/private/synthetic-missing" not in json.dumps(missing)
    assert (
        _preview(config, "--item-id", "001", status=2)["error"]["category"]
        == "validation"
    )

    mock = native_spec(tmp_path / "mock")
    report = _preview(_config(tmp_path / "mock", mock), "--item-id", "000", status=2)
    assert (
        report["error"]["category"] == "unsupported_capability" and report["data"] == {}
    )
    spec = _native_batch(tmp_path / "live")
    live = spec.model_copy(
        update={"execution": spec.execution.model_copy(update={"mode": "live"})}
    )
    report = _preview(_config(tmp_path / "live", live), "--item-id", "001", status=2)
    assert (
        report["error"]["category"] == "unsupported_capability" and report["data"] == {}
    )


@pytest.mark.r_interop
def test_r_reads_installed_prepared_requests(tmp_path: Path) -> None:
    gemini = tmp_path / "batch"
    rubric = tmp_path / "rubric"
    cj = tmp_path / "cj"
    batch_report = _preview(
        _config(gemini, _native_batch(gemini)), "--item-id", "001", status=2
    )
    rubric_report = _preview(
        _config(rubric, _provider(native_spec(rubric, maximum=2), *_DECISIONS[0])),
        "--item-id",
        "000",
    )
    reversed_pair = next(
        p.members[0]
        for p in project_presentation(presentation())
        if p.members[0].presented_order == ["002", "001"]
    )
    pair_report = _preview(
        _config(cj, _provider(pair_spec(cj, maximum=2), *_DECISIONS[2])),
        "--pair-uid",
        reversed_pair.pair_uid,
    )
    bundle = tmp_path / "previews.json"
    bundle.write_text(
        json.dumps([batch_report, rubric_report, pair_report]), encoding="utf-8"
    )
    rscript = shutil.which("Rscript")
    assert rscript is not None, "required local Rscript is unavailable"
    consumed = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            reports <- jsonlite::fromJSON(commandArgs(TRUE)[[1]], simplifyVector = FALSE)
            batch <- reports[[1]]
            stopifnot(identical(batch$schema_version, 1L),
                      identical(batch$status, "error"),
                      identical(batch$error$category, "unsupported_capability"),
                      length(batch$data) == 0L)
            for (report in reports[-1]) {
                stopifnot(identical(report$schema_version, 1L),
                          identical(report$status, "ok"),
                          identical(report$data$prepared_request_preview_version, 1L),
                          identical(report$data$availability, "exact"))
                for (request in report$data$requests) {
                    stopifnot(nchar(enc2utf8(request$payload_text), type = "bytes")
                              == request$payload$byte_length)
                }
            }
            rubric <- reports[[2]]$data$requests
            scale <- rubric[[1]]$decisions$questions[[1]]$scale_mapping
            stopifnot(identical(length(rubric), 2L),
                      identical(rubric[[2]]$tasks[[1]]$item_id, "000"),
                      identical(rubric[[2]]$tasks[[1]]$trait_id, "02"),
                      identical(vapply(scale, `[[`, "", "label"), c("00", "01", "02")),
                      identical(vapply(scale, `[[`, 0.0, "numeric_value"), c(1, 2, 7)))
            cj <- reports[[3]]$data$requests[[1]]$decisions
            pair <- cj$questions[[1]]$pair
            stopifnot(identical(unlist(cj$choice_aliases), c("essay_01", "essay_02")),
                      identical(unlist(pair$original_order), c("001", "002")),
                      identical(unlist(pair$presented_order), c("002", "001")),
                      identical(length(cj$questions), 2L))
            """,
            str(bundle),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert consumed.returncode == 0, (consumed.stdout, consumed.stderr)
