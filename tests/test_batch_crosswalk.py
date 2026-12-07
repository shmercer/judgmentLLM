"""Prepared comparative identities through synthetic Batch, the console and R."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_native_batch import mock_fixture, service_counts

from judgmentllm import (
    BatchLimitsV1,
    BatchMockOptions,
    RetrySelection,
    export_batch_crosswalk,
    export_batch_provenance,
    get_batch_crosswalk,
    prepare_batch,
    resume_batch,
)
from judgmentllm.batch_models import BatchOccurrenceLink
from judgmentllm.execution import batch_crosswalk
from judgmentllm.lifecycle_models import LifecycleError
from judgmentllm.persistence.hashing import bytes_digest, canonical_bytes
from judgmentllm.persistence.models import IntegrityError
from judgmentllm.persistence.repository import ReadOnlyRepository, Repository
from judgmentllm.results import PairwiseResult

ORDERS = (("001", "002"), ("002", "001"), ("001", "002"))
UIDS = ("01", "02", "03")


def durable_files(store: Path) -> dict[Path, str]:
    return {
        path.relative_to(store): bytes_digest(path.read_bytes())
        for path in store.rglob("*")
        if path.is_file()
    }


def configuration(directory: Path) -> Path:
    def jsonl(name: str, rows: list[dict[str, object]]) -> str:
        path = directory / name
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return str(path)

    config = directory / "config.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "task_kind": "pairwise",
                "provider": "mock",
                "endpoint": "synthetic",
                "model": "batch-synthetic",
                "capture": "minimal",
                "execution": {"mode": "batch_native", "cache_policy": "off"},
                "criteria": [
                    {
                        "trait_id": "01",
                        "name": "Quality",
                        "description": "Compare quality.",
                    }
                ],
                "input": jsonl(
                    "responses.jsonl",
                    [
                        {"item_id": uid, "text": f"SYNTHETIC_TEXT_{uid}"}
                        for uid in ORDERS[0]
                    ],
                ),
                "pairs": jsonl(
                    "pairs.jsonl",
                    [
                        {
                            "pair_uid": uid,
                            "pair_id": "001",
                            "trait_id": "01",
                            "left_item_id": "001",
                            "right_item_id": "002",
                            "presented_order": order,
                            "repetition_index": 1 if uid == "03" else 0,
                        }
                        for uid, order in zip(UIDS, ORDERS, strict=True)
                    ],
                ),
            }
        ),
        encoding="utf-8",
    )
    return config


def test_batch_crosswalk_correlates_reordered_results_and_committed_retry(
    tmp_path: Path,
) -> None:
    config = configuration(tmp_path)
    store = tmp_path / "store"
    mock = mock_fixture(
        tmp_path,
        reverse_results=True,
        rows=[{"winner": "first"}, {"winner": "first"}, {"outcome": "invalid"}],
    )
    prepare_batch(config, store=store, run_id="001", mock=mock)
    original = get_batch_crosswalk("001", store=store)
    assert original.presentation_version == 2
    assert [row.pair_uid for row in original.rows] == list(UIDS)
    assert tuple(row.presented_order for row in original.rows) == ORDERS
    assert all(
        (row.pair_id, row.trait_id, row.original_order, row.attempt_number)
        == ("001", "01", ORDERS[0], 1)
        for row in original.rows
    )
    with ReadOnlyRepository(store) as repository:
        assert (
            original.source_manifest_sha256
            == repository.get_manifest("001").artifact.sha256
        )
        assert tuple(repository.iter_results("001")) == ()
    assert service_counts(store)["forwards"] == 0

    resume_batch("001", store=store, mock=mock)
    with ReadOnlyRepository(store) as repository:
        results = tuple(repository.iter_results("001"))
        member_by_attempt = dict(
            repository.connection.execute(
                "SELECT attempt_id,member_key FROM batch_member_receipts WHERE run_id='001'"
            )
        )
    assert (
        tuple(
            result.pair_uid for result in results if isinstance(result, PairwiseResult)
        )
        == UIDS[::-1]
    )
    by_key = {row.member_key: row for row in original.rows}
    assert len(by_key) == len({row.task_id for row in original.rows}) == 3
    assert (
        len({row.request_uid for row in original.rows})
        == len({row.attempt_id for row in original.rows})
        == 3
    )
    winners = {}
    for result in results:
        assert isinstance(result, PairwiseResult)
        link = by_key[member_by_attempt[result.attempt_id]]
        assert (result.task_id, result.request_uid, result.pair_uid) == (
            link.task_id,
            link.request_uid,
            link.pair_uid,
        )
        if result.status == "complete":
            # Both mock successes chose essay_01. The order selects the item.
            assert result.winner_id == link.presented_order[0]
            winners[link.pair_uid] = result.winner_id
        else:
            assert result.status == "invalid" and link.pair_uid == "03"
    assert winners == {"01": "001", "02": "002"}
    assert get_batch_crosswalk("001", store=store) == original
    audit = export_batch_provenance("001", store=store)
    bundle = audit.manifest.bundle_id
    original_file = export_batch_crosswalk("001", store=store, bundle_id=bundle)
    original_bytes = b"".join(canonical_bytes(row) + b"\n" for row in original.rows)
    assert original_file.audit is not None
    assert original_file.audit.bundle_id == bundle
    assert original_file.audit.cut == audit.manifest.cut
    assert original_file.audit.manifest_sha256 == bytes_digest(
        Path(audit.manifest_path).read_bytes()
    )
    assert Path(original_file.artifacts["crosswalk"]).read_bytes() == original_bytes

    repeated = original.rows[-1]
    retry = RetrySelection(task_ids=(repeated.task_id,), operation_id="synthetic-retry")

    def interrupt(stage: str, _: str) -> None:
        if stage == "after_batch_retry_attempt":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        resume_batch("001", store=store, mock=mock, retry=retry, _fault=interrupt)
    with ReadOnlyRepository(store) as repository:
        pending = repository.get_attempt_for_request(
            "001", repeated.request_uid, attempt_number=2
        )
        assert pending is not None and pending.authorization_id == retry.operation_id
    assert service_counts(store)["jobs"] == 1
    assert get_batch_crosswalk("001", store=store) == original
    assert export_batch_crosswalk("001", store=store).file == original_file.file

    resume_batch("001", store=store, mock=mock)
    recovered = get_batch_crosswalk("001", store=store)
    assert recovered.source_manifest_sha256 == original.source_manifest_sha256
    assert recovered.rows[:-1] == original.rows
    child = recovered.rows[-1]
    assert (child.attempt_id, child.attempt_number) == (pending.attempt_id, 2)
    assert child.member_key not in by_key and child.shard_id != repeated.shard_id
    assert child.model_dump(
        exclude={"attempt_id", "attempt_number", "member_key", "shard_id"}
    ) == repeated.model_dump(
        exclude={"attempt_id", "attempt_number", "member_key", "shard_id"}
    )
    resume_batch("001", store=store, mock=mock)
    assert service_counts(store)["jobs"] == 2
    assert get_batch_crosswalk("001", store=store) == recovered
    current = export_batch_crosswalk("001", store=store)
    assert current.row_count == 4 and current.audit is None
    assert current.source_manifest_sha256 == original_file.source_manifest_sha256
    assert Path(current.artifacts["crosswalk"]).read_bytes() == (
        original_bytes + canonical_bytes(child) + b"\n"
    )
    before = durable_files(store)
    assert export_batch_crosswalk("001", store=store, bundle_id=bundle) == original_file
    assert durable_files(store) == before

    # A valid audit manifest under the wrong immutable reference must fail.
    wrong_id = "f" * 64
    wrong_path = Path(audit.manifest_path).with_name(f"{wrong_id}.json")
    shutil.copyfile(audit.manifest_path, wrong_path)
    before = durable_files(store)
    with pytest.raises(LifecycleError, match="integrity"):
        export_batch_crosswalk("001", store=store, bundle_id=wrong_id)
    assert durable_files(store) == before

    # Corrupt the saved membership companion without changing its metadata.
    members = next(
        file for file in audit.manifest.files if file.name == "members.jsonl"
    )
    with ReadOnlyRepository(store, preserve_files=True) as repository:
        directory = repository.run_directory("001")
    assert members.artifact.relative_path is not None
    with (directory / members.artifact.relative_path).open("ab") as stream:
        stream.write(b"\n")
    before = durable_files(store)
    with pytest.raises(LifecycleError, match="integrity"):
        export_batch_crosswalk("001", store=store, bundle_id=bundle)
    assert durable_files(store) == before


def test_batch_crosswalk_rejects_changed_sealed_pair_index(tmp_path: Path) -> None:
    store = tmp_path / "store"
    prepare_batch(configuration(tmp_path), store=store, run_id="001")
    with Repository(store) as repository:
        trigger = repository.connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='input_records_no_update'"
        ).fetchone()[0]
        repository.connection.execute("DROP TRIGGER input_records_no_update")
        repository.connection.execute(
            "UPDATE input_records SET structural_json=json_set(structural_json, '$.presented_order', json('[\"002\",\"001\"]')) "
            "WHERE run_id='001' AND record_kind='pair' AND record_id='01'"
        )
        repository.connection.execute(trigger)
    with pytest.raises(LifecycleError, match="integrity"):
        get_batch_crosswalk("001", store=store)
    before = durable_files(store)
    with pytest.raises(LifecycleError, match="integrity"):
        export_batch_crosswalk("001", store=store)
    assert durable_files(store) == before


@pytest.mark.parametrize("field", ["shard_id", "ordinal"])
def test_batch_crosswalk_rejects_mismatched_shard_registration(
    tmp_path: Path, field: str
) -> None:
    store = tmp_path / "store"
    prepare_batch(
        configuration(tmp_path),
        store=store,
        run_id="001",
        mock=BatchMockOptions(limits=BatchLimitsV1(max_members=1)),
    )
    original = get_batch_crosswalk("001", store=store)
    assert len(original.rows) == len(UIDS)
    # The file writer has staged earlier rows when it reaches this shard.
    shard_id = original.rows[-1].shard_id
    with Repository(store) as repository, repository.transaction():
        connection = repository.connection
        trigger = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name='batch_preparations_immutable_update'"
        ).fetchone()[0]
        connection.execute("DROP TRIGGER batch_preparations_immutable_update")
        # Change only the registration fields. The receipt and seal stay intact.
        if field == "shard_id":
            connection.execute(
                "INSERT INTO batches(run_id,batch_uid,provider,mode,membership_sha256,created_at) "
                "SELECT run_id,'other-shard',provider,mode,membership_sha256,created_at "
                "FROM batches WHERE run_id='001' AND batch_uid=?",
                (shard_id,),
            )
            connection.execute(
                "UPDATE batch_preparations SET shard_id='other-shard' "
                "WHERE run_id='001' AND shard_id=?",
                (shard_id,),
            )
        else:
            connection.execute(
                "UPDATE batch_preparations SET ordinal=ordinal+1 "
                "WHERE run_id='001' AND shard_id=?",
                (shard_id,),
            )
        connection.execute(trigger)
    with pytest.raises(LifecycleError, match="integrity"):
        get_batch_crosswalk("001", store=store)
    before = durable_files(store)
    with pytest.raises(LifecycleError, match="integrity"):
        export_batch_crosswalk("001", store=store)
    assert durable_files(store) == before


def test_file_crosswalk_interruption_leaves_no_published_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    prepare_batch(configuration(tmp_path), store=store, run_id="001")
    expected = get_batch_crosswalk("001", store=store)
    before = durable_files(store)
    original = batch_crosswalk.iter_batch_crosswalk

    def interrupted(*args: object, **kwargs: object) -> Iterator[BatchOccurrenceLink]:
        yield expected.rows[0]
        raise KeyboardInterrupt

    monkeypatch.setattr(batch_crosswalk, "iter_batch_crosswalk", interrupted)
    with pytest.raises(KeyboardInterrupt):
        export_batch_crosswalk("001", store=store)
    assert durable_files(store) == before
    monkeypatch.setattr(batch_crosswalk, "iter_batch_crosswalk", original)
    report = export_batch_crosswalk("001", store=store)
    path = Path(report.artifacts["crosswalk"])
    assert path.read_bytes() == b"".join(
        canonical_bytes(row) + b"\n" for row in expected.rows
    )
    assert report.source_manifest_sha256 == expected.source_manifest_sha256
    assert {
        key: value
        for key, value in durable_files(store).items()
        if key != path.relative_to(store)
    } == before


def test_file_crosswalk_rejects_run_directory_outside_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    prepare_batch(configuration(tmp_path), store=store, run_id="001")
    unrelated = tmp_path / "store-neighbor"
    unrelated.mkdir()
    before = durable_files(store)

    def unrelated_directory(repository: ReadOnlyRepository, run_id: str) -> Path:
        return unrelated

    monkeypatch.setattr(ReadOnlyRepository, "run_directory", unrelated_directory)

    with pytest.raises(IntegrityError, match="run directory is outside"):
        batch_crosswalk.publish_batch_crosswalk("001", store.resolve(), bundle_id=None)

    assert list(unrelated.iterdir()) == []
    assert durable_files(store) == before


@pytest.mark.r_interop
def test_installed_oversized_file_crosswalk_at_empty_cut(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    store = tmp_path / "store"
    # Cross 8 MiB in three R pages with a shared display ID and short occurrence IDs.
    total = 1_025
    pair_id = "P" * 8_400
    with (tmp_path / "pairs.jsonl").open("w", encoding="utf-8") as stream:
        for index in range(total):
            stream.write(
                json.dumps(
                    {
                        "pair_uid": f"{index + 1:06d}",
                        "pair_id": pair_id,
                        "trait_id": "01",
                        "left_item_id": "001",
                        "right_item_id": "002",
                        "presented_order": ORDERS[index % 3],
                        "repetition_index": index // 2,
                        "is_reversal": index % 3 == 1,
                    }
                )
                + "\n"
            )
    console = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    rscript = shutil.which("Rscript")
    assert console.is_file() and rscript is not None
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "R_LIBS", "R_LIBS_USER", "R_LIBS_SITE")
        if key in os.environ
    }
    home = tmp_path / "empty-home"
    home.mkdir()
    env.update(HOME=str(home), USERPROFILE=str(home), PYTHONDONTWRITEBYTECODE="1")

    def cli(*args: str) -> bytes:
        completed = subprocess.run(
            [str(console), *args, "--run", "001", "--store", str(store), "--json"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            timeout=300,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr.decode(errors="replace")
        assert completed.stderr == b"" and len(completed.stdout.splitlines()) == 1
        return completed.stdout

    prepared = json.loads(cli("batch", "prepare", "--config", str(config)))
    seal = prepared["data"]["source_manifest_sha256"]
    assert service_counts(store) == {"forwards": 0, "jobs": 0, "cancelled": 0}
    for name in ("config.json", "responses.jsonl", "pairs.jsonl"):
        (tmp_path / name).unlink()
    (store / "mock-batch-service.sqlite3").unlink()
    audit = json.loads(cli("results", "provenance"))
    cut = audit["data"]["manifest"]["cut"]
    bundle = audit["data"]["manifest"]["bundle_id"]
    assert cut["source_manifest_sha256"] == seal
    assert cut["result_high_water_mark"] == cut["member_receipt_count"] == 0

    stdout = cli("batch", "crosswalk", "--file", "--bundle-id", bundle)
    assert len(stdout) < 4096
    report = json.loads(stdout)
    data = report["data"]
    assert "rows" not in data
    assert data["audit"]["cut"] == cut
    manifest = Path(audit["data"]["manifest_path"])
    assert data["audit"]["manifest_sha256"] == bytes_digest(manifest.read_bytes())
    path = Path(report["artifacts"]["crosswalk"])
    assert path.stat().st_size == data["file"]["byte_length"] > 8 * 1024**2
    with path.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest() == data["file"]["sha256"]
        )
    assert path.name == data["file"]["sha256"]
    assert not (store / "mock-batch-service.sqlite3").exists()

    control = tmp_path / "crosswalk-control.json"
    control.write_bytes(stdout)
    completed = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            args <- commandArgs(trailingOnly = TRUE)
            report <- jsonlite::fromJSON(args[[1]])
            d <- report$data
            stopifnot(report$schema_version == 1, report$command == "batch crosswalk",
                report$status == "ok", identical(report$run_id, "001"),
                d$crosswalk_file_version == 1, d$presentation_version == 2,
                identical(d$row_schema, "batch-occurrence-link-v1"),
                identical(d$source_manifest_sha256, args[[2]]),
                identical(d$audit$bundle_id, args[[3]]),
                d$audit$cut$result_high_water_mark == 0,
                file.size(report$artifacts$crosswalk) == d$file$byte_length)
            n <- 0L
            ids <- list()
            handle <- function(x) {
                i <- n + seq_len(nrow(x))
                rev <- (i - 1L) %% 3L == 1L
                stopifnot(identical(x$pair_uid, sprintf("%06d", i)),
                    identical(x$pair_id, rep(args[[5]], length(i))),
                    all(x$trait_id == "01"),
                    all(x$attempt_number == 1),
                    identical(x$original_order, rep(list(c("001", "002")), length(i))),
                    identical(vapply(x$presented_order, `[[`, "", 1L),
                        ifelse(rev, "002", "001")),
                    identical(vapply(x$presented_order, `[[`, "", 2L),
                        ifelse(rev, "001", "002")))
                ids[[length(ids) + 1L]] <<- x[c("task_id", "request_uid",
                    "attempt_id", "member_key")]
                n <<- n + nrow(x)
            }
            jsonlite::stream_in(file(report$artifacts$crosswalk),
                handler = handle, pagesize = 512, verbose = FALSE)
            stopifnot(n == d$row_count, n == as.integer(args[[4]]), length(ids) >= 3L,
                all(vapply(do.call(rbind, ids), anyDuplicated, 0L) == 0L))
            """,
            str(control),
            seal,
            bundle,
            str(total),
            pair_id,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")


@pytest.mark.r_interop
def test_installed_batch_crosswalk_at_zero_results(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    store = tmp_path / "store"
    console = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    rscript = shutil.which("Rscript")
    assert console.is_file() and rscript is not None
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "SYSTEMROOT",
            "LANG",
            "LC_ALL",
            "R_LIBS",
            "R_LIBS_USER",
            "R_LIBS_SITE",
        )
        if key in os.environ
    }
    env.update(
        HOME=str(tmp_path), USERPROFILE=str(tmp_path), PYTHONDONTWRITEBYTECODE="1"
    )

    def cli(*args: str) -> bytes:
        completed = subprocess.run(
            [
                str(console),
                "batch",
                *args,
                "--run",
                "001",
                "--store",
                str(store),
                "--json",
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr.decode(errors="replace")
        assert completed.stderr == b"" and len(completed.stdout.splitlines()) == 1
        return completed.stdout

    cli("prepare", "--config", str(config))
    for name in (
        "config.json",
        "responses.jsonl",
        "pairs.jsonl",
        "mock-batch-service.sqlite3",
    ):
        (
            tmp_path / name if name != "mock-batch-service.sqlite3" else store / name
        ).unlink()
    stdout = cli("crosswalk")
    assert b"SYNTHETIC_TEXT" not in stdout
    output = tmp_path / "crosswalk.json"
    output.write_bytes(stdout)
    with ReadOnlyRepository(store) as repository:
        seal = repository.get_manifest("001").artifact.sha256
        assert tuple(repository.iter_results("001")) == ()
        assert (
            repository.connection.execute(
                "SELECT count(*) FROM submissions"
            ).fetchone()[0]
            == 0
        )
    completed = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            args <- commandArgs(trailingOnly = TRUE)
            report <- jsonlite::fromJSON(args[[1]])
            d <- report$data
            x <- d$rows
            stopifnot(report$schema_version == 1, report$command == "batch crosswalk",
                report$status == "ok", identical(report$run_id, "001"),
                d$crosswalk_version == 1, d$presentation_version == 2,
                identical(d$source_manifest_sha256, args[[2]]),
                identical(x$pair_uid, c("01", "02", "03")),
                identical(x$trait_id, rep("01", 3)),
                identical(x$original_order, rep(list(c("001", "002")), 3)),
                identical(vapply(x$presented_order, `[[`, "", 1L), c("001", "002", "001")),
                all(x$attempt_number == 1), anyDuplicated(x$task_id) == 0,
                anyDuplicated(x$request_uid) == 0, anyDuplicated(x$attempt_id) == 0,
                anyDuplicated(x$member_key) == 0)
        """,
            str(output),
            seal,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")


@pytest.mark.r_interop
def test_installed_batch_status_reports_exact_preparation_seal(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    original = tmp_path / "original-store"
    other = tmp_path / "other-store"
    console = Path(sys.executable).with_name(
        "judgmentllm.exe" if os.name == "nt" else "judgmentllm"
    )
    rscript = shutil.which("Rscript")
    assert console.is_file() and rscript is not None
    home = tmp_path / "empty-home"
    home.mkdir()
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "SYSTEMROOT",
            "LANG",
            "LC_ALL",
            "R_LIBS",
            "R_LIBS_USER",
            "R_LIBS_SITE",
        )
        if key in os.environ
    }
    env.update(HOME=str(home), USERPROFILE=str(home), PYTHONDONTWRITEBYTECODE="1")

    def cli(store: Path, *args: str) -> bytes:
        completed = subprocess.run(
            [str(console), *args, "--run", "001", "--store", str(store), "--json"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert completed.returncode == 0, (completed.stdout, completed.stderr)
        assert completed.stderr == b"" and len(completed.stdout.splitlines()) == 1
        assert b"SYNTHETIC_TEXT" not in completed.stdout
        return completed.stdout

    first = json.loads(cli(original, "batch", "prepare", "--config", str(config)))
    reference = tmp_path / "crosswalk.json"
    reference.write_bytes(cli(original, "batch", "crosswalk"))
    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        responses.read_text(encoding="utf-8").replace(
            "SYNTHETIC_TEXT", "SYNTHETIC_TEXT_REVISED"
        ),
        encoding="utf-8",
    )
    second = json.loads(cli(other, "batch", "prepare", "--config", str(config)))
    manifests = [Path(report["artifacts"]["manifest"]) for report in (first, second)]
    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in manifests]
    assert (
        json.loads(reference.read_bytes())["data"]["source_manifest_sha256"]
        == digests[0]
    )
    assert digests[0] != digests[1]
    for store in (original, other):
        assert service_counts(store) == {"forwards": 0, "jobs": 0, "cancelled": 0}
        (store / "mock-batch-service.sqlite3").unlink()
    for path in (config, responses, tmp_path / "pairs.jsonl"):
        path.unlink()

    pending = tmp_path / "pending.json"
    pending.write_bytes(cli(original, "batch", "status"))
    other_pending = tmp_path / "other-pending.json"
    other_pending.write_bytes(cli(other, "batch", "status"))
    cli(original, "runs", "cancel")
    stopped = tmp_path / "stopped.json"
    stopped.write_bytes(cli(original, "batch", "status"))
    assert [
        hashlib.sha256(path.read_bytes()).hexdigest() for path in manifests
    ] == digests

    completed = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            """
            args <- commandArgs(trailingOnly = TRUE)
            saved <- jsonlite::fromJSON(args[[1]])$data[["source_manifest_sha256"]]
            check <- function(path, state, stopped) {
                x <- jsonlite::fromJSON(path)
                stopifnot(x$schema_version == 1, x$command == "batch status",
                    x$status == "ok", identical(x$run_id, "001"),
                    x$run_status == state, x$data$batch$accepted_jobs == 0,
                    identical(x$data$batch$local_stop, stopped),
                    identical(x$data$batch$cancel_all, FALSE))
                x$data[["source_manifest_sha256"]]
            }
            stopifnot(identical(check(args[[2]], "submitted", FALSE), saved),
                identical(check(args[[3]], "submitted", FALSE), args[[5]]),
                !identical(args[[5]], saved),
                identical(check(args[[4]], "cancelled", TRUE), saved))
        """,
            str(reference),
            str(pending),
            str(other_pending),
            str(stopped),
            digests[1],
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
