"""Install an exact R archive, then run the synthetic managed R witnesses offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pwd
import runpy
import shlex
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import cast

from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_repository import AuthorityRepository
from judgmentllm.persistence.models import ArtifactIdentity
from judgmentllm.providers.ledger import MockAcceptanceLedger

HERE = Path(__file__).resolve().parent
# The action uses Python isolated mode, so do not rely on its import path.
_SHARDS = runpy.run_path(str(HERE / "shards.py"))
witness_plan = cast(Callable[..., list[tuple[str, str]]], _SHARDS["witness_plan"])
selected = cast(Callable[[list[tuple[str, str]], str], list[str]], _SHARDS["selected"])
scheduling_cases = cast(
    Callable[[str | None, bool], list[tuple[str, bool, str | None]]],
    _SHARDS["scheduling_cases"],
)


def sample_batch_storage(store: Path, report: Path, done: threading.Event) -> None:
    """Observe file lengths without opening the active managed database."""
    started = time.monotonic()

    def size(name: str) -> int:
        try:
            return (store / name).stat().st_size
        except FileNotFoundError:
            return 0

    with report.open("a", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream)
        while True:
            writer.writerow(
                (
                    time.monotonic() - started,
                    size("authority.sqlite3"),
                    size("authority.sqlite3-wal"),
                )
            )
            stream.flush()
            if done.wait(1):
                writer.writerow(
                    (
                        time.monotonic() - started,
                        size("authority.sqlite3"),
                        size("authority.sqlite3-wal"),
                    )
                )
                return


def verify_benchmark_capture(store: Path, capture: str, expected: int) -> str:
    """Reconcile all member capture flags and check representative stored bodies."""
    with ManagedCatalog(store).snapshot_session() as session:
        repository = AuthorityRepository(session)
        rows = repository.connection.execute(
            "SELECT run_id,record_json FROM batch_member_receipts ORDER BY run_id,attempt_id"
        )
        runs: set[str] = set()
        count = 0
        for run_id, raw in rows:
            runs.add(run_id)
            receipt = json.loads(raw)
            retained = ArtifactIdentity.model_validate(receipt["retained"])
            assert receipt["capture"] == capture
            assert (retained.relative_path is not None) == (capture == "full")
            if count < 16:
                if capture == "full":
                    body = repository.read_retained_artifact(
                        run_id, retained, max_bytes=retained.byte_length
                    )
                    assert hashlib.sha256(body).hexdigest() == retained.sha256
                else:
                    assert (
                        repository.connection.execute(
                            "SELECT 1 FROM authority_objects WHERE sha256=?",
                            (retained.sha256,),
                        ).fetchone()
                        is None
                    )
            count += 1
        assert count == expected
    (run_id,) = runs
    return run_id


def write_benchmark_progress(
    store: Path, run_id: str, expected: int, report: Path
) -> None:
    """Summarize admitted observations after collection without sampling the live catalog."""
    with (
        ManagedCatalog(store).snapshot_session() as session,
        report.open("x", encoding="ascii", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(("observations", "local_invocation", "observation_timestamp"))
        rows = session.connection.execute(
            "SELECT owner_token,occurred_at FROM events "
            "WHERE run_id=? AND kind='observation_recorded' ORDER BY event_seq",
            (run_id,),
        )
        owners: dict[str, int] = {}
        count = 0
        interval = max(1, expected // 10)
        for count, (owner, stamp) in enumerate(rows, 1):
            ordinal = owners.setdefault(owner, len(owners) + 1)
            if count in (1, expected) or count % interval == 0:
                writer.writerow((count, ordinal, stamp))
        assert count == expected


def launcher(stage: Path, source: Path, mode: str, root: Path) -> Path:
    path = root / mode / "judgmentllm"
    path.parent.mkdir()
    command = shlex.join(
        [
            sys.executable,
            "-IB",
            str(HERE / "fixture.py"),
            str(stage / "backend/bin/judgmentllm"),
            str(source),
            str(root),
            mode,
        ]
    )
    path.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    path.chmod(0o700)
    return path


def execute(
    *args: str | Path, cwd: Path, env: dict[str, str], timeout: int = 180
) -> None:
    start = time.monotonic()
    print("Starting", *args, flush=True)
    subprocess.run(args, cwd=cwd, env=env, check=True, timeout=timeout)
    print(f"Passed in {time.monotonic() - start:.1f}s", flush=True)


def generative_witnesses(
    package: str,
    stage: Path,
    source: Path,
    scratch: Path,
    rscript: str,
    env: dict[str, str],
    *,
    require_current_workflows: bool = False,
    execution_controls: bool = False,
) -> None:
    driver = scratch / "generative-witness.R"
    driver.write_bytes((HERE / "generative.R").read_bytes())
    routes = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GOOGLE_API_KEY",
    }
    cases = [
        ("openai", "live", "one-call"),
        ("anthropic", "bulk_live", "resume"),
        ("gemini", "live", "resume"),
        ("openai", "live", "lose-response"),
    ]
    if package == "rubricLLM" or execution_controls:
        cases.append(("openai", "live", "stop"))
    if package == "pairwiseLLM" and execution_controls:
        cases.append(("anthropic", "bulk_live", "stop"))

    def run_case(provider: str, mode: str, exercise: str) -> None:
        work = scratch / f"generative-{provider}-{exercise}"
        work.mkdir()
        fixture = launcher(stage, source, "generative", work)
        log = work / "generative-wire.jsonl"
        if exercise in {"one-call", "lose-response"}:
            (work / exercise).touch(exist_ok=False)

        def phase(name: str, *, key: str | None = None) -> None:
            local = {**env, "MANAGED_R_CONSOLE": str(fixture)}
            if require_current_workflows:
                local["MANAGED_R_REQUIRE_CURRENT"] = "true"
            if key is not None:
                local[routes[provider]] = key
            execute(
                rscript,
                "--vanilla",
                driver,
                package,
                name,
                provider,
                mode,
                cwd=work,
                env=local,
            )

        def events(event: str) -> list[dict[str, str | int]]:
            return [
                row
                for line in log.read_text(encoding="ascii").splitlines()
                if (row := json.loads(line))["event"] == event
            ]

        phase("prepare")
        assert not log.exists()
        expected = (work / "expected-wire.txt").read_text(encoding="ascii").splitlines()
        if exercise == "stop":
            phase("stop")
            assert not log.exists()
            return
        if exercise == "resume" and mode == "bulk_live":
            phase("zero")
            assert not log.exists()
            overlap_marker = work / "concurrent-checkpoint"
            overlap_marker.touch(exist_ok=False)
            phase("checkpoint", key="synthetic-managed-r-generative")
            overlap_marker.unlink()
            before_continue = log.read_bytes()
            assert len(events("send")) == 2
            assert max(int(row["active"]) for row in events("send")) == 2
            phase("partial")
            phase("wrong-key", key="synthetic-managed-r-wrong")
            assert log.read_bytes() == before_continue
        if exercise == "lose-response":
            phase("interrupt", key="synthetic-managed-r-generative")
            at_interruption = log.read_bytes()
            assert len(events("send")) == len(events("lost")) == 1
            assert not events("end")
            phase("hold", key="synthetic-managed-r-generative")
            assert log.read_bytes() == at_interruption
            assert [row["sha256"] for row in events("send")] == expected
            return
        phase(
            "launch" if exercise == "one-call" else "resume",
            key="synthetic-managed-r-generative",
        )
        sends = events("send")
        assert len(sends) == len(events("end")) == len(expected)
        assert Counter(row["sha256"] for row in sends) == Counter(expected)
        before_reopen = log.read_bytes()
        phase("reopen")
        assert log.read_bytes() == before_reopen

    for provider, mode, exercise in cases:
        run_case(provider, mode, exercise)


def native_batch_retry_witness(
    package: str,
    stage: Path,
    source: Path,
    scratch: Path,
    rscript: str,
    env: dict[str, str],
    *,
    provider: str = "gemini",
    automatic: bool = False,
) -> None:
    # Require inherited isolation even when this witness is run outside CI.
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family):
                raise RuntimeError(
                    "Native Batch retry witnesses require IP socket isolation."
                )
        except PermissionError:
            pass

    mode = f"{provider}-automatic" if automatic else provider
    work = scratch / f"native-batch-retry-{mode}"
    work.mkdir(mode=0o700)
    (work / "native-batch-retry").touch()
    (work / "scheduled-provider").write_text(provider + "\n", encoding="ascii")
    console = launcher(stage, source, "batch-scheduling", work)
    fixture = runpy.run_path(str(source / "scripts" / f"{provider}_batch_fixture.py"))
    service = fixture["Service"](
        work if provider == "gemini" else work / "service.sqlite"
    )
    comparative = package == "pairwiseLLM"
    if provider == "gemini":
        for name, value in {
            "study_prepare": True,
            "study_pure_success": True,
            "configured_media_chunks": True,
            "shards": 3,
            "model": "models/gemini-3.5-flash-lite",
            "pairwise": comparative,
            "study_failure_count": 2,
        }.items():
            service.set(name, value)
        if automatic:
            service.set("study_failure_code", 14, 0)
            service.set("hold_job", True, 1)
        key = {"GEMINI_API_KEY": "synthetic-gemini-developer-original"}
        create = "create"
        events = service.calls
    elif provider == "openai":
        service.set("initial_status", "expired")
        service.set(
            "scheduling_output",
            json.dumps(
                {"winner_id": "essay_01"}
                if comparative
                else {
                    "scores": [
                        {"trait_id": trait, "category_label": "middle"}
                        for trait in ("01", "02")
                    ]
                }
            ),
        )
        key = {"OPENAI_API_KEY": "synthetic-batch-key"}
        create = ("POST", "/v1/batches")
        events = service.events
    else:
        service.set("pairwise", comparative)
        service.set("status", "ended")
        service.set("first_result", "server_error")
        service.set("expire_original_positions", [1])
        key = {"ANTHROPIC_API_KEY": "synthetic-anthropic-original"}
        create = ("POST", "/v1/messages/batches")
        events = service.events
    driver = HERE / "batch-scheduling.R"
    local = dict(env, MANAGED_R_CONSOLE=str(console))

    def phase(name: str, *, with_key: bool = False) -> None:
        execute(
            rscript,
            "--vanilla",
            driver,
            package,
            name,
            provider,
            cwd=work,
            env=dict(local, **key) if with_key else local,
            timeout=180,
        )

    phase("prepare")
    assert not events()
    phase("original", with_key=True)
    before_inspect = events()
    assert before_inspect.count(create) == 1
    if automatic:
        phase("automatic-start", with_key=True)
        assert events().count(create) == 2
        service.set("hold_job", False, 1)
        phase("automatic-resume", with_key=True)
        assert events().count(create) == 2
        completed = events()
        phase("automatic-outcome")
        assert events() == completed
        return
    phase("inspect")
    assert events() == before_inspect
    phase("retry", with_key=True)
    before_reopen = events()
    assert before_reopen.count(create) == 3
    if provider == "gemini":
        assert before_reopen.count("finalize") == 3
    phase("reopen")
    assert events() == before_reopen


def batch_scheduling_witnesses(
    package: str,
    stage: Path,
    source: Path,
    scratch: Path,
    rscript: str,
    env: dict[str, str],
    *,
    study_scale: str | None = None,
    benchmark_requests: int | None = None,
    benchmark_capture: str = "full",
    execution_controls: bool = False,
    provider_filter: str | None = None,
) -> None:
    driver = scratch / "batch-scheduling.R"
    driver.write_bytes((HERE / "batch-scheduling.R").read_bytes())
    output = (
        {
            "scores": [
                {"trait_id": trait, "category_label": "middle"}
                for trait in ("01", "02")
            ]
        }
        if package == "rubricLLM"
        else {"winner_id": "essay_01"}
    )
    providers = {
        "openai": ("OPENAI_API_KEY", "synthetic-batch-key", ("POST", "/v1/batches")),
        "anthropic": (
            "ANTHROPIC_API_KEY",
            "synthetic-anthropic-original",
            ("POST", "/v1/messages/batches"),
        ),
        "gemini": ("GOOGLE_API_KEY", "synthetic-gemini-developer-original", "create"),
    }

    def run_case(
        provider: str, *, limited: bool = False, control: str | None = None
    ) -> None:
        if benchmark_requests is None:
            expected_sizes = [5000, 5000, 1] if study_scale else [1, 1, 1]
        else:
            complete, remaining = divmod(benchmark_requests, 5000)
            expected_sizes = [5000] * complete
            if remaining:
                expected_sizes.append(remaining)
        job_count = len(expected_sizes)
        key_variable, key, create = providers[provider]
        suffix = (
            "-" + control if control is not None else "-capacity" if limited else ""
        )
        work = scratch / f"batch-scheduling-{provider}{suffix}"
        work.mkdir()
        if limited:
            (work / "explicit-capacity").touch()
        if study_scale:
            (work / "study-scale").touch()
        if benchmark_requests is not None:
            (work / "benchmark-requests").write_text(
                str(benchmark_requests), encoding="ascii"
            )
            (work / "benchmark-capture").write_text(benchmark_capture, encoding="ascii")
            (work / "benchmark-jobs").write_text(str(job_count), encoding="ascii")
        (work / "scheduled-provider").write_text(provider + "\n", encoding="ascii")
        console = launcher(stage, source, "batch-scheduling", work)
        fixture = runpy.run_path(
            str(source / "scripts" / f"{provider}_batch_fixture.py")
        )
        service = fixture["Service"](
            work if provider == "gemini" else work / "service.sqlite"
        )
        if provider == "gemini":
            for name, value in {
                "study_prepare": True,
                "study_pure_success": True,
                "shards": job_count,
                "model": "models/gemini-3.5-flash-lite",
                "pairwise": package == "pairwiseLLM",
            }.items():
                service.set(name, value)
            for slot in range(job_count):
                service.set("hold_job", True, slot)
            events = service.calls
        elif provider == "openai":
            service.set("initial_status", "in_progress")
            service.set("scheduling_output", json.dumps(output))
            events = service.events
        else:
            service.set("status", "in_progress")
            service.set("message_override", json.dumps(output))
            events = service.events

        def phase(name: str, *, with_key: bool = False) -> None:
            local = {**env, "MANAGED_R_CONSOLE": str(console)}
            if with_key:
                local[key_variable] = key
            measure = ()
            if study_scale and sys.platform == "linux":
                measure = (
                    "/usr/bin/time",
                    "-f",
                    "Peak child RSS %M KiB; wall %e s; user CPU %U s; system CPU %S s",
                )
            elif study_scale and sys.platform == "darwin":
                measure = ("/usr/bin/time", "-l")
            timeout = 2100 if study_scale else 180
            if benchmark_requests is not None and benchmark_requests > 10_001:
                # Allow for large preparation and import outside the provider wait.
                timeout = 10_800 if name != "collect" else 3600
            execute(
                *measure,
                rscript,
                "--vanilla",
                driver,
                package,
                name,
                provider,
                cwd=work,
                env=local,
                timeout=timeout,
            )

        phase("prepare")
        assert not events()
        if control == "local-stop":
            phase("stop-local")
            phase("stop-local")
            phase("collect-stopped")
            phase("reopen-stopped")
            assert not events()
            return
        if control == "uncertain-stop":
            (work / "lose-first-create").touch()
            phase("submit-uncertain", with_key=True)
            writes = events()
            assert (work / "lost-first-create").is_file() and writes.count(create) == 1
            phase("stop-local")
            phase("collect-stopped")
            phase("reopen-stopped")
            assert writes == events()
            return
        phase("submit", with_key=True)
        if control == "provider-cancel":
            assert events().count(create) == job_count
            if provider == "gemini":
                before = events()
                phase("cancel-unavailable")
                phase("stop-local")
                assert events() == before
                for slot in range(job_count):
                    service.set("hold_job", False, slot)
            else:
                if provider == "anthropic":
                    service.set("status_by_job", {"3": "ended"})
                phase("cancel-originals", with_key=True)
                phase("cancel-originals", with_key=True)
                cancels = [
                    path
                    for method, path in events()
                    if method == "POST" and path.endswith("/cancel")
                ]
                assert (
                    len(cancels)
                    == len(set(cancels))
                    == (job_count - 1 if provider == "anthropic" else job_count)
                )
                if provider == "anthropic":
                    service.set("status", "ended")
            phase("collect-stopped", with_key=True)
            before = events()
            phase("reopen-stopped")
            assert events() == before and events().count(create) == job_count
            return
        expected_outstanding = 2 if limited else job_count
        assert events().count(create) == expected_outstanding
        if benchmark_requests is None:
            phase("pending", with_key=True)
            assert events().count(create) == expected_outstanding
        if benchmark_requests is not None:
            if provider == "gemini":
                for slot in range(job_count):
                    service.set("hold_job", False, slot)
            elif provider == "openai":
                with service.connect() as db:
                    db.execute(
                        "UPDATE jobs SET body=json_set(body,'$.status','completed')"
                    )
            else:
                service.set("status", "ended")
        elif study_scale:
            if provider == "gemini":
                assert "media" not in events()
                service.set("hold_job", False, 2)
            elif provider == "openai":
                assert not any(path.endswith("/content") for _, path in events())
                with service.connect() as db:
                    db.execute(
                        "UPDATE jobs SET body=json_set(body,'$.status','completed') WHERE id='batch_3'"
                    )
            else:
                assert not any(path.endswith("/results") for _, path in events())
                service.set("status_by_job", {"3": "ended"})
            phase("third-finished", with_key=True)
            assert events().count(create) == 3
            (work / "interrupt-collection").touch()
            if provider == "gemini":
                for slot in (0, 1):
                    service.set("hold_job", False, slot)
            elif provider == "openai":
                with service.connect() as db:
                    db.execute(
                        "UPDATE jobs SET body=json_set(body,'$.status','completed')"
                    )
            else:
                service.set("status", "ended")
            phase("interrupt-collection", with_key=True)
            assert (work / "interrupted-collection").is_file()
            assert events().count(create) == 3
        elif provider == "gemini":
            assert "media" not in events()
            for slot in range(3):
                service.set("hold_job", False, slot)
        elif provider == "openai":
            assert not any(
                method == "GET" and "/content" in path for method, path in events()
            )
            with service.connect() as db:
                db.execute("UPDATE jobs SET body=json_set(body,'$.status','completed')")
        elif limited:
            service.set("status_by_job", {"2": "ended"})
            phase("capacity-freed", with_key=True)
            assert events().count(create) == 2
            phase("advance", with_key=True)
            assert events().count(create) == 3
            service.set("status", "ended")
        else:
            assert not any(path.endswith("/results") for _, path in events())
            service.set("status", "ended")
        passes = (
            10 if benchmark_requests is not None and benchmark_requests > 10_001 else 6
        )
        done = threading.Event()
        sampler = None
        if benchmark_requests is not None:
            sampler = threading.Thread(
                target=sample_batch_storage,
                args=(work / "batch-store", work / "benchmark-storage.csv", done),
            )
            sampler.start()
        collection_started = time.monotonic()
        try:
            for _ in range(passes if study_scale else 1):
                phase("collect", with_key=True)
                assert events().count(create) == job_count
                if not study_scale or (work / "study-scale-completed").is_file():
                    break
            else:
                raise RuntimeError(
                    "Study-scale collection exhausted its bounded public waits"
                )
        finally:
            phase_wall = time.monotonic() - collection_started
            if sampler is not None:
                done.set()
                sampler.join()
        if benchmark_requests is not None:
            with (work / "benchmark-collection.csv").open(
                encoding="ascii", newline=""
            ) as report:
                measurement = [
                    (float(seconds), int(count))
                    for seconds, count in csv.reader(report)
                ]
            assert measurement[-1][1] == benchmark_requests
            total = sum(seconds for seconds, _ in measurement)
            (work / "benchmark-timing.json").write_text(
                json.dumps(
                    {
                        "public_collection_seconds": total,
                        "collection_phase_seconds": phase_wall,
                    }
                )
                + "\n",
                encoding="ascii",
            )
            print(
                f"Full public R collection: {benchmark_requests} requests in "
                f"{total:.2f}s ({benchmark_requests / total:.3f} physical results/s).",
                flush=True,
            )
            print(
                f"Collection phase including local process transitions: {phase_wall:.2f}s"
            )
        before_reopen = events()
        assert before_reopen.count(create) == job_count
        if provider == "gemini":
            assert (
                before_reopen.count("start")
                == before_reopen.count("finalize")
                == job_count
            )
            members = [service.get("keys", slot) for slot in range(job_count)]
            sizes_bytes = [service.get("size", slot) for slot in range(job_count)]
        elif provider == "openai":
            assert before_reopen.count(("POST", "/v1/files")) == job_count
            with service.connect() as db:
                uploads = [
                    json.loads(row[0])["input_file_id"]
                    for row in db.execute("SELECT body FROM jobs ORDER BY id")
                ]
                assert len(set(uploads)) == job_count
                members = [
                    list(service.input_members(db, file_id)) for file_id in uploads
                ]
                sizes_bytes = [
                    db.execute(
                        "SELECT declared FROM files WHERE id=?", (file_id,)
                    ).fetchone()[0]
                    for file_id in uploads
                ]
        else:
            bodies = [service.body(ordinal) for ordinal in range(1, job_count + 1)]
            members = [
                [row["custom_id"] for row in json.loads(body)["requests"]]
                for body in bodies
            ]
            sizes_bytes = list(map(len, bodies))
        sizes = [len(job) for job in members]
        assert sizes == expected_sizes
        assert len({key for job in members for key in job}) == sum(sizes)
        phase("reopen")
        assert events() == before_reopen
        if benchmark_requests is not None:
            run_id = verify_benchmark_capture(
                work / "batch-store", benchmark_capture, benchmark_requests
            )
            print(
                f"Verified {benchmark_capture} capture on {benchmark_requests} member receipts."
            )
            write_benchmark_progress(
                work / "batch-store",
                run_id,
                benchmark_requests,
                work / "benchmark-progress.csv",
            )
            execute(
                console,
                "results",
                "export",
                "--run",
                run_id,
                "--store",
                "batch-store",
                "--format",
                "jsonl",
                "--json",
                cwd=work,
                env=env,
                timeout=2100,
            )
            assert events() == before_reopen
        print(
            f"Batch scheduling {package} {provider}: {expected_outstanding} outstanding before release, collected {sizes} physical requests per job.",
            flush=True,
        )
        if study_scale:
            assert max(sizes_bytes) <= 32 * 1024 * 1024
            print(f"Encoded job bytes: {sizes_bytes}", flush=True)
            peak = (
                (work / "peak-local-dispatches.txt").read_text(encoding="ascii").strip()
            )
            print(f"Peak overlapping HTTP handlers: {peak}", flush=True)

    if study_scale:
        run_case(study_scale)
        return
    for provider, limited, control in scheduling_cases(
        provider_filter, execution_controls
    ):
        run_case(provider, limited=limited, control=control)


def luna_choice_witnesses(
    stage: Path, source: Path, scratch: Path, rscript: str, env: dict[str, str]
) -> None:
    driver = HERE / "luna-choice.R"
    for mode, lost in (("live", False), ("bulk_live", False), ("live", True)):
        work = scratch / ("luna-choice-" + mode + ("-lost" if lost else ""))
        work.mkdir()
        console = launcher(stage, source, "luna-choice", work)
        local = {**env, "MANAGED_R_CONSOLE": str(console)}
        if lost:
            (work / "lose-luna-preparation").touch()
            (work / "lose-luna-transport").touch()
        phases = (
            ("prepare", "recover", "run", "continue", "publish", "reopen")
            if lost
            else ("prepare", "run", "publish", "reopen")
        )
        for phase in phases:
            environment = (
                local
                if phase not in ("run", "continue")
                else {
                    **local,
                    "OPENAI_API_KEY": "synthetic-decisions-key",
                }
            )
            execute(
                rscript, "--vanilla", driver, phase, mode, cwd=work, env=environment
            )
        rows = [
            json.loads(line) for line in (work / "wire.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 8 and all(
            row["url"].endswith("/v1/decisions") and len(row["keys"]) == 1
            for row in rows
        )
        assert len({row["keys"][0] for row in rows}) == 8


def g2_ordinary_witness(
    package: str,
    checkout: Path,
    stage: Path,
    source: Path,
    scratch: Path,
    rscript: str,
    env: dict[str, str],
) -> None:
    model = runpy.run_path(str(HERE / "fixture.py"))["G2_FIXTURE_MODEL"]
    driver = checkout / (
        "scripts/check-g2-ordinary.R"
        if package == "rubricLLM"
        else ".github/scripts/check-g2-ordinary.R"
    )

    def check_route(route: str, expected: int, gemini: str | None = None) -> None:
        work = scratch / f"g2-{route}"
        work.mkdir(mode=0o700)
        batch = gemini == "batch_native"
        console = launcher(
            stage, source, "batch-scheduling" if batch else "generative", work
        )
        wire = work / "generative-wire.jsonl"
        keys = {"OPENAI_API_KEY": "synthetic-managed-r-generative"}
        service = None
        environment = {
            **env,
            "G2_OFFLINE_R_FIXTURE": "true",
            "G2_FIXTURE_OPENAI_MODEL": model,
            "MANAGED_R_CONSOLE": str(console),
        }
        if route == "decisions":
            environment["G2_FIXTURE_DECISIONS"] = "true"
        if gemini:
            environment["G2_FIXTURE_GEMINI_MODE"] = gemini
            keys = {"GOOGLE_API_KEY": "synthetic-managed-r-generative"}
        if batch:
            (work / "scheduled-provider").write_text("gemini\n", encoding="ascii")
            fixture = runpy.run_path(str(source / "scripts/gemini_batch_fixture.py"))
            service = fixture["Service"](work)
            keys = {"GOOGLE_API_KEY": fixture["CONFIGURED_KEY"]}
            for name, value in {
                "study_prepare": True,
                "study_pure_success": True,
                "named_cache": True,
                "shards": 2,
                "model": "models/gemini-compatible-synthetic-vnext",
                "pairwise": package == "pairwiseLLM",
            }.items():
                service.set(name, value)
        execute(rscript, "--vanilla", driver, "prepare", cwd=work, env=environment)
        assert not wire.exists()
        if service is not None:
            assert not service.calls()
        execute(
            rscript,
            "--vanilla",
            driver,
            "execute",
            cwd=work,
            timeout=420,
            env={**environment, **keys},
        )
        if service is not None:
            before = service.calls()
            assert before.count("cache") == 1 and before.count("create") == expected
            for slot in range(expected):
                (row,) = service.get("named_rows", slot)
                assert (
                    row["request"]["cachedContent"]
                    == "cachedContents/Synthetic_Cache_1"
                )
        else:
            before = wire.read_bytes()
            records = [json.loads(line) for line in before.splitlines()]
            assert sum(record["event"] == "send" for record in records) == expected
            assert sum(record["event"] == "cache" for record in records) == int(
                bool(gemini)
            )
        execute(rscript, "--vanilla", driver, "reopen", cwd=work, env=environment)
        if service is not None:
            assert service.calls() == before
        else:
            assert wire.read_bytes() == before

    check_route("cached-live", 2)
    if package == "pairwiseLLM":
        check_route("decisions", 4)
    for mode in ("live", "bulk_live", "batch_native"):
        check_route(f"gemini-{mode}", 2, gemini=mode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", choices=["rubricLLM", "pairwiseLLM"])
    for name in ("checkout", "stage", "scratch", "r_driver", "socket_filter"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument(
        "--shard",
        choices=["all", "base", "openai", "anthropic", "gemini", "generative"],
        default="all",
    )
    parser.add_argument("--require-public-generative", action="store_true")
    parser.add_argument("--require-batch-scheduling", action="store_true")
    parser.add_argument("--require-g2-ordinary", action="store_true")
    parser.add_argument("--only-g2-ordinary", action="store_true")
    parser.add_argument("--mounted-profile", type=Path)
    parser.add_argument(
        "--batch-study-scale", choices=["openai", "anthropic", "gemini"]
    )
    parser.add_argument("--batch-benchmark-requests", type=int)
    parser.add_argument(
        "--batch-benchmark-capture", choices=["full", "minimal"], default="full"
    )
    parser.add_argument(
        "--anthropic-batch-study-scale",
        dest="batch_study_scale",
        action="store_const",
        const="anthropic",
        help=argparse.SUPPRESS,
    )
    options = parser.parse_args()
    if options.batch_benchmark_requests is not None and (
        not options.batch_study_scale
        or not 1 <= options.batch_benchmark_requests <= 100_000
    ):
        parser.error(
            "A benchmark requires a study-scale provider and 1 to 100,000 requests."
        )
    if (
        options.batch_benchmark_capture != "full"
        and options.batch_benchmark_requests is None
    ):
        parser.error("A benchmark capture policy requires a benchmark request count.")
    if options.shard != "all" and (
        options.batch_study_scale
        or options.require_g2_ordinary
        or options.only_g2_ordinary
        or not options.require_public_generative
        or not options.require_batch_scheduling
    ):
        parser.error("Shards require the complete current managed R workflow.")
    os.umask(0o077)
    package = options.package
    checkout, stage, scratch = options.checkout, options.stage, options.scratch
    source = stage / "source"
    build, library, home, temp, decisions, batch = (
        scratch / name
        for name in ("r-build", "library", "home", "tmp", "decisions", "batch")
    )
    for folder in (build, library, home, temp, decisions, batch):
        folder.mkdir(mode=0o700)
    driver = scratch / "managed-witness.R"
    driver.write_bytes(options.r_driver.read_bytes())
    console = stage / "backend/bin/judgmentllm"
    interrupt = launcher(stage, source, "interrupt", decisions)
    observe = launcher(stage, source, "observe", decisions)
    batch_console = launcher(stage, source, "batch", batch)

    env = {
        "PATH": os.pathsep.join([str(console.parent), os.environ["PATH"]]),
        "HOME": str(home),
        "R_USER": str(home),
        "TMPDIR": str(temp),
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "R_LIBS": os.pathsep.join(filter(None, (str(library), os.getenv("R_LIBS")))),
        "R_LIBS_USER": os.getenv("R_LIBS_USER", ""),
        "R_LIBS_SITE": os.getenv("R_LIBS_SITE", ""),
        "MANAGED_R_LIBRARY": str(library),
        "MANAGED_R_CONSOLE": str(console),
        "PACKAGE_E_MANAGED_TEST_CONSOLE": str(console),
    }
    block_sockets = runpy.run_path(str(options.socket_filter))["block_sockets"]
    block_sockets(allow_unix=True)
    if options.mounted_profile is not None:
        profile = Path(pwd.getpwuid(os.geteuid()).pw_dir) / ".judgmentllm-projects"
        if (
            options.mounted_profile != profile
            or os.environ.get("GITHUB_ACTIONS") != "true"
            or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted"
            or not profile.is_mount()
            or any(profile.iterdir())
        ):
            raise RuntimeError("Expected the new empty mounted CI project profile.")
        # A bind mount needs an anchor before the application can create its
        # profile. Provision only that fresh fixture through normal reservation.
        execute(
            console,
            "runs",
            "project-reserve",
            "--store",
            scratch / "profile-bootstrap",
            "--run",
            "ci-profile-bootstrap",
            "--json",
            cwd=scratch,
            env=env,
            timeout=60,
        )

    r, rscript = (
        os.environ.get("MANAGED_R", "R"),
        os.environ.get("MANAGED_RSCRIPT", "Rscript"),
    )
    execute(r, "CMD", "build", "--no-build-vignettes", checkout, cwd=build, env=env)
    (archive,) = build.glob(f"{package}_*.tar.gz")
    with archive.open("rb") as stream:
        print(
            "R source archive",
            archive.name,
            hashlib.file_digest(stream, "sha256").hexdigest(),
            flush=True,
        )
    execute(
        r,
        "CMD",
        "INSTALL",
        "--clean",
        "--install-tests",
        f"--library={library}",
        archive,
        cwd=build,
        env=env,
        timeout=420,
    )

    if options.require_g2_ordinary or options.only_g2_ordinary:
        g2_ordinary_witness(package, checkout, stage, source, scratch, rscript, env)
        if options.only_g2_ordinary:
            return

    if options.batch_study_scale:
        batch_scheduling_witnesses(
            package,
            stage,
            source,
            scratch,
            rscript,
            env,
            study_scale=options.batch_study_scale,
            benchmark_requests=options.batch_benchmark_requests,
            benchmark_capture=options.batch_benchmark_capture,
        )
        return

    def phase(name: str, work: Path, **changes: str) -> None:
        execute(
            rscript,
            "--vanilla",
            driver,
            name,
            cwd=work,
            env={**env, **changes},
        )

    def decisions_witness() -> None:
        phase("setup", decisions)
        phase("interrupt", decisions, MANAGED_R_CONSOLE=str(interrupt))
        log = decisions / "synthetic-submissions.txt"
        before = log.read_text(encoding="ascii").splitlines()
        ledger = MockAcceptanceLedger(decisions / "store" / "mock-service.sqlite3")
        assert (decisions / "interrupted").is_file() and len(set(before)) == len(
            before
        ) == 2
        assert ledger.acceptance_count() == 2
        phase("continue", decisions, MANAGED_R_CONSOLE=str(observe))
        forwards = log.read_text(encoding="ascii").splitlines()
        count = int((decisions / "physical-count.txt").read_text(encoding="ascii"))
        assert len(forwards) == len(set(forwards)) == count > len(before)
        assert forwards[:2] == before and ledger.acceptance_count() == count
        phase("reopen", decisions)
        assert log.read_text(encoding="ascii").splitlines() == forwards
        print(
            f"Decisions retained earlier work and reconciled {count} distinct forwards.",
            flush=True,
        )
        phase("publication", decisions)

    def messages_witness() -> None:
        # Use the existing synthetic Messages service, with the installed wheel and
        # the R package's public client. Only synthetic submit/collect phases see a test key.
        fixture = runpy.run_path(str(source / "scripts" / "anthropic_batch_fixture.py"))
        service = fixture["Service"](batch / "service.sqlite")
        if package == "pairwiseLLM":
            service.set("pairwise", True)
        else:
            service.set(
                "message_override",
                json.dumps(
                    {
                        "scores": [
                            {
                                "trait_id": trait,
                                "category_label": "middle",
                                "explanation": "A supporting phrase.",
                            }
                            for trait in ("01", "02")
                        ]
                    }
                ),
            )
        traffic = dict(
            MANAGED_R_CONSOLE=str(batch_console),
            ANTHROPIC_API_KEY="synthetic-anthropic-original",
        )
        create = ("POST", "/v1/messages/batches")
        phase("batch-prepare", batch)
        assert not service.events()
        phase("batch-submit", batch, **traffic)
        before_collect = service.events()
        assert before_collect.count(create) == 1
        phase("batch-collect", batch, **traffic)
        assert service.events().count(create) == 1
        phase("batch-advance", batch, **traffic)
        before_reopen = service.events()
        assert before_reopen.count(create) == 2
        phase("batch-reopen", batch)
        assert service.events() == before_reopen
        print(
            "Messages Batch collected without submitting another job, then advanced and reopened.",
            flush=True,
        )

    capabilities: list[str] = json.loads(
        subprocess.check_output(
            [str(console), "--capabilities"], cwd=scratch, env=env, timeout=30
        )
    )
    plan = witness_plan(
        package,
        capabilities,
        require_batch_scheduling=options.require_batch_scheduling,
        require_public_generative=options.require_public_generative,
    )
    names = selected(plan, options.shard)
    completed: list[str] = []
    for name in names:
        if name == "decisions":
            decisions_witness()
        elif name == "messages":
            messages_witness()
        elif name.startswith("scheduling-"):
            batch_scheduling_witnesses(
                package,
                stage,
                source,
                scratch,
                rscript,
                env,
                provider_filter=name.removeprefix("scheduling-"),
            )
        elif name.startswith("controls-"):
            batch_scheduling_witnesses(
                package,
                stage,
                source,
                scratch,
                rscript,
                env,
                execution_controls=True,
                provider_filter=name.removeprefix("controls-"),
            )
        elif name == "luna-choice":
            luna_choice_witnesses(stage, source, scratch, rscript, env)
        elif name == "retry-gemini-automatic":
            native_batch_retry_witness(
                package, stage, source, scratch, rscript, env, automatic=True
            )
        elif name.startswith("retry-"):
            native_batch_retry_witness(
                package,
                stage,
                source,
                scratch,
                rscript,
                env,
                provider=name.removeprefix("retry-"),
            )
        elif name == "generative":
            generative_witnesses(
                package,
                stage,
                source,
                scratch,
                rscript,
                env,
                require_current_workflows=options.require_public_generative,
                execution_controls="managed-execution-controls-v1" in capabilities,
            )
        else:
            raise RuntimeError(f"Unknown managed R witness family: {name}")
        completed.append(name)
    if options.shard == "all":
        if "generative-original-live-v1" not in capabilities:
            print(
                "The historical backend pin does not qualify public generative execution.",
                flush=True,
            )
        return
    (stage / "witness-receipt.json").write_text(
        json.dumps(
            {
                "package": package,
                "r_commit": subprocess.check_output(
                    ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
                ).strip(),
                "backend_commit": os.environ["MANAGED_R_BACKEND_COMMIT"],
                "capabilities": capabilities,
                "shard": options.shard,
                "completed": completed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
