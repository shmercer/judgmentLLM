"""Offline named cache custody checks on both original run store types."""

import json
import tempfile
from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from durable_evidence_fixture import specification
from test_bulk_live_sdk import _console  # pyright: ignore[reportPrivateUsage]

from judgmentllm.execution.gemini_cache import (
    GeminiCacheCohort,
    GeminiCacheIntent,
    GeminiCacheLifetime,
    GeminiCachePlan,
    GeminiCacheUnresolved,
    RunOwnedGeminiCache,
    gemini_cache_generations,
    iter_original_gemini_caches,
    seal_gemini_cache_plan,
)
from judgmentllm.persistence.authority import ManagedCatalog
from judgmentllm.persistence.authority_execution import managed_executor
from judgmentllm.persistence.authority_repository import authority_repository
from judgmentllm.persistence.authority_runtime import (
    AuthorityRuntimeError,
    require_authority_runtime,
)
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import (
    IntegrityError,
    ManifestReference,
    OwnershipError,
    RunRecord,
)
from judgmentllm.persistence.ownership import ExecutorOwnership
from judgmentllm.persistence.repository import Repository, run_directory_path
from judgmentllm.production_transport import CachePrefixV1
from judgmentllm.providers.protocol import SubmissionUncertain

_PREFIX = "Invented rubric étalon.\n"
_EPOCH = datetime(2026, 12, 23, 16, tzinfo=UTC)
BorrowRepository = AbstractContextManager[tuple[Repository, str]]


def seed_run(repo: Repository) -> str:
    repo.create_run(
        RunRecord(
            run_id="original",
            task_kind="rubric",
            provider="gemini",
            endpoint="models.generate_content",
            model="gemini-3.5-flash-lite",
        )
    )
    with repo.transaction():
        if not repo.managed_authority:
            repo.run_directory("original").mkdir(parents=True)
        manifest = repo.receipt_store("original").put(b"synthetic Gemini configuration")
        repo.seal_run("original", ManifestReference(artifact=manifest))
    return manifest.sha256


@pytest.fixture(params=["original-live", "managed"], ids=str)
def original(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[Path, bool, str]]:
    managed = request.param == "managed"
    if managed:
        try:
            require_authority_runtime()
        except AuthorityRuntimeError:
            pytest.skip("Native managed runtime qualification is not available")
        with tempfile.TemporaryDirectory(dir=Path.home()) as parent:
            root = Path(parent) / "active"
            ManagedCatalog(root).bootstrap()
            with authority_repository(root) as repo:
                seal = seed_run(repo)
            yield root, managed, seal
    else:
        with Repository(tmp_path) as repo:
            seal = seed_run(repo)
        yield tmp_path, managed, seal


@contextmanager
def owner(
    root: Path, managed: bool
) -> Generator[
    tuple[RunOwnedGeminiCache, AbstractContextManager[tuple[Repository, str]]]
]:
    if managed:
        with managed_executor(root, "original") as executor:

            @contextmanager
            def managed_borrow() -> Generator[tuple[Repository, str]]:
                with executor.repository() as repo:
                    yield repo, executor.owner.token

            yield (
                RunOwnedGeminiCache(managed_borrow, executor.require_live),
                managed_borrow(),
            )
    else:
        with Repository(root) as repository:
            lease = ExecutorOwnership(repository, "original")
            token = lease.acquire().token

            @contextmanager
            def original_borrow() -> Generator[tuple[Repository, str]]:
                yield repository, token

            try:
                yield (
                    RunOwnedGeminiCache(original_borrow, lease.heartbeat),
                    original_borrow(),
                )
            finally:
                lease.release()


def prompt_parts(manifest: str, *, prefix: str = _PREFIX, suffix: str = "aaa\n"):
    raw = prefix + suffix
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": raw}], "role": "user"}],
            "generationConfig": {"candidateCount": 1, "temperature": 0.3},
        }
    ).encode()
    digest = bytes_digest(prefix.encode())
    cohort = GeminiCacheCohort(
        run_id="original",
        manifest_sha256=manifest,
        credential_binding_sha256=bytes_digest(b"fixture original credential proof"),
        model="gemini-3.5-flash-lite",
        prefix_sha256=digest,
        representation_sha256=bytes_digest(b"fixture representation"),
    )
    marker = CachePrefixV1(
        anchor="assessment", prefix_bytes=len(prefix.encode()), prefix_sha256=digest
    )
    return seal_gemini_cache_plan(cohort, raw, marker, body), body


def allow(intent: GeminiCacheIntent) -> None:
    assert intent.ttl_seconds > 0


def ack(name: str, instant: datetime, seconds: int) -> bytes:
    return json.dumps(
        {
            "name": f"cachedContents/{name}",
            "model": "models/gemini-3.5-flash-lite",
            "createTime": instant.isoformat().replace("+00:00", "Z"),
            "expireTime": (instant + timedelta(seconds=seconds))
            .isoformat()
            .replace("+00:00", "Z"),
            "usageMetadata": {"totalTokenCount": 1024},
        }
    ).encode()


@pytest.mark.asyncio
async def test_cache_reuse_in_original_run_and_checked_replacement(
    original: tuple[Path, bool, str],
) -> None:
    root, managed, seal = original
    when = _EPOCH
    sends = 0
    plan, original_body = prompt_parts(seal)
    alternate, alternate_body = prompt_parts(seal, suffix="bbb\n")

    async def create(raw: bytes, permit: Callable[[], None]) -> bytes:
        nonlocal sends
        permit()
        with pytest.raises(OwnershipError, match="spent"):
            permit()
        body = json.loads(raw)
        assert body["contents"] == [{"parts": [{"text": _PREFIX}], "role": "user"}]
        assert body["ttl"] == "90s"
        sends += 1
        return ack(f"resource-{sends}", when, 90)

    dispatch_id = bytes_digest(b"first physical dispatch")
    with owner(root, managed) as (cache, borrow):
        first = await cache.obtain(
            plan,
            ttl_seconds=90,
            required_seconds=10,
            authorize_create=allow,
            create=create,
            now=lambda: when,
        )
        payload, binding = cache.seal_dispatch(
            plan,
            original_body,
            *first,
            dispatch_sha256=dispatch_id,
            max_request_bytes=4096,
        )
        assert json.loads(payload) == {
            "contents": [{"parts": [{"text": "aaa\n"}], "role": "user"}],
            "generationConfig": {"candidateCount": 1, "temperature": 0.3},
            "cachedContent": "cachedContents/resource-1",
        }
        assert binding.final_payload_sha256 == bytes_digest(payload)
        assert binding.original_payload_sha256 == bytes_digest(original_body)
        assert cache.seal_dispatch(
            plan,
            original_body,
            *first,
            dispatch_sha256=dispatch_id,
            max_request_bytes=4096,
        ) == (payload, binding)
        with pytest.raises(IntegrityError):
            cache.seal_dispatch(
                plan,
                alternate_body,
                *first,
                dispatch_sha256=dispatch_id,
                max_request_bytes=4096,
            )
        with pytest.raises(IntegrityError, match="size cap"):
            cache.seal_dispatch(
                plan,
                original_body,
                *first,
                dispatch_sha256=dispatch_id,
                max_request_bytes=1,
            )
        second = await cache.obtain(
            alternate,
            ttl_seconds=90,
            required_seconds=10,
            authorize_create=allow,
            create=create,
            now=lambda: when,
        )
        assert first == second and sends == 1
        with borrow as (repo, _):
            rows = list(
                gemini_cache_generations(repo.receipt_store("original"), plan.cohort)
            )
            assert rows == [(*first, False)]
            assert rows[0][1] is not None and rows[0][1].storage_token_seconds == 92160

    with owner(root, managed) as (cache, borrow):
        when += timedelta(seconds=85)
        with pytest.raises(GeminiCacheLifetime, match="existing"):
            await cache.obtain(
                plan,
                ttl_seconds=90,
                required_seconds=10,
                authorize_create=allow,
                create=create,
                now=lambda: when,
            )
        assert sends == 1
        when += timedelta(seconds=5)
        newer = await cache.obtain(
            alternate,
            ttl_seconds=90,
            required_seconds=10,
            authorize_create=allow,
            create=create,
            now=lambda: when,
        )
        assert newer[0].generation == 2 and sends == 2
        with pytest.raises(IntegrityError):
            cache.seal_dispatch(
                alternate,
                alternate_body,
                *newer,
                dispatch_sha256=dispatch_id,
                max_request_bytes=4096,
            )
        with borrow as (repo, _):
            assert list(
                gemini_cache_generations(repo.receipt_store("original"), plan.cohort)
            ) == [(*first, False), (*newer, False)]


@pytest.mark.asyncio
async def test_uncertain_create_remains_held_after_reopen_and_time(
    original: tuple[Path, bool, str],
) -> None:
    root, managed, seal = original
    plan, _ = prompt_parts(seal)
    unrelated, _ = prompt_parts(seal, prefix="Another stable rubric.\n")
    sends = 0

    async def lose_create(raw: bytes, permit: Callable[[], None]) -> bytes:
        nonlocal sends
        assert raw
        permit()
        sends += 1
        raise SubmissionUncertain(invoked=True)

    async def create_other(raw: bytes, permit: Callable[[], None]) -> bytes:
        nonlocal sends
        assert raw
        permit()
        sends += 1
        return ack("other", _EPOCH, 90)

    with owner(root, managed) as (cache, _):
        with pytest.raises(SubmissionUncertain):
            await cache.obtain(
                plan,
                ttl_seconds=90,
                required_seconds=10,
                authorize_create=allow,
                create=lose_create,
                now=lambda: _EPOCH,
            )
        _, other = await cache.obtain(
            unrelated,
            ttl_seconds=90,
            required_seconds=10,
            authorize_create=allow,
            create=create_other,
            now=lambda: _EPOCH,
        )
        assert other.remote_id == "cachedContents/other"

    with owner(root, managed) as (cache, borrow):
        with pytest.raises(GeminiCacheUnresolved, match="Possible charges"):
            await cache.obtain(
                plan,
                ttl_seconds=90,
                required_seconds=10,
                authorize_create=allow,
                create=lose_create,
                now=lambda: _EPOCH + timedelta(days=3),
            )
        assert sends == 2
        with borrow as (repo, _):
            [(intent, receipt, rejected)] = list(
                gemini_cache_generations(repo.receipt_store("original"), plan.cohort)
            )
            assert intent.generation == 1 and receipt is None and not rejected
            assert set(
                (x.cohort.identity, y is None, z)
                for x, y, z in iter_original_gemini_caches(repo, "original")
            ) == {
                (plan.cohort.identity, True, False),
                (unrelated.cohort.identity, False, False),
            }


@pytest.mark.asyncio
async def test_saved_create_limit_counts_uncertain_cohorts_without_blocking_reuse(
    original: tuple[Path, bool, str],
) -> None:
    root, managed, seal = original
    first, _ = prompt_parts(seal)
    second, _ = prompt_parts(seal, prefix="Second invented rubric.\n")
    third, _ = prompt_parts(seal, prefix="Third invented rubric.\n")
    sends = 0

    async def create(raw: bytes, permit: Callable[[], None]) -> bytes:
        nonlocal sends
        assert raw
        permit()
        sends += 1
        if sends == 2:
            raise SubmissionUncertain(invoked=True)
        return ack("first", _EPOCH, 90)

    async def obtain(cache: RunOwnedGeminiCache, plan: GeminiCachePlan = first):
        return await cache.obtain(
            plan,
            ttl_seconds=90,
            required_seconds=10,
            authorize_create=allow,
            create=create,
            max_creates=2,
            now=lambda: _EPOCH,
        )

    with owner(root, managed) as (cache, _):
        saved = await obtain(cache)
        with pytest.raises(SubmissionUncertain):
            await obtain(cache, second)
    with owner(root, managed) as (cache, borrow):
        assert await obtain(cache) == saved
        with pytest.raises(GeminiCacheLifetime, match="creation limit is exhausted"):
            await obtain(cache, third)
        assert sends == 2
        with borrow as (repo, _):
            assert len(list(iter_original_gemini_caches(repo, "original"))) == 2


@pytest.mark.parametrize("mode", ["live", "bulk_live"])
@pytest.mark.parametrize("lost_create", [False, True])
def test_installed_original_gemini_named_cache(
    tmp_path: Path, mode: str, lost_create: bool
) -> None:
    path = specification(tmp_path / "input", capture="full", explanations=False)
    spec = json.loads(path.read_text())
    spec.update(
        schema_version=3,
        provider="gemini",
        endpoint="models.generate_content",
        model="gemini-3.5-flash-lite",
    )
    spec["execution"].update(
        mode=mode,
        original_only=True,
        cache_policy="explicit",
    )
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="gemini.generate_content.response_json_schema",
        cache_breakpoints=[{"after": "assessment"}],
        gemini_cache_ttl_seconds=1800,
        gemini_cache_max_creates=1,
    )
    with Path(spec["input"]).open("a", encoding="utf-8") as output:
        output.write('{"item_id":"009","text":"A second invented response."}\n')
    (tmp_path / "run.json").write_text(json.dumps(spec))
    ref = ("--run", "cache-witness")
    prepared = _console(tmp_path, "runs", "prepare", *ref, "--config", "run.json")
    seal = prepared["data"]["generative_run"]["source_manifest_sha256"]
    preview = _console(
        tmp_path, "runs", "preview", *ref, "--expected-seal", seal, "--item-id", "001"
    )
    (planned,) = preview["data"]["requests"]
    assert (
        planned["gemini_named_cache"]["final_provider_wire"]
        == "deferred_until_cache_binding"
    )
    assert planned["gemini_named_cache"]["ttl_seconds"] == 1800
    wire = tmp_path / "wire.jsonl"
    assert not wire.exists()

    if lost_create:
        _console(
            tmp_path,
            "runs",
            "start",
            *ref,
            "--preparation-seal",
            seal,
            key_name="GOOGLE_API_KEY",
            crash_after_forward=True,
        )
        original = wire.read_bytes()
        assert len(original.splitlines()) == 1
        assert json.loads(original)["path"] == "/v1beta/cachedContents"
        _console(
            tmp_path,
            "runs",
            "resume",
            *ref,
            "--expected-seal",
            seal,
            key_name="GOOGLE_API_KEY",
            ok=False,
        )
        assert wire.read_bytes() == original
        current = _console(tmp_path, "runs", "status", *ref)
        assert current["data"]["untouched_original_requests"] == 2
        cache_usage = current["data"]["gemini_cache_usage"]
        assert cache_usage["create_intents"] == cache_usage["unresolved_creates"] == 1
        assert (
            cache_usage["confirmed_resources"] == 0
            and cache_usage["actual_charge_usd"] is None
        )
        return

    partial = _console(
        tmp_path,
        "runs",
        "start",
        *ref,
        "--preparation-seal",
        seal,
        "--max-new-requests",
        "1",
        key_name="GOOGLE_API_KEY",
        ok=False,
    )
    assert partial["run_status"] == "partial"
    complete = _console(
        tmp_path,
        "runs",
        "resume",
        *ref,
        "--expected-seal",
        seal,
        key_name="GOOGLE_API_KEY",
    )
    assert complete["run_status"] == "completed"
    original = wire.read_bytes()
    create, first, second = [json.loads(line) for line in original.splitlines()]
    assert create["path"] == "/v1beta/cachedContents"
    cached = json.loads(create["body"])
    prefix = cached["contents"][0]["parts"][0]["text"]
    assert (
        bytes_digest(prefix.encode())
        == planned["gemini_named_cache"]["protected_prefix"]["sha256"]
    )
    assert "assessment input" not in prefix
    for send in (first, second):
        assert send["path"].endswith(":generateContent")
        assert (
            json.loads(send["body"])["cachedContent"]
            == "cachedContents/synthetic-original"
        )
    assert (
        prefix + json.loads(first["body"])["contents"][0]["parts"][0]["text"]
        == (json.loads(planned["payload_text"])["contents"][0]["parts"][0]["text"])
    )
    _console(tmp_path, "results", "export", *ref)
    assert wire.read_bytes() == original


@pytest.mark.parametrize("outage", ["registration", "expired-binding"])
def test_installed_gemini_cache_resumes_only_durably_unsent(
    tmp_path: Path, outage: str
) -> None:
    path = specification(tmp_path / "input", capture="full", explanations=False)
    spec = json.loads(path.read_text())
    spec.update(
        schema_version=3,
        provider="gemini",
        endpoint="models.generate_content",
        model="gemini-3.5-flash-lite",
    )
    spec["execution"].update(mode="live", original_only=True, cache_policy="explicit")
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="gemini.generate_content.response_json_schema",
        cache_breakpoints=[{"after": "assessment"}],
        gemini_cache_ttl_seconds=1800,
        gemini_cache_max_creates=1 if outage == "registration" else 2,
    )
    (tmp_path / "run.json").write_text(json.dumps(spec))
    ref = ("--run", "cache-interruption")
    prepared = _console(tmp_path, "runs", "prepare", *ref, "--config", "run.json")
    seal = prepared["data"]["generative_run"]["source_manifest_sha256"]
    controls = (
        ["interrupt-before-cache-registration"]
        if outage == "registration"
        else ["interrupt-before-assessment", "expire-original-cache"]
    )
    for control in controls:
        (tmp_path / control).touch()
    _console(
        tmp_path,
        "runs",
        "start",
        *ref,
        "--preparation-seal",
        seal,
        key_name="GOOGLE_API_KEY",
        interruption_code=96,
    )
    for control in controls:
        (tmp_path / control).unlink()
    status = _console(tmp_path, "runs", "status", *ref)["data"]
    assert status["untouched_original_requests"] == 1
    cache = status["gemini_cache_usage"]
    assert cache["create_intents"] == 1 and cache["unresolved_creates"] == 0
    wire = tmp_path / "wire.jsonl"
    bindings = (
        run_directory_path(tmp_path / "store", "cache-interruption")
        / "receipts/gemini-cache/dispatch"
    )
    first_binding, immutable = None, None
    if outage == "registration":
        assert not wire.exists()
        assert cache["unsent_creates"] == 1 and cache["confirmed_resources"] == 0
    else:
        assert (
            len(wire.read_text().splitlines()) == 1
            and cache["confirmed_resources"] == 1
        )
        (first_binding,) = bindings.glob("*.json")
        immutable = first_binding.read_bytes()
    finished = _console(
        tmp_path,
        "runs",
        "resume",
        *ref,
        "--expected-seal",
        seal,
        key_name="GOOGLE_API_KEY",
    )
    assert finished["run_status"] == "completed"
    complete = _console(tmp_path, "runs", "status", *ref)["data"]["gemini_cache_usage"]
    expected = 1 if outage == "registration" else 2
    assert complete["confirmed_resources"] == complete["create_intents"] == expected
    assert complete["confirmed_prefix_tokens"] == 1024 * expected
    assert complete["unresolved_creates"] == 0 and "unsent_creates" not in complete
    *creates, send = (json.loads(line) for line in wire.read_text().splitlines())
    assert len(creates) == expected and all(
        call["path"] == "/v1beta/cachedContents" for call in creates
    )
    assert json.loads(send["body"])["cachedContent"] == (
        "cachedContents/synthetic-original" + ("-2" if expected == 2 else "")
    )
    if first_binding is not None:
        assert first_binding.read_bytes() == immutable
        (replacement,) = bindings.glob("*/2.json")
        assert (
            json.loads(replacement.read_text())["dispatch_sha256"] == first_binding.stem
        )


def test_gemini_request_checkpoint_does_not_prepare_a_second_cohort(
    tmp_path: Path,
) -> None:
    config = specification(tmp_path / "input", capture="full", explanations=False)
    spec = json.loads(config.read_text())
    spec.update(
        schema_version=3,
        provider="gemini",
        endpoint="models.generate_content",
        model="gemini-3.5-flash-lite",
    )
    spec["execution"].update(
        mode="bulk_live",
        grouping="independent",
        concurrency=2,
        original_only=True,
        cache_policy="explicit",
    )
    spec["prompt"].update(
        structured_output="native",
        native_mechanism="gemini.generate_content.response_json_schema",
        cache_breakpoints=[{"after": "assessment"}],
    )
    (tmp_path / "run.json").write_text(json.dumps(spec))
    ref = ("--run", "limited-cache")
    _console(tmp_path, "runs", "prepare", *ref, "--config", "run.json")
    preview = _console(tmp_path, "runs", "preview", *ref, "--item-id", "001")
    requests = preview["data"]["requests"]
    assert (
        len(
            {
                request["gemini_named_cache"]["protected_prefix"]["sha256"]
                for request in requests
            }
        )
        == 2
    )
    _console(
        tmp_path,
        "runs",
        "start",
        *ref,
        "--max-new-requests",
        "1",
        key_name="GOOGLE_API_KEY",
        ok=False,
    )
    current = _console(tmp_path, "runs", "status", *ref)["data"]
    assert current["untouched_original_requests"] == 1
    assert current["gemini_cache_usage"]["create_intents"] == 1
    wire = (tmp_path / "wire.jsonl").read_text().splitlines()
    assert len(wire) == 2
    assert json.loads(wire[0])["path"] == "/v1beta/cachedContents"
    assert json.loads(wire[1])["path"].endswith(":generateContent")


def test_managed_batch_retry_short_cache_successor_is_bounded(
    original: tuple[Path, bool, str],
) -> None:
    root, managed, seal = original
    if not managed:
        return
    plan, _ = prompt_parts(seal)
    when = _EPOCH
    with owner(root, managed) as (cache, borrow):

        def reserve(partition: str | None = None, max_creates: int | None = None):
            return cache.reserve(
                plan,
                ttl_seconds=90,
                required_seconds=10,
                authorize_create=allow,
                now=lambda: when,
                max_creates=max_creates,
                batch_retry_partition=partition,
            )

        first, receipt = reserve()
        assert receipt is None
        cache.arm_create(first)
        cache.record_acceptance(
            first, ack("old", when, 90), required_seconds=10, now=lambda: when
        )
        when += timedelta(seconds=85)
        with pytest.raises(GeminiCacheLifetime, match="existing"):
            reserve()
        with pytest.raises(GeminiCacheLifetime, match="limit"):
            reserve("retry-partition", 1)
        retry, receipt = reserve("retry-partition", 2)
        assert receipt is None and retry.generation == first.generation + 1
        assert retry.cohort == first.cohort
        assert reserve("retry-partition", 2) == (retry, None)
        cache.arm_create(retry)
        with pytest.raises(GeminiCacheUnresolved, match="unresolved"):
            reserve("retry-partition")
        accepted = cache.record_acceptance(
            retry, ack("new", when, 90), required_seconds=10, now=lambda: when
        )
        assert reserve("retry-partition", 2) == (retry, accepted)
        when += timedelta(seconds=85)
        with pytest.raises(GeminiCacheLifetime, match="successor"):
            reserve("retry-partition")
        with borrow as (repository, _):
            generations = list(
                gemini_cache_generations(
                    repository.receipt_store("original"), plan.cohort
                )
            )
        assert [
            (intent.generation, receipt.remote_id if receipt else None)
            for intent, receipt, _ in generations
        ] == [(1, "cachedContents/old"), (2, "cachedContents/new")]


@pytest.mark.parametrize("original", ["managed"], indirect=True)
def test_managed_live_cache_keeps_expired_postbind_dispatch(
    original: tuple[Path, bool, str],
) -> None:
    root, managed, seal = original
    plan, wire = prompt_parts(seal)
    dispatch = bytes_digest(b"original scoring dispatch")
    now = _EPOCH

    def reserve(cache: RunOwnedGeminiCache):
        return cache.reserve(
            plan,
            ttl_seconds=90,
            required_seconds=10,
            authorize_create=allow,
            now=lambda: now,
            max_creates=2,
            live_dispatch_sha256=dispatch,
        )

    with owner(root, managed) as (cache, _):
        first, receipt = reserve(cache)
        assert receipt is None
        cache.arm_create(first)
        accepted = cache.record_acceptance(
            first, ack("bound", now, 90), required_seconds=10, now=lambda: now
        )
        cache.seal_dispatch(
            plan,
            wire,
            first,
            accepted,
            dispatch_sha256=dispatch,
            max_request_bytes=4096,
        )
    now += timedelta(seconds=91)
    with owner(root, managed) as (cache, borrow):
        with pytest.raises(GeminiCacheLifetime, match="bound"):
            reserve(cache)
        with borrow as (repository, _):
            assert list(
                gemini_cache_generations(
                    repository.receipt_store("original"), plan.cohort
                )
            ) == [(first, accepted, False)]


@pytest.mark.parametrize("original", ["managed"], indirect=True)
def test_managed_live_expired_prebind_selection_is_fenced_and_shared(
    original: tuple[Path, bool, str],
) -> None:
    root, managed, seal = original
    plan, _ = prompt_parts(seal)
    first_dispatch = bytes_digest(b"first scoring dispatch")
    second_dispatch = bytes_digest(b"second scoring dispatch")
    now = _EPOCH

    def reserve(cache: RunOwnedGeminiCache, dispatch: str):
        return cache.reserve(
            plan,
            ttl_seconds=90,
            required_seconds=10,
            authorize_create=allow,
            now=lambda: now,
            max_creates=3,
            live_dispatch_sha256=dispatch,
        )

    with owner(root, managed) as (cache, _):
        first, _ = reserve(cache, first_dispatch)
        assert reserve(cache, second_dispatch) == (first, None)
        cache.arm_create(first)
        cache.record_acceptance(
            first, ack("expired", now, 90), required_seconds=10, now=lambda: now
        )
    now += timedelta(seconds=91)
    with owner(root, managed) as (cache, _):
        successor, _ = reserve(cache, first_dispatch)
        assert successor.generation == 2
        assert reserve(cache, second_dispatch) == (successor, None)
        cache.arm_create(successor)
    with owner(root, managed) as (cache, _):
        for dispatch in (first_dispatch, second_dispatch):
            with pytest.raises(GeminiCacheUnresolved, match="unresolved"):
                reserve(cache, dispatch)
        accepted = cache.record_acceptance(
            successor, ack("successor", now, 90), required_seconds=10, now=lambda: now
        )
        assert reserve(cache, first_dispatch) == (successor, accepted)
    now += timedelta(seconds=91)
    with owner(root, managed) as (cache, borrow):
        for dispatch in (first_dispatch, second_dispatch):
            with pytest.raises(GeminiCacheLifetime, match="successor"):
                reserve(cache, dispatch)
        with borrow as (repository, _):
            found = list(
                gemini_cache_generations(
                    repository.receipt_store("original"), plan.cohort
                )
            )
        assert [intent for intent, _, _ in found] == [first, successor]
