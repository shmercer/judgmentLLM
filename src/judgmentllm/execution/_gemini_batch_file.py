"""Frame screening and private scratch for Gemini Developer result Files."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Set
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, BinaryIO, Generic, TypeVar, cast

from judgmentllm._gemini_batch_wire import (
    BatchWireError,
    unambiguous_result_key,
)
from judgmentllm.batch_models import GEMINI_STREAM_RESULT_FILE_BYTES
from judgmentllm.execution.native_batch import GeminiInvocationBudget
from judgmentllm.gemini_batch_models import (
    CONFIGURED_DEVELOPER_ROUTE,
    EOF_MODELS,
    SCAN_MODELS,
    GeminiBatchEOFV1,
    GeminiBatchFileV1,
    GeminiBatchRowV1,
    GeminiFileVersion,
    ScreenedBatchRow,
)
from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.persistence.hashing import bytes_digest
from judgmentllm.persistence.models import IntegrityError

if TYPE_CHECKING:
    from judgmentllm.providers.gemini_batch import GeminiBatchAdapter

DEVELOPER_FILE_RECORD_LIMIT = 32
_Staged = TypeVar("_Staged")


@dataclass(frozen=True)
class _Candidate(Generic[_Staged]):
    raw_sha256: str
    row: GeminiBatchRowV1
    staged: _Staged


class DeveloperFileScan(Generic[_Staged]):
    def __init__(
        self,
        transport: GeminiBatchAdapter,
        budget: GeminiInvocationBudget,
        keys: Set[str],
        *,
        version: GeminiFileVersion,
        native_comparative: bool,
        committed_rows: Mapping[str, str] | None,
        stage: Callable[[bytes, ScreenedBatchRow], _Staged],
        record_count_limit: int = DEVELOPER_FILE_RECORD_LIMIT,
        retain_terminal_codes: bool = False,
    ) -> None:
        self.transport = transport
        self.budget = budget
        self.keys = keys
        self.version = version
        self.native_comparative = native_comparative
        self.committed_rows = committed_rows
        self.stage = stage
        self.record_count_limit = record_count_limit
        self.retain_terminal_codes = retain_terminal_codes
        self.candidates: dict[str, _Candidate[_Staged]] = {}
        self.invalid: set[str] = set()
        self.conflicts: set[str] = set()
        self.malformed = self.missing_key = self.unknown = self.withheld = 0
        self.records = 0

    def _invalidate(self, line: bytes, *, withheld: bool = False) -> None:
        key = unambiguous_result_key(line, record_limit=self.transport.max_record_bytes)
        if key is not None and key in self.keys:
            if withheld and self.transport.unsafe_live_media(key.encode()):
                raise BatchWireError("Gemini Batch media member identity is unsafe")
            if key in self.candidates:
                self.conflicts.add(key)
            self.invalid.add(key)

    def frame(self, line: bytes) -> None:
        self.budget.physical_step()
        self.records += 1
        if self.records > self.record_count_limit:
            raise BatchWireError("Gemini Batch result has too many physical records")
        if self.version == 3:
            self.transport.check_stream_frame(line)
        if self.transport.unsafe_live_media(line):
            self.withheld += 1
            self._invalidate(line, withheld=True)
            return
        if (
            self.version >= 2
            and self.transport.route == CONFIGURED_DEVELOPER_ROUTE
            and len(line) > self.transport.max_record_bytes
        ):
            self.malformed += 1
            return
        try:
            body = decode_assessment_output(line)
        except ValueError:
            self.malformed += 1
            self._invalidate(line)
            return
        key = (
            cast(dict[str, object], body).get("key") if isinstance(body, dict) else None
        )
        if not isinstance(key, str) or not key:
            self.missing_key += 1
            return
        if key not in self.keys:
            self.unknown += 1
            return
        prior = self.candidates.get(key)
        if prior is not None:
            if prior.raw_sha256 != bytes_digest(line):
                self.conflicts.add(key)
            return
        try:
            projected = self.transport.screen_member(
                line,
                self.keys,
                native_comparative=self.native_comparative,
                committed_rows=self.committed_rows,
            )
        except BatchWireError:
            self.invalid.add(key)
            return
        if key in self.invalid:
            self.conflicts.add(key)
            return
        raw_sha256 = bytes_digest(line)
        from judgmentllm.providers.gemini_batch_response import terminal_rpc_code

        row = GeminiBatchRowV1(
            key=key,
            screened_sha256=bytes_digest(projected[3]),
            original_sha256=raw_sha256 if projected[4] else None,
            terminal_rpc_code=terminal_rpc_code(projected[3])
            if self.retain_terminal_codes and projected[1].kind == "provider_error"
            else None,
        )
        self.candidates[key] = _Candidate(raw_sha256, row, self.stage(line, projected))
        self.budget.read_ready()

    def accepted_frames(self) -> Iterator[_Candidate[_Staged]]:
        return (
            value for key, value in self.candidates.items() if key not in self.conflicts
        )

    def finish(
        self,
        binding: GeminiBatchFileV1,
        length: int,
        digest: str,
        *,
        checksum_verified: bool,
    ) -> tuple[list[_Staged], GeminiBatchEOFV1]:
        self.budget.read_ready()
        selected = list(self.accepted_frames())
        exact = not (
            self.malformed
            or self.missing_key
            or self.unknown
            or self.withheld
            or self.conflicts
            or self.invalid
        ) and all(value.row.original_sha256 for value in selected)
        proof = EOF_MODELS[self.version].model_validate(
            dict(
                binding=binding,
                rows=tuple(value.row for value in selected),
                scan=SCAN_MODELS[self.version](
                    local_sha256=digest if exact else None,
                    byte_length=length if exact else None,
                    provider_checksum_verified=True if checksum_verified else None,
                    malformed_rows=self.malformed,
                    missing_key_rows=self.missing_key,
                    unknown_key_rows=self.unknown,
                    withheld_rows=self.withheld,
                    invalid_keys=tuple(sorted(self.invalid - self.conflicts)),
                    conflicting_keys=tuple(sorted(self.conflicts)),
                    missing_keys=tuple(
                        sorted(self.keys - self.candidates.keys() - self.invalid)
                    ),
                ),
            )
        )
        return [value.staged for value in selected], proof


@dataclass(frozen=True)
class StagedFrame:
    offset: int
    length: int
    diagnostic: bytes | None


class StreamedFile:
    """One temporary inode holding only individually screened frames."""

    def __init__(
        self,
        scratch: BinaryIO,
        transport: GeminiBatchAdapter,
        *,
        diagnostics: bool,
        source_limit: int = GEMINI_STREAM_RESULT_FILE_BYTES,
    ) -> None:
        self.scratch = scratch
        self.transport = transport
        self.diagnostics = diagnostics
        self.source_limit = source_limit
        self.pending = bytearray()
        self.digest = sha256()
        self.length = 0

    def receive(self, chunk: bytes, frame: Callable[[bytes], None]) -> None:
        self.digest.update(chunk)
        self.length += len(chunk)
        start = 0
        while start < len(chunk):
            end = chunk.find(b"\n", start)
            stop = len(chunk) if end == -1 else end
            if len(self.pending) + stop - start > self.transport.max_record_bytes:
                raise BatchWireError("Gemini Batch streamed frame exceeds its limit")
            self.pending.extend(memoryview(chunk)[start:stop])
            if end == -1:
                break
            frame(bytes(self.pending))
            self.pending.clear()
            start = end + 1

    def finish(self, frame: Callable[[bytes], None]) -> None:
        if self.pending:
            frame(bytes(self.pending))
            self.pending.clear()

    def stage(self, raw: bytes, projected: ScreenedBatchRow) -> StagedFrame:
        key, response, _, safe, exact = projected
        if self.transport.unsafe_live_media(safe) or self.transport.unsafe_live_media(
            response.raw
        ):
            raise BatchWireError("Gemini Batch screened media evidence is unsafe")
        data = raw if exact else safe
        offset = self.scratch.tell()
        if offset + len(data) > self.source_limit:
            raise BatchWireError("Gemini Batch screened scratch exceeds its limit")
        diagnostic = (
            self.transport.member_diagnostic(raw, key)
            if self.diagnostics and response.kind == "provider_error"
            else None
        )
        if self.scratch.write(data) != len(data):
            raise OSError("Gemini Batch scratch write was incomplete")
        return StagedFrame(offset, len(data), diagnostic)

    def checked_bytes(self, staged: StagedFrame, row: GeminiBatchRowV1) -> bytes:
        self.scratch.seek(staged.offset)
        raw = self.scratch.read(staged.length)
        if len(raw) != staged.length or bytes_digest(raw) != (
            row.original_sha256 or row.screened_sha256
        ):
            raise IntegrityError("Gemini Batch scratch frame differs from its proof")
        return raw

    def read(
        self, staged: StagedFrame, row: GeminiBatchRowV1, *, native_comparative: bool
    ) -> tuple[bytes, ScreenedBatchRow]:
        raw = self.checked_bytes(staged, row)
        screened = self.transport.screen_member(
            raw, {row.key}, replay=True, native_comparative=native_comparative
        )
        if bytes_digest(screened[3]) != row.screened_sha256 or screened[4] != (
            row.original_sha256 is not None
        ):
            raise IntegrityError(
                "Gemini Batch scratch screening differs from its proof"
            )
        return raw, screened
