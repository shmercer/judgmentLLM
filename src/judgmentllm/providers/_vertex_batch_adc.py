"""Resolve the stable Google Cloud authority for a Vertex Batch invocation."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from math import isfinite
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol, cast
from urllib.parse import quote

from judgmentllm.output_contracts import decode_assessment_output
from judgmentllm.providers.vertex import private_vertex_transport
from judgmentllm.providers.vertex_batch import VertexBatchAccess
from judgmentllm.vertex_batch_evidence import (
    CredentialMode,
    VertexBatchAuthorityV1,
    VertexBatchEvidenceError,
    VertexBatchScope,
    bind_authority,
)
from judgmentllm.vertex_config import VertexRuntimeConfiguration

if TYPE_CHECKING:
    import httpx2

_CLOUD_PLATFORM = "https://www.googleapis.com/auth/cloud-platform"
_RESOURCE_LIMIT = 1_048_576


class _Credential(Protocol):
    @property
    def valid(self) -> bool: ...

    token: str | None

    @property
    def quota_project_id(self) -> str | None: ...

    def refresh(self, request: Callable[..., Any]) -> None: ...


class VertexBatchADC:
    """A single discovery scope, with refreshed tokens and a stable account ID."""

    def __init__(
        self,
        scope: VertexBatchScope,
        credentials: _Credential,
        client: httpx2.AsyncClient,
        deadline: float,
    ):
        if not isfinite(deadline):
            raise VertexBatchEvidenceError(
                "Vertex Batch requires a finite invocation deadline"
            )
        self.scope = scope
        self.credentials = credentials
        self.http = client
        self.deadline = deadline
        self._authority: VertexBatchAuthorityV1 | None = None
        self._access: VertexBatchAccess | None = None

    @classmethod
    async def discover(
        cls,
        runtime: VertexRuntimeConfiguration,
        dataset: str,
        *,
        http: httpx2.AsyncClient,
        deadline: float,
    ) -> VertexBatchADC:
        if not isfinite(deadline):
            raise VertexBatchEvidenceError(
                "Vertex Batch requires a finite invocation deadline"
            )
        if runtime.location == "global" or runtime.auth_mode != "adc":
            raise VertexBatchEvidenceError(
                "Vertex Batch requires regional Google Cloud ADC"
            )
        with private_vertex_transport():
            async with asyncio.timeout_at(deadline):
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError
                credentials = await asyncio.to_thread(_resolve, remaining)
                token, _, quota_project = await asyncio.to_thread(
                    _refresh, credentials, remaining
                )
                api_version = "v3" if runtime.project.isdecimal() else "v1"
                project = await _read_resource(
                    http,
                    f"https://cloudresourcemanager.googleapis.com/{api_version}/projects/"
                    + quote(runtime.project, safe=""),
                    token,
                    quota_project,
                    deadline,
                )
                if api_version == "v1":
                    project = {
                        "name": f"projects/{project.get('projectNumber')}",
                        "projectId": project.get("projectId"),
                        "state": project.get("lifecycleState"),
                    }
                name = project.get("name")
                if not isinstance(name, str) or not name.startswith("projects/"):
                    raise VertexBatchEvidenceError(
                        "Cannot verify the configured Google Cloud project"
                    )
                number = name.removeprefix("projects/")
                project_id = project.get("projectId")
                if not isinstance(project_id, str) or runtime.project not in (
                    project_id,
                    number,
                ):
                    raise VertexBatchEvidenceError(
                        "Cannot verify the configured Google Cloud project"
                    )
                canonical_runtime = replace(runtime, project=project_id)
                scope = VertexBatchScope(canonical_runtime, number, dataset)
                scope.verify_project(project)
                client = cls(scope, credentials, http, deadline)
                await client.access()
                return client

    @property
    def authority(self) -> VertexBatchAuthorityV1:
        if self._authority is None:
            raise VertexBatchEvidenceError("Vertex Batch ADC identity is unverified")
        return self._authority

    async def access(self) -> VertexBatchAccess:
        with private_vertex_transport():
            async with asyncio.timeout_at(self.deadline):
                if self._access is not None and self.credentials.valid:
                    return self._access
                remaining = self.deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError
                token, principal, quota_project = await asyncio.to_thread(
                    _refresh, self.credentials, remaining
                )
                mode = _credential_mode(self.credentials)
                iam_account = await _read_resource(
                    self.http,
                    "https://iam.googleapis.com/v1/projects/-/serviceAccounts/"
                    + quote(principal, safe=""),
                    token,
                    quota_project,
                    self.deadline,
                )
                authority = bind_authority(
                    self.scope,
                    credential_mode=mode,
                    credential_account=principal,
                    quota_project=quota_project,
                    iam_account=iam_account,
                )
                if self._authority is not None and self._authority != authority:
                    raise VertexBatchEvidenceError(
                        "Refreshed ADC differs from the original Vertex authority"
                    )
                self._authority = authority
                self._access = VertexBatchAccess(authority, token, quota_project)
                return self._access


def _credential_mode(credentials: _Credential) -> CredentialMode:
    from google.auth.compute_engine import Credentials as Attached
    from google.auth.impersonated_credentials import Credentials as Impersonated
    from google.oauth2.service_account import Credentials as ServiceAccount

    if isinstance(credentials, ServiceAccount):
        return "service_account"
    if isinstance(credentials, Impersonated):
        return "impersonated_service_account"
    if isinstance(credentials, Attached):
        return "attached_service_account"
    raise VertexBatchEvidenceError(
        "Vertex Batch requires ADC for an attached or impersonated service account "
        "or a service account credential with a verifiable IAM identity"
    )


def _bounded_auth_request(session: Any, remaining: float) -> Callable[..., Any]:
    from google.auth.transport.requests import Request

    dispatch: Any = Request(session=session)
    deadline = monotonic() + remaining

    def request(
        url: str,
        method: str = "GET",
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 120,
        **kwargs: Any,
    ) -> Any:
        available = deadline - monotonic()
        if available <= 0:
            raise TimeoutError
        return dispatch(
            url,
            method=method,
            body=body,
            headers=headers,
            timeout=min(timeout, 10.0, available),
            **kwargs,
        )

    return request


def _resolve(remaining: float) -> _Credential:
    try:
        import google.auth
        from requests import Session

        with Session() as session:
            session.trust_env = False
            resolve: Any = google.auth.default  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
            resolved, _ = resolve(
                scopes=[_CLOUD_PLATFORM],
                request=_bounded_auth_request(session, remaining),
            )
    except Exception:
        raise VertexBatchEvidenceError(
            "Set up Google Cloud Application Default Credentials"
        ) from None
    credentials = cast(_Credential, resolved)
    _credential_mode(credentials)
    return credentials


def _refresh(credentials: _Credential, remaining: float) -> tuple[str, str, str | None]:
    try:
        from requests import Session

        with Session() as session:
            session.trust_env = False
            if not credentials.valid:
                credentials.refresh(_bounded_auth_request(session, remaining))
        token = credentials.token
        principal = getattr(credentials, "service_account_email", None)
        quota_project = credentials.quota_project_id
    except Exception:
        raise VertexBatchEvidenceError(
            "Google Cloud could not refresh the Vertex Batch ADC token"
        ) from None
    if (
        not isinstance(token, str)
        or not token
        or not isinstance(principal, str)
        or not principal
    ):
        raise VertexBatchEvidenceError(
            "Refreshed Vertex Batch ADC has no verifiable service account"
        )
    return token, principal, quota_project


async def _read_resource(
    http: httpx2.AsyncClient,
    url: str,
    token: str,
    quota_project: str | None,
    deadline: float,
) -> dict[str, Any]:
    import httpx2

    headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
    if quota_project is not None:
        headers["X-Goog-User-Project"] = quota_project
    try:
        async with asyncio.timeout_at(deadline):
            async with http.stream(
                "GET", url, headers=headers, follow_redirects=False
            ) as response:
                if response.status_code != 200:
                    raise VertexBatchEvidenceError(
                        "Verify Google Cloud access to the configured project and service account"
                    )
                raw = bytearray()
                async for chunk in response.aiter_raw():
                    if len(raw) + len(chunk) > _RESOURCE_LIMIT:
                        raise VertexBatchEvidenceError(
                            "Google Cloud authority record exceeds its bound"
                        )
                    raw.extend(chunk)
        result = decode_assessment_output(bytes(raw))
    except VertexBatchEvidenceError:
        raise
    except (httpx2.HTTPError, ValueError):
        raise VertexBatchEvidenceError(
            "Google Cloud authority verification could not complete"
        ) from None
    if not isinstance(result, dict):
        raise VertexBatchEvidenceError(
            "Google Cloud returned an invalid authority record"
        )
    return cast(dict[str, Any], result)
