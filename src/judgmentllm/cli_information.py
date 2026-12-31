"""Offline backend discovery and verified runtime information."""

import os
from typing import Literal

from judgmentllm.execution_information import ExecutionCapabilitiesV1
from judgmentllm.installed_identity import (
    InstalledIdentityV1,
    ManagedInstallationV1,
    ManagedInstallationV2,
    installed_identity_for_payload,
    read_managed_installation,
)
from judgmentllm.models import StrictModel
from judgmentllm.persistence import project_namespace

_SCORING_RECEIPT_PROGRESS = (
    "openai-decisions-grouped-rubric-scoring-receipt-progress-v1"
)
_BOUND_START_PROGRESS = "openai-decisions-grouped-rubric-bound-start-progress-v1"


def optional_protocols() -> list[str]:
    protocols = (
        [_SCORING_RECEIPT_PROGRESS, _BOUND_START_PROGRESS, "decisions-progress-v1"]
        if os.name == "posix"
        else []
    )
    protocols.extend(
        (
            "openai-responses-original-wave-wait-v1",
            "openai-responses-study-batch-capacity-v1",
            "openai-responses-wave-retry-v1",
            "openai-responses-wave-retry-wait-v1",
            "anthropic-messages-expiration-retry-v1",
            "anthropic-messages-wave-retry-wait-v1",
            "anthropic-messages-original-wave-wait-v1",
            "anthropic-messages-study-capacity-v1",
            "anthropic-messages-original-only-v1",
            "anthropic-messages-original-audit-v1",
            "batch-retry-request-uid-file-v1",
            "managed-native-batch-retry-v1",
            "managed-native-batch-original-collection-v1",
            "managed-execution-controls-v1",
            "managed-native-batch-openai-cancel-v1",
            "managed-native-batch-anthropic-cancel-v1",
            "bound-openai-independent-choice-v1",
            "decisions-saved-run-v1",
            "decisions-verified-delivery-v1",
            "decisions-retry-selection-v1",
            "managed-decisions-retry-v1",
            "generative-original-live-v1",
            "managed-generative-live-retry-v1",
        )
    )
    if project_namespace.supported():
        protocols.extend(
            (
                project_namespace.PROJECT_PROTOCOL,
                project_namespace.BATCH_ADMISSION_PROTOCOL,
                project_namespace.ORDINARY_PROJECT_CLAIM_PROTOCOL,
            )
        )
    return protocols


def execution_capabilities() -> ExecutionCapabilitiesV1:
    value = ExecutionCapabilitiesV1()
    if project_namespace.supported():
        value = value.model_copy(
            update={
                "features": (
                    *value.features,
                    project_namespace.PROJECT_PROTOCOL,
                    project_namespace.BATCH_ADMISSION_PROTOCOL,
                    project_namespace.ORDINARY_PROJECT_CLAIM_PROTOCOL,
                )
            }
        )
    return value


class ManagedInspectionIdentity(StrictModel):
    inspection_identity_version: Literal[1] = 1
    installed: InstalledIdentityV1
    managed: ManagedInstallationV1 | ManagedInstallationV2
    execution: ExecutionCapabilitiesV1
    protocols: tuple[str, ...]


def inspection_identity_snapshot() -> ManagedInspectionIdentity:
    managed = read_managed_installation()
    return ManagedInspectionIdentity(
        installed=installed_identity_for_payload(managed.package_payload_sha256),
        managed=managed,
        execution=execution_capabilities(),
        protocols=tuple(optional_protocols()),
    )
