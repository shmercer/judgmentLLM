"""Offline capabilities reported by the installed backend."""

from typing import Literal

from judgmentllm.models import StrictModel


class ExecutionCapabilitiesV1(StrictModel):
    """Offline discovery for clients that defer admission to the backend."""

    capability_contract_version: Literal[1] = 1
    features: tuple[str, ...] = (
        "ordinary-native-live",
        "ordinary-native-batch",
        "managed-execution-controls-v1",
        "managed-native-batch-openai-cancel-v1",
        "managed-native-batch-anthropic-cancel-v1",
        "bound-openai-independent-choice-v1",
        "openai-explicit-cache-live",
        "anthropic-explicit-cache-live",
        "openai-explicit-cache-batch",
        "anthropic-explicit-cache-batch",
        "gemini-explicit-cache-live",
        "gemini-explicit-cache-batch",
    )
