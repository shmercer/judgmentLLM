"""Internal provider protocol and credential-free deterministic mock service."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from judgmentllm.providers.ledger import AcceptanceRecord as AcceptanceRecord
    from judgmentllm.providers.ledger import (
        MockAcceptanceLedger as MockAcceptanceLedger,
    )
    from judgmentllm.providers.ledger import ObservationRecipe as ObservationRecipe
    from judgmentllm.providers.mock import MockAdapter as MockAdapter
    from judgmentllm.providers.mock import MockMemberScenario as MockMemberScenario
    from judgmentllm.providers.mock import MockPayload as MockPayload
    from judgmentllm.providers.mock import MockScenario as MockScenario
    from judgmentllm.providers.protocol import ParsedResponse as ParsedResponse
    from judgmentllm.providers.protocol import PreparedRequest as PreparedRequest
    from judgmentllm.providers.protocol import PreparedRequestV2 as PreparedRequestV2
    from judgmentllm.providers.protocol import (
        ProviderAcknowledgment as ProviderAcknowledgment,
    )
    from judgmentllm.providers.protocol import ProviderAdapter as ProviderAdapter
    from judgmentllm.providers.protocol import ProviderError as ProviderError
    from judgmentllm.providers.protocol import (
        ProviderIntegrityError as ProviderIntegrityError,
    )
    from judgmentllm.providers.protocol import ProviderResponse as ProviderResponse
    from judgmentllm.providers.protocol import (
        ReconciliationEvidence as ReconciliationEvidence,
    )
    from judgmentllm.providers.protocol import (
        RetrievalUnavailable as RetrievalUnavailable,
    )
    from judgmentllm.providers.protocol import (
        SubmissionUncertain as SubmissionUncertain,
    )
    from judgmentllm.providers.protocol import (
        TransientNotSubmitted as TransientNotSubmitted,
    )
    from judgmentllm.providers.protocol import (
        TransportNotSubmitted as TransportNotSubmitted,
    )

__all__ = [
    "AcceptanceRecord",
    "MockAcceptanceLedger",
    "MockAdapter",
    "MockPayload",
    "MockMemberScenario",
    "MockScenario",
    "ObservationRecipe",
    "ParsedResponse",
    "PreparedRequest",
    "PreparedRequestV2",
    "ProviderAcknowledgment",
    "ProviderAdapter",
    "ProviderError",
    "ProviderIntegrityError",
    "ProviderResponse",
    "ReconciliationEvidence",
    "RetrievalUnavailable",
    "SubmissionUncertain",
    "TransportNotSubmitted",
    "TransientNotSubmitted",
]

_EXPORT_MODULE = {
    "AcceptanceRecord": "judgmentllm.providers.ledger",
    "MockAcceptanceLedger": "judgmentllm.providers.ledger",
    "ObservationRecipe": "judgmentllm.providers.ledger",
    "MockAdapter": "judgmentllm.providers.mock",
    "MockMemberScenario": "judgmentllm.providers.mock",
    "MockPayload": "judgmentllm.providers.mock",
    "MockScenario": "judgmentllm.providers.mock",
    "ParsedResponse": "judgmentllm.providers.protocol",
    "PreparedRequest": "judgmentllm.providers.protocol",
    "PreparedRequestV2": "judgmentllm.providers.protocol",
    "ProviderAcknowledgment": "judgmentllm.providers.protocol",
    "ProviderAdapter": "judgmentllm.providers.protocol",
    "ProviderError": "judgmentllm.providers.protocol",
    "ProviderIntegrityError": "judgmentllm.providers.protocol",
    "ProviderResponse": "judgmentllm.providers.protocol",
    "ReconciliationEvidence": "judgmentllm.providers.protocol",
    "RetrievalUnavailable": "judgmentllm.providers.protocol",
    "SubmissionUncertain": "judgmentllm.providers.protocol",
    "TransientNotSubmitted": "judgmentllm.providers.protocol",
    "TransportNotSubmitted": "judgmentllm.providers.protocol",
}


def __getattr__(name: str):
    module = _EXPORT_MODULE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
