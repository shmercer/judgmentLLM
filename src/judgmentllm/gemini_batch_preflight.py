"""Read-only preparation verification for configured Gemini Developer Batch."""

from pathlib import Path
from typing import Literal

from judgmentllm.lifecycle import _errors  # pyright: ignore[reportPrivateUsage]
from judgmentllm.models import VersionedModel
from judgmentllm.native_batch import _require_sha256  # pyright: ignore[reportPrivateUsage]
from judgmentllm.persistence.models import SHA256
from judgmentllm.preparation import open_original_gemini_batch_run


class GeminiBatchPreparationProofV1(VersionedModel):
    preparation_proof_version: Literal[1] = 1
    run_id: str
    store: str
    config: str
    source_manifest_sha256: SHA256


def verify_gemini_batch_preparation(
    run_id: str, *, store: str | Path, config: str | Path, manifest_sha256: str
) -> GeminiBatchPreparationProofV1:
    """Verify the exact sealed preparation without entering dispatch admission."""
    with _errors(run_id):
        _require_sha256(manifest_sha256, "preparation seal")
        root = Path(store).resolve()
        config_path = Path(config).resolve()
        with open_original_gemini_batch_run(
            run_id, root=root, config=config_path, manifest_sha256=manifest_sha256
        ) as prepared:
            return GeminiBatchPreparationProofV1(
                run_id=run_id,
                store=str(root),
                config=str(config_path),
                source_manifest_sha256=prepared.manifest_sha256,
            )
