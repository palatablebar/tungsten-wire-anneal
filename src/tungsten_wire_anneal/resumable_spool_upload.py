"""Compatibility alias module for the resumable spool-shard intake protocol.

Canonical implementation: :mod:`tungsten_wire_anneal.furnace_batch.upload_service`
and the contracts in :mod:`tungsten_wire_anneal.furnace_batch.contracts`.
"""

from tungsten_wire_anneal.furnace_batch.contracts import (  # noqa: F401
    BatchCoordConfig,
    ShardConflictError,
    ShardReceipt,
    UploadSessionClosedError,
    UploadSessionIncompleteError,
    UploadSessionNotFoundError,
    UploadSessionStatus,
)
from tungsten_wire_anneal.furnace_batch.upload_service import (  # noqa: F401
    ResumableSpoolUploadService,
    raw_payload_digest,
)

# Descriptive aliases for callers that prefer the scenario vocabulary.
ResumableUploadService = ResumableSpoolUploadService
SpoolUploadSessionManager = ResumableSpoolUploadService

__all__ = [
    "BatchCoordConfig",
    "ResumableSpoolUploadService",
    "ResumableUploadService",
    "SpoolUploadSessionManager",
    "ShardReceipt",
    "UploadSessionStatus",
    "UploadSessionNotFoundError",
    "UploadSessionIncompleteError",
    "UploadSessionClosedError",
    "ShardConflictError",
    "raw_payload_digest",
]
