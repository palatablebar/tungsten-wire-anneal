"""Multi-furnace resumable shard upload, batch planning, and parity package.

Public entry points:

* :class:`ResumableSpoolUploadService` -- concurrent, resumable numbered-shard
  sessions with idempotent replay and empty-shard accounting guards.
* :class:`FurnaceBatchPlanner` -- deterministic system-side grouping decision
  with machine-readable rationale.
* :class:`FurnaceBatchCoordinator` -- assembles out-of-order shards into
  canonical whole-furnace results, commits planned groups through the WAL
  ledger, and verifies exact parity against direct single-furnace runs.
* :func:`run_batch_flow_demo` / :func:`run_batch_scale_benchmark` -- CLI and
  benchmark workflows.
"""

from tungsten_wire_anneal.furnace_batch.contracts import (
    ACTION_DEFERRED,
    ACTION_MERGED,
    ACTION_STANDALONE,
    BatchCommitReport,
    BatchCoordConfig,
    BatchGroup,
    BatchPlan,
    BatchPlanNotFoundError,
    FurnaceBatchError,
    FurnaceDecision,
    FurnaceParityCheck,
    FurnaceParityReport,
    FurnaceReadiness,
    FurnaceSpec,
    GroupCommitReport,
    ScaleBenchMetrics,
    SessionAssemblyReport,
    ShardConflictError,
    ShardReceipt,
    UploadSessionClosedError,
    UploadSessionIncompleteError,
    UploadSessionNotFoundError,
    UploadSessionStatus,
    WIRE_CLASSES,
    WIRE_COARSE,
    WIRE_FINE,
    WIRE_ULTRA_FINE,
    infer_wire_class,
)
from tungsten_wire_anneal.furnace_batch.coordinator import (
    CanonicalFurnaceResult,
    FurnaceAssembly,
    FurnaceBatchCoordinator,
    compute_direct_furnace,
    split_records_into_shards,
)
from tungsten_wire_anneal.furnace_batch.planner import FurnaceBatchPlanner
from tungsten_wire_anneal.furnace_batch.upload_service import (
    ResumableSpoolUploadService,
    raw_payload_digest,
)

# Descriptive aliases for callers that prefer the scenario vocabulary.
ResumableUploadService = ResumableSpoolUploadService
SpoolUploadSessionManager = ResumableSpoolUploadService
MultiFurnaceBatchCoordinator = FurnaceBatchCoordinator

__all__ = [
    # config / labels / errors
    "BatchCoordConfig",
    "WIRE_COARSE",
    "WIRE_FINE",
    "WIRE_ULTRA_FINE",
    "WIRE_CLASSES",
    "ACTION_MERGED",
    "ACTION_STANDALONE",
    "ACTION_DEFERRED",
    "FurnaceBatchError",
    "UploadSessionNotFoundError",
    "UploadSessionIncompleteError",
    "UploadSessionClosedError",
    "ShardConflictError",
    "BatchPlanNotFoundError",
    "infer_wire_class",
    # upload contracts / service
    "ShardReceipt",
    "UploadSessionStatus",
    "ResumableSpoolUploadService",
    "ResumableUploadService",
    "SpoolUploadSessionManager",
    "raw_payload_digest",
    # planning
    "FurnaceReadiness",
    "FurnaceDecision",
    "BatchGroup",
    "BatchPlan",
    "FurnaceBatchPlanner",
    # coordination / parity
    "FurnaceSpec",
    "FurnaceAssembly",
    "CanonicalFurnaceResult",
    "SessionAssemblyReport",
    "FurnaceParityCheck",
    "FurnaceParityReport",
    "GroupCommitReport",
    "BatchCommitReport",
    "FurnaceBatchCoordinator",
    "MultiFurnaceBatchCoordinator",
    "compute_direct_furnace",
    "split_records_into_shards",
    # benchmark
    "ScaleBenchMetrics",
]
