"""Compatibility alias module for the multi-furnace batch subsystem.

The canonical implementation lives in :mod:`tungsten_wire_anneal.furnace_batch`;
this module re-exports its public API under the descriptive
``multi_furnace_batch`` name for callers/tests that import the feature by its
operational name.
"""

from tungsten_wire_anneal.furnace_batch import (  # noqa: F401
    BatchCommitReport,
    BatchCoordConfig,
    BatchGroup,
    BatchPlan,
    BatchPlanNotFoundError,
    FurnaceBatchCoordinator,
    FurnaceBatchPlanner,
    FurnaceParityCheck,
    FurnaceParityReport,
    FurnaceReadiness,
    FurnaceSpec,
    GroupCommitReport,
    ResumableSpoolUploadService,
    SessionAssemblyReport,
    ShardConflictError,
    ShardReceipt,
    UploadSessionIncompleteError,
    UploadSessionNotFoundError,
    UploadSessionStatus,
    MultiFurnaceBatchCoordinator,
    compute_direct_furnace,
    split_records_into_shards,
)

__all__ = [
    "BatchCoordConfig",
    "BatchPlan",
    "BatchGroup",
    "BatchCommitReport",
    "GroupCommitReport",
    "BatchPlanNotFoundError",
    "FurnaceBatchPlanner",
    "FurnaceBatchCoordinator",
    "MultiFurnaceBatchCoordinator",
    "FurnaceReadiness",
    "FurnaceSpec",
    "FurnaceParityCheck",
    "FurnaceParityReport",
    "SessionAssemblyReport",
    "ResumableSpoolUploadService",
    "ShardReceipt",
    "ShardConflictError",
    "UploadSessionStatus",
    "UploadSessionNotFoundError",
    "UploadSessionIncompleteError",
    "compute_direct_furnace",
    "split_records_into_shards",
]
