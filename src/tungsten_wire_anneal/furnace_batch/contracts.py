"""Contracts for resumable spool-shard upload, multi-furnace batch planning,
and per-furnace prediction parity.

The operational scenario covered here:

* A spool submission for one bell-furnace load is split into numbered shards
  that arrive out of order and concurrently; an interrupted transfer is
  resumed by asking the session which shards are already stored and re-sending
  only the missing ones (identical re-uploads are idempotent replays).
* Shards containing only empty spools / leader padding carry zero accepted
  telemetry and are recorded for resume bookkeeping but are never posted to
  the checkpoint ledger.
* The :class:`FurnaceBatchPlanner` decides, deterministically and with explicit
  evidence (``rationale``), which ready furnaces are merged into one queue
  batch and which stay standalone; furnaces that have not finished uploading
  are deferred instead of acting as a barrier for completed furnaces.
* Every furnace is normalized against its own cohort anchors and folded as a
  whole, so the multi-furnace path reproduces the direct whole-furnace
  prediction exactly (``matched`` / zero diff).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from tungsten_wire_anneal.swaging_spool_intake.contracts import RawSpoolTelemetry

#: Wire class labels used by the batch compatibility planner.
WIRE_COARSE = "coarse"            # 粗丝
WIRE_FINE = "fine"                # 细丝
WIRE_ULTRA_FINE = "ultra_fine"    # 超细丝
WIRE_CLASSES: tuple[str, ...] = (WIRE_COARSE, WIRE_FINE, WIRE_ULTRA_FINE)
WIRE_CLASS_RANK: dict[str, int] = {
    WIRE_COARSE: 0,
    WIRE_FINE: 1,
    WIRE_ULTRA_FINE: 2,
}

#: Upload session lifecycle states.
SESSION_OPEN = "open"
SESSION_FINALIZED = "finalized"

#: Batch planning actions.
ACTION_MERGED = "merged"
ACTION_STANDALONE = "standalone"
ACTION_DEFERRED = "deferred"


class FurnaceBatchError(RuntimeError):
    """Base class for resumable upload and multi-furnace batch errors."""


class UploadSessionNotFoundError(FurnaceBatchError):
    """Raised when a resume/status/shard request targets an unknown session."""


class UploadSessionIncompleteError(FurnaceBatchError):
    """Raised when finalizing a session whose expected shards are missing."""

    def __init__(self, session_id: str, missing_shards: Sequence[int]) -> None:
        self.session_id = session_id
        self.missing_shards = tuple(missing_shards)
        super().__init__(
            f"Upload session '{session_id}' is missing shards {list(self.missing_shards)}; "
            "resume by re-uploading them or pass force=True"
        )


class UploadSessionClosedError(FurnaceBatchError):
    """Raised when a shard is uploaded after the session has been finalized."""


class ShardConflictError(FurnaceBatchError):
    """Raised when a shard id is reused with a different payload digest."""


class BatchPlanNotFoundError(FurnaceBatchError):
    """Raised when a commit references an unknown or expired batch plan."""


@dataclass(frozen=True)
class BatchCoordConfig:
    """Tunables for the resumable upload manager and batch planner."""

    num_shards: int = 4
    max_group_furnaces: int = 4
    max_group_records: int = 4000
    temp_band_c: float = 25.0
    dewpoint_band_c: float = 12.0
    ultra_fine_reduction_min: float = 26.0
    ultra_fine_tension_min: float = 60.0
    fine_reduction_min: float = 21.0
    fine_tension_min: float = 48.0
    coarse_reduction_max: float = 21.0
    coarse_tension_max: float = 48.0
    max_commit_retries: int = 3

    def __post_init__(self) -> None:
        if self.num_shards < 1:
            raise ValueError("num_shards must be >= 1")
        if self.max_group_furnaces < 1:
            raise ValueError("max_group_furnaces must be >= 1")
        if self.max_group_records < 1:
            raise ValueError("max_group_records must be >= 1")
        if self.temp_band_c <= 0.0 or self.dewpoint_band_c <= 0.0:
            raise ValueError("compatibility bands must be positive")


@dataclass(frozen=True)
class ShardReceipt:
    """Acknowledgement for one idempotent shard upload."""

    session_id: str
    shard_id: int
    shard_digest: str
    replayed: bool
    record_count: int
    accepted_count: int
    rejected_count: int
    empty: bool
    accounted: bool
    canonical_digest: str
    received_sequence: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UploadSessionStatus:
    """Resume checkpoint for an upload session (the answer to 'what do you have?')."""

    session_id: str
    furnace_load_id: str
    cutoff_ts: int
    furnace_bell: str | None
    wire_class: str | None
    total_shards: int | None
    expected_shard_ids: tuple[int, ...]
    state: str
    received_shards: tuple[int, ...]
    missing_shards: tuple[int, ...]
    shard_count: int
    record_count: int
    accepted_count: int
    empty_shard_ids: tuple[int, ...]
    accounted: bool
    created_ts: int
    updated_ts: int
    shards: tuple[ShardReceipt, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    def resume_checkpoint(self) -> dict[str, Any]:
        """Compact resume directive for a interrupted client."""
        return {
            "session_id": self.session_id,
            "state": self.state,
            "received_shards": list(self.received_shards),
            "missing_shards": list(self.missing_shards),
            "empty_shard_ids": list(self.empty_shard_ids),
            "all_shards_received": not self.missing_shards,
            "next_action": (
                "finalize" if not self.missing_shards and self.state == SESSION_OPEN
                else "upload_missing_shards" if self.missing_shards
                else "none"
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["resume_checkpoint"] = self.resume_checkpoint()
        return data


@dataclass(frozen=True)
class FurnaceReadiness:
    """One planning unit: a ready whole-furnace load or a still-uploading one."""

    load_id: str
    furnace_bell: str
    cutoff_ts: int
    record_count: int = 0
    accepted_count: int = 0
    wire_class: str = WIRE_FINE
    mean_temp_c: float = 1450.0
    mean_dewpoint_c: float = -52.0
    mean_reduction_pct: float = 18.5
    mean_tension_n: float = 41.0
    thermal_profile: str = "bell-h2-1450c"
    ready: bool = True
    received_shards: int = 0
    total_shards: int = 0
    session_id: str | None = None

    @classmethod
    def from_records(
        cls,
        load_id: str,
        furnace_bell: str,
        records: Sequence[RawSpoolTelemetry | dict[str, Any]],
        cutoff_ts: int,
        wire_class: str | None = None,
        thermal_profile: str = "bell-h2-1450c",
        ready: bool = True,
        received_shards: int = 0,
        total_shards: int = 0,
        session_id: str | None = None,
        config: BatchCoordConfig | None = None,
    ) -> "FurnaceReadiness":
        """Builds readiness statistics directly from raw telemetry rows."""
        parsed = [r if isinstance(r, RawSpoolTelemetry) else RawSpoolTelemetry.from_dict(r) for r in records]
        finite_rows = [
            r for r in parsed
            if not r.is_leader_wire and not getattr(r, "is_empty_spool", False)
            and all(isinstance(v, (int, float)) for v in (
                r.anneal_temp_c, r.h2_dewpoint_c, r.draw_reduction_pct, r.spool_tension_n))
        ]
        n = len(finite_rows) or len(parsed)
        source = finite_rows or parsed

        def _mean(attr: str) -> float:
            return sum(float(getattr(r, attr)) for r in source) / n if n else 0.0

        mean_temp = _mean("anneal_temp_c")
        mean_dew = _mean("h2_dewpoint_c")
        mean_red = _mean("draw_reduction_pct")
        mean_tens = _mean("spool_tension_n")
        resolved_class = wire_class or infer_wire_class(mean_red, mean_tens, config or BatchCoordConfig())
        accepted = sum(
            1 for r in parsed
            if not r.is_leader_wire and not getattr(r, "is_empty_spool", False)
        )
        return cls(
            load_id=load_id,
            furnace_bell=furnace_bell,
            cutoff_ts=int(cutoff_ts),
            record_count=len(parsed),
            accepted_count=accepted or len(parsed),
            wire_class=resolved_class,
            mean_temp_c=round(mean_temp, 6),
            mean_dewpoint_c=round(mean_dew, 6),
            mean_reduction_pct=round(mean_red, 6),
            mean_tension_n=round(mean_tens, 6),
            thermal_profile=thermal_profile,
            ready=ready,
            received_shards=received_shards,
            total_shards=total_shards,
            session_id=session_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def infer_wire_class(mean_reduction_pct: float, mean_tension_n: float, config: BatchCoordConfig) -> str:
    """Deterministically classifies a furnace cohort as coarse/fine/ultra-fine.

    The rule uses only measured cohort means and configurable thresholds, so
    the planner's decision is reproducible and its evidence can be printed.
    Explicit ``wire_class`` metadata always overrides this inference.
    """
    score = 0
    if mean_reduction_pct >= config.ultra_fine_reduction_min:
        score += 2
    elif mean_reduction_pct >= config.fine_reduction_min:
        score += 1
    if mean_tension_n >= config.ultra_fine_tension_min:
        score += 2
    elif mean_tension_n >= config.fine_tension_min:
        score += 1
    if score >= 3:
        return WIRE_ULTRA_FINE
    if (
        mean_reduction_pct <= config.coarse_reduction_max
        and mean_tension_n <= config.coarse_tension_max
    ):
        return WIRE_COARSE
    return WIRE_FINE


@dataclass(frozen=True)
class FurnaceDecision:
    """The system's decision for one planning unit plus human-readable basis."""

    load_id: str
    furnace_bell: str
    wire_class: str
    action: str
    group_id: str | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchGroup:
    """A set of ready furnace loads merged into one queue/ledger batch."""

    group_id: str
    group_index: int
    load_ids: tuple[str, ...]
    furnace_bells: tuple[str, ...]
    wire_class: str
    cutoff_ts: int
    thermal_profile: str
    furnace_count: int
    record_count: int
    compatibility_score: float
    rationale: tuple[str, ...]
    batch_key: str | None = None

    def with_batch_key(self, batch_key: str) -> "BatchGroup":
        return BatchGroup(
            group_id=self.group_id,
            group_index=self.group_index,
            load_ids=self.load_ids,
            furnace_bells=self.furnace_bells,
            wire_class=self.wire_class,
            cutoff_ts=self.cutoff_ts,
            thermal_profile=self.thermal_profile,
            furnace_count=self.furnace_count,
            record_count=self.record_count,
            compatibility_score=self.compatibility_score,
            rationale=self.rationale,
            batch_key=batch_key,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchPlan:
    """Deterministic grouping decision with per-furnace rationale."""

    plan_id: str
    generated_ts: int
    groups: tuple[BatchGroup, ...]
    decisions: tuple[FurnaceDecision, ...]
    deferred: tuple[FurnaceDecision, ...]
    rationale_summary: tuple[str, ...]
    plan_digest: str

    def group(self, group_id: str) -> BatchGroup:
        for group in self.groups:
            if group.group_id == group_id:
                return group
        raise BatchPlanNotFoundError(f"Group '{group_id}' not found in plan '{self.plan_id}'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "generated_ts": self.generated_ts,
            "plan_digest": self.plan_digest,
            "groups": [g.to_dict() for g in self.groups],
            "decisions": [d.to_dict() for d in self.decisions],
            "deferred": [d.to_dict() for d in self.deferred],
            "rationale_summary": list(self.rationale_summary),
        }


@dataclass(frozen=True)
class FurnaceParityCheck:
    """Exact equality evidence between the shard/batch path and direct calc."""

    load_id: str
    furnace_bell: str
    wire_class: str
    matched: bool
    assembly_digest: str
    direct_digest: str
    committed_digest: str | None
    max_summary_diff: float
    max_prediction_diff: float
    assembly_mean_elongation: float
    direct_mean_elongation: float
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroupCommitReport:
    """Ledger commit outcome for one planned group."""

    group_id: str
    batch_key: str
    replayed: bool
    receipt: dict[str, Any]
    furnace_bells: tuple[str, ...]
    record_count: int
    parity: tuple[FurnaceParityCheck, ...]
    aggregate: dict[str, Any]
    step: dict[str, Any]
    drift: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "batch_key": self.batch_key,
            "replayed": self.replayed,
            "receipt": self.receipt,
            "furnace_bells": list(self.furnace_bells),
            "record_count": self.record_count,
            "parity": [c.to_dict() for c in self.parity],
            "aggregate": self.aggregate,
            "step": self.step,
            "drift": self.drift,
        }


@dataclass(frozen=True)
class BatchCommitReport:
    """Outcome of committing every group in a :class:`BatchPlan`."""

    plan_id: str
    generation_before: int
    generation_after: int
    group_reports: tuple[GroupCommitReport, ...]
    parity_checks: tuple[FurnaceParityCheck, ...]
    parity_passed: bool
    committed_furnaces: tuple[str, ...]
    skipped_empty_loads: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "generation_before": self.generation_before,
            "generation_after": self.generation_after,
            "parity_passed": self.parity_passed,
            "committed_furnaces": list(self.committed_furnaces),
            "skipped_empty_loads": list(self.skipped_empty_loads),
            "group_count": len(self.group_reports),
            "group_reports": [g.to_dict() for g in self.group_reports],
            "parity_checks": [c.to_dict() for c in self.parity_checks],
        }


@dataclass(frozen=True)
class SessionAssemblyReport:
    """Result of assembling a finalized upload session into per-furnace results."""

    session_id: str
    furnace_load_id: str
    cutoff_ts: int
    state: str
    accounted: bool
    raw_record_count: int
    accepted_count: int
    rejected_count: int
    empty_shard_ids: tuple[int, ...]
    intake_digest: str
    furnaces: tuple[dict[str, Any], ...]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FurnaceSpec:
    """A complete furnace load supplied to the parity verification scenario."""

    furnace_bell: str
    records: tuple[RawSpoolTelemetry, ...]
    load_id: str | None = None
    wire_class: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FurnaceSpec":
        raw_items = payload.get("records", [])
        if not isinstance(raw_items, list):
            raise ValueError("FurnaceSpec 'records' must be a list")
        return cls(
            furnace_bell=str(payload["furnace_bell"]),
            records=tuple(
                r if isinstance(r, RawSpoolTelemetry) else RawSpoolTelemetry.from_dict(r)
                for r in raw_items
            ),
            load_id=None if payload.get("load_id") is None else str(payload["load_id"]),
            wire_class=None if payload.get("wire_class") is None else str(payload["wire_class"]),
        )


@dataclass(frozen=True)
class FurnaceParityReport:
    """End-to-end resume/shard vs direct whole-furnace parity evidence."""

    passed: bool
    cutoff_ts: int
    shard_count: int
    concurrent_uploads: bool
    events: tuple[str, ...]
    checks: tuple[FurnaceParityCheck, ...]
    plan: dict[str, Any] | None
    commit: dict[str, Any] | None
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "cutoff_ts": self.cutoff_ts,
            "shard_count": self.shard_count,
            "concurrent_uploads": self.concurrent_uploads,
            "events": list(self.events),
            "checks": [c.to_dict() for c in self.checks],
            "plan": self.plan,
            "commit": self.commit,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class ScaleBenchMetrics:
    """Latency/memory metrics for the resumable multi-furnace batch flow."""

    items: int
    furnaces: int
    shards: int
    waves: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_wave_ms: float
    peak_memory_kib: float
    current_memory_kib: float
    baseline_items: int
    baseline_batches: int
    baseline_p95_batch_ms: float
    baseline_peak_memory_kib: float
    peak_ratio_vs_baseline: float
    peak_within_baseline: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
