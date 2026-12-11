"""Coordinator for resumable shard uploads -> per-furnace canonical assembly
-> deterministic batch planning -> transactional ledger commit -> parity proof.

The coordinator is the integration boundary between the new upload/planning
subsystem and the existing seven-package pipeline.  Its central invariant is:

    Assembled furnace result (any shard order / concurrency / resume)
    == direct whole-furnace computation with the same records and model state.

Numerical processing always happens **per furnace bell** with anchors fitted
only from that bell's complete record set, so grouping several furnaces into
one planned batch is a scheduling/ledger-envelope decision that cannot change
any individual furnace's normalized features, fold summary, or prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import threading
import time
from typing import Any, Sequence, TYPE_CHECKING

from tungsten_wire_anneal.anneal_grad_step.contracts import GradConfig
from tungsten_wire_anneal.anneal_grad_step.service import AnnealGradientStepper
from tungsten_wire_anneal.bell_furnace_sum.contracts import BellFoldState, BellSummary, FurnaceAggregate
from tungsten_wire_anneal.bell_furnace_sum.service import BellFurnaceReducer
from tungsten_wire_anneal.furnace_batch.contracts import (
    BatchCommitReport,
    BatchCoordConfig,
    BatchPlan,
    FurnaceParityCheck,
    FurnaceParityReport,
    FurnaceReadiness,
    FurnaceSpec,
    GroupCommitReport,
    SessionAssemblyReport,
    ShardReceipt,
    UploadSessionStatus,
    UploadSessionIncompleteError,
    infer_wire_class,
)
from tungsten_wire_anneal.furnace_batch.planner import FurnaceBatchPlanner
from tungsten_wire_anneal.furnace_batch.upload_service import ResumableSpoolUploadService
from tungsten_wire_anneal.ductility_shift_norm.contracts import NormalizedSpool
from tungsten_wire_anneal.ductility_shift_norm.service import DuctilityShiftNormalizer
from tungsten_wire_anneal.filament_ckpt_db.contracts import GenerationConflictError
from tungsten_wire_anneal.swaging_spool_intake.contracts import (
    CleanedSpoolRecord,
    RawSpoolTelemetry,
)
from tungsten_wire_anneal.swaging_spool_intake.service import SpoolIntakeService

if TYPE_CHECKING:
    from tungsten_wire_anneal.pipeline import AnnealOrchestrator


def canonical_signature(summary: BellSummary, spools: Sequence[NormalizedSpool]) -> tuple[str, str]:
    """Returns ``(summary_digest, full_signature_digest)`` for a furnace result."""
    summary_payload = json.dumps(
        summary.to_dict(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    summary_digest = hashlib.sha256(summary_payload).hexdigest()
    ordered = sorted(spools, key=lambda s: s.canonical_key())
    coords = [
        [list(key), list(spool.norm_features_dec)]
        for spool in ordered
        for key in [spool.canonical_key()]
    ]
    signature_payload = json.dumps(
        {"summary": summary.to_dict(), "coords": coords},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    signature_digest = hashlib.sha256(signature_payload).hexdigest()
    return summary_digest, signature_digest


def summary_dict_digest(summary_dict: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(summary_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class CanonicalFurnaceResult:
    """Independent direct whole-furnace computation used as the parity oracle."""

    furnace_bell: str
    accepted_count: int
    summary: BellSummary
    summary_digest: str
    signature_digest: str
    predictions: tuple[float, ...]
    mean_prediction: float


def compute_direct_furnace(
    spec: FurnaceSpec | tuple[str, Sequence[RawSpoolTelemetry]],
    cutoff_ts: int,
    weights: Sequence[float] | None = None,
    config: BatchCoordConfig | None = None,
    *,
    intake: SpoolIntakeService | None = None,
    normalizer: DuctilityShiftNormalizer | None = None,
    reducer: BellFurnaceReducer | None = None,
) -> CanonicalFurnaceResult:
    """Runs the canonical single-furnace pipeline with fresh service instances.

    This is the "整炉直传" oracle: all of the furnace's raw rows are ingested
    in one call, anchored on the bell cohort alone, folded, and optionally
    predicted with the supplied common model weights.
    """
    if isinstance(spec, FurnaceSpec):
        bell, records = spec.furnace_bell, spec.records
    else:
        bell, records = str(spec[0]), tuple(spec[1])
    cfg = config or BatchCoordConfig()
    intake_svc = intake or SpoolIntakeService()
    norm_svc = normalizer or DuctilityShiftNormalizer()
    reducer_svc = reducer or BellFurnaceReducer()

    intake_res = intake_svc.ingest(records, cutoff_ts=int(cutoff_ts))
    bell_cleaned = tuple(r for r in intake_res.accepted if r.furnace_bell == bell)
    anchors = norm_svc.fit_anchors(bell_cleaned, cohort_id=f"bell:{bell}", version_id=0)
    spools = norm_svc.transform(bell_cleaned, anchors)
    states = reducer_svc.fold_to_states(spools)
    if bell in states:
        summary = reducer_svc.summarize_state(states[bell])
    else:
        summary = BellSummary(
            furnace_bell=bell, spool_count=0, total_weight=0.0,
            mean_norm_features=(0.0, 0.0, 0.0, 0.0),
            rms_norm_features=(0.0, 0.0, 0.0, 0.0),
            mean_temp_c=0.0, mean_dewpoint_c=0.0, mean_elongation_pct=0.0,
            elongation_std=0.0, feature_target_cov=(0.0, 0.0, 0.0, 0.0),
        )
    summary_digest, signature_digest = canonical_signature(summary, spools)

    predictions: tuple[float, ...] = ()
    mean_prediction = 0.0
    if weights is not None and spools:
        stepper = AnnealGradientStepper(GradConfig(), initial_weights=tuple(weights))  # type: ignore[arg-type]
        predictions = tuple(stepper.predict_elongation(spool) for spool in spools)
        mean_prediction = sum(predictions) / len(predictions)
    return CanonicalFurnaceResult(
        furnace_bell=bell,
        accepted_count=len(bell_cleaned),
        summary=summary,
        summary_digest=summary_digest,
        signature_digest=signature_digest,
        predictions=predictions,
        mean_prediction=mean_prediction,
    )


@dataclass(frozen=True)
class FurnaceAssembly:
    """Canonical whole-furnace result retained for planning and one-pass commit."""

    load_id: str
    session_id: str
    furnace_bell: str
    cutoff_ts: int
    wire_class: str
    accepted_count: int
    raw_records: tuple[RawSpoolTelemetry, ...]
    spools: tuple[NormalizedSpool, ...]
    bell_state: BellFoldState
    summary: BellSummary
    summary_digest: str
    signature_digest: str
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        # Spools are retained in memory for the single-pass commit but are not
        # part of the serializable assembly view (the summary carries the
        # finalized statistics and digests carry the exact coordinate signature).
        return {
            "load_id": self.load_id,
            "session_id": self.session_id,
            "furnace_bell": self.furnace_bell,
            "cutoff_ts": self.cutoff_ts,
            "wire_class": self.wire_class,
            "accepted_count": self.accepted_count,
            "summary": self.summary.to_dict(),
            "summary_digest": self.summary_digest,
            "signature_digest": self.signature_digest,
            "created_ts": self.created_ts,
        }


def split_records_into_shards(
    records: Sequence[RawSpoolTelemetry],
    shard_count: int,
    *,
    include_empty_shard: bool = False,
    cutoff_ts: int = 0,
    bell: str | None = None,
) -> tuple[dict[int, list[RawSpoolTelemetry]], int]:
    """Splits canonically ordered records into balanced numbered shards.

    When ``include_empty_shard`` is set, one extra shard id (``shard_count``)
    containing only leader-wire / empty-spool padding is appended; such a shard
    must be stored for resume but never accounted.
    """
    n = max(1, int(shard_count))
    ordered = sorted(records, key=lambda r: r.canonical_key())
    total = len(ordered)
    shards: dict[int, list[RawSpoolTelemetry]] = {i: [] for i in range(n)}
    if total:
        base, rem = divmod(total, n)
        cursor = 0
        for sid in range(n):
            size = base + (1 if sid < rem else 0)
            shards[sid] = list(ordered[cursor : cursor + size])
            cursor += size
    if include_empty_shard:
        target_bell = bell or (ordered[0].furnace_bell if ordered else "bell-empty")
        padding = [
            RawSpoolTelemetry(
                furnace_bell=target_bell,
                spool_id=f"LEADER-EMPTY-{target_bell}",
                pass_seq=0,
                cycle_ts=int(cutoff_ts) - 5,
                anneal_temp_c=1450.0,
                h2_dewpoint_c=-52.0,
                draw_reduction_pct=18.0,
                spool_tension_n=40.0,
                elongation_pct=0.0,
                is_leader_wire=True,
                weight=1.0,
            ),
            RawSpoolTelemetry(
                furnace_bell=target_bell,
                spool_id=f"EMPTY-AXIS-{target_bell}",
                pass_seq=0,
                cycle_ts=int(cutoff_ts) - 4,
                anneal_temp_c=1450.0,
                h2_dewpoint_c=-52.0,
                draw_reduction_pct=18.0,
                spool_tension_n=40.0,
                elongation_pct=0.0,
                is_leader_wire=False,
                weight=1.0,
                is_empty_spool=True,
            ),
        ]
        shards[n] = padding
        return shards, n + 1
    return shards, n


class FurnaceBatchCoordinator:
    """Coordinates resumable uploads, batch planning, commits, and parity."""

    def __init__(
        self,
        orchestrator: "AnnealOrchestrator | None" = None,
        config: BatchCoordConfig | None = None,
        upload_service: ResumableSpoolUploadService | None = None,
    ) -> None:
        if orchestrator is None:
            from tungsten_wire_anneal.pipeline import AnnealOrchestrator, PipelineConfig

            orchestrator = AnnealOrchestrator(PipelineConfig())
        self._orch = orchestrator
        self._config = config or getattr(orchestrator._config, "batch", None) or BatchCoordConfig()
        self._lock = threading.RLock()
        self.uploads = upload_service or ResumableSpoolUploadService(
            intake=orchestrator.intake, config=self._config
        )
        self.planner = FurnaceBatchPlanner(self._config)
        self._assemblies: dict[str, FurnaceAssembly] = {}
        self._plans: dict[str, BatchPlan] = {}
        self._session_reports: dict[str, SessionAssemblyReport] = {}
        self._committed: dict[str, dict[str, Any]] = {}

    @property
    def config(self) -> BatchCoordConfig:
        return self._config

    @property
    def orchestrator(self) -> "AnnealOrchestrator":
        return self._orch

    @property
    def assemblies(self) -> dict[str, FurnaceAssembly]:
        return dict(self._assemblies)

    @property
    def committed(self) -> dict[str, dict[str, Any]]:
        return dict(self._committed)

    # ------------------------------------------------------------- upload facade
    def create_upload_session(self, **kwargs: Any) -> UploadSessionStatus:
        return self.uploads.create_session(**kwargs)

    def upload_shard(
        self,
        session_id: str,
        shard_id: int,
        records: Sequence[RawSpoolTelemetry | dict[str, Any]],
        shard_digest: str | None = None,
    ) -> ShardReceipt:
        return self.uploads.upload_shard(session_id, shard_id, records, shard_digest)

    def get_upload_session(self, session_id: str) -> UploadSessionStatus:
        return self.uploads.get_session(session_id)

    def resume_checkpoint(self, session_id: str) -> dict[str, Any]:
        return self.uploads.get_session(session_id).resume_checkpoint()

    # ----------------------------------------------------------------- assembly
    def finalize_session(self, session_id: str, *, force: bool = False) -> SessionAssemblyReport:
        """Assembles all stored shards into canonical per-furnace results."""
        with self._lock:
            cached = self._session_reports.get(session_id)
            if cached is not None and cached.state == "finalized":
                return cached

            status = self.uploads.get_session(session_id)
            if status.state == "finalized" and session_id in self._session_reports:
                return self._session_reports[session_id]
            if status.missing_shards and not force:
                raise UploadSessionIncompleteError(session_id, status.missing_shards)

            records = self.uploads.concat_records(session_id)
            self.uploads.mark_finalized(session_id)
            intake_res = self._orch.intake.ingest(records, cutoff_ts=status.cutoff_ts)

            empty_shard_ids = status.empty_shard_ids
            if not intake_res.accepted:
                report = SessionAssemblyReport(
                    session_id=session_id,
                    furnace_load_id=status.furnace_load_id,
                    cutoff_ts=status.cutoff_ts,
                    state="finalized",
                    accounted=False,
                    raw_record_count=len(records),
                    accepted_count=0,
                    rejected_count=len(intake_res.rejected),
                    empty_shard_ids=empty_shard_ids,
                    intake_digest=intake_res.payload_digest,
                    furnaces=(),
                    message=(
                        "session contains only empty-spool/leader-wire shards; "
                        "no furnace prediction or ledger entry is produced"
                    ),
                )
                self._session_reports[session_id] = report
                return report

            grouped: dict[str, list[CleanedSpoolRecord]] = {}
            for rec in intake_res.accepted:
                grouped.setdefault(rec.furnace_bell, []).append(rec)

            active_version = self._orch.db.get_active_version().version_id
            multi_bell = len(grouped) > 1 or status.furnace_bell is None
            base_load = status.furnace_load_id or session_id
            furnace_views: list[dict[str, Any]] = []

            for bell in sorted(grouped):
                bell_cleaned = tuple(sorted(grouped[bell], key=lambda r: r.canonical_key()))
                anchors = self._orch.normalizer.fit_anchors(
                    bell_cleaned, cohort_id=f"bell:{bell}", version_id=active_version
                )
                spools = self._orch.normalizer.transform(bell_cleaned, anchors)
                states = self._orch.reducer.fold_to_states(spools)
                summary = self._orch.reducer.summarize_state(states[bell])
                summary_digest, signature_digest = canonical_signature(summary, spools)

                bell_raw = tuple(r for r in records if r.furnace_bell == bell)
                if status.wire_class:
                    wire_class = status.wire_class
                else:
                    means = self._cohort_means(bell_cleaned)
                    wire_class = infer_wire_class(
                        means["draw_reduction_pct"], means["spool_tension_n"], self._config
                    )
                load_id = base_load if not multi_bell else f"{base_load}#{bell}"
                assembly = FurnaceAssembly(
                    load_id=load_id,
                    session_id=session_id,
                    furnace_bell=bell,
                    cutoff_ts=status.cutoff_ts,
                    wire_class=wire_class,
                    accepted_count=len(bell_cleaned),
                    raw_records=bell_raw,
                    spools=spools,
                    bell_state=states[bell],
                    summary=summary,
                    summary_digest=summary_digest,
                    signature_digest=signature_digest,
                    created_ts=int(time.time()),
                )
                self._assemblies[load_id] = assembly
                furnace_views.append(assembly.to_dict())

            report = SessionAssemblyReport(
                session_id=session_id,
                furnace_load_id=base_load,
                cutoff_ts=status.cutoff_ts,
                state="finalized",
                accounted=True,
                raw_record_count=len(records),
                accepted_count=len(intake_res.accepted),
                rejected_count=len(intake_res.rejected),
                empty_shard_ids=empty_shard_ids,
                intake_digest=intake_res.payload_digest,
                furnaces=tuple(furnace_views),
                message=(
                    f"assembled {len(furnace_views)} furnace cohort(s) from "
                    f"{status.shard_count} shard(s); canonical whole-furnace results ready"
                ),
            )
            self._session_reports[session_id] = report
            return report

    def session_report(self, session_id: str) -> SessionAssemblyReport | None:
        return self._session_reports.get(session_id)

    @staticmethod
    def _cohort_means(records: Sequence[CleanedSpoolRecord]) -> dict[str, float]:
        n = max(1, len(records))
        sums = [0.0, 0.0, 0.0, 0.0]
        for rec in records:
            for i, value in enumerate(rec.features):
                sums[i] += float(value)
        return {
            "anneal_temp_c": sums[0] / n,
            "h2_dewpoint_c": sums[1] / n,
            "draw_reduction_pct": sums[2] / n,
            "spool_tension_n": sums[3] / n,
        }

    # ----------------------------------------------------------------- planning
    def _readiness_for(self, assembly: FurnaceAssembly) -> FurnaceReadiness:
        s = assembly.summary
        return FurnaceReadiness(
            load_id=assembly.load_id,
            furnace_bell=assembly.furnace_bell,
            cutoff_ts=assembly.cutoff_ts,
            record_count=assembly.accepted_count,
            accepted_count=assembly.accepted_count,
            wire_class=assembly.wire_class,
            mean_temp_c=s.mean_temp_c,
            mean_dewpoint_c=s.mean_dewpoint_c,
            mean_reduction_pct=0.0,  # not stored on summary; planner falls back to class
            mean_tension_n=0.0,
            thermal_profile=self._orch.db.get_active_version().thermal_profile,
            ready=True,
            session_id=assembly.session_id,
        )

    def plan_batches(self, *, plan_id: str | None = None) -> BatchPlan:
        """Plans groups for all ready assemblies plus still-open sessions."""
        with self._lock:
            loads: list[FurnaceReadiness] = [
                self._readiness_for(self._assemblies[load_id])
                for load_id in sorted(self._assemblies)
            ]
            finalized_sessions = {a.session_id for a in self._assemblies.values()}
            for status in self.uploads.list_sessions():
                if status.state != "open":
                    continue
                if status.session_id in finalized_sessions:
                    continue
                loads.append(
                    FurnaceReadiness(
                        load_id=f"session:{status.session_id}",
                        furnace_bell=status.furnace_bell or "*unscoped*",
                        cutoff_ts=status.cutoff_ts,
                        record_count=status.record_count,
                        accepted_count=status.accepted_count,
                        wire_class=status.wire_class or "fine",
                        ready=False,
                        received_shards=len(status.received_shards),
                        total_shards=status.total_shards or 0,
                        session_id=status.session_id,
                    )
                )
            plan = self.planner.plan(loads, plan_id=plan_id)
            self._plans[plan.plan_id] = plan
            return plan

    def get_plan(self, plan_id: str) -> BatchPlan:
        if plan_id not in self._plans:
            from tungsten_wire_anneal.furnace_batch.contracts import BatchPlanNotFoundError

            raise BatchPlanNotFoundError(f"Batch plan '{plan_id}' was not found in this coordinator")
        return self._plans[plan_id]

    # ------------------------------------------------------------------ commit
    def commit_plan(
        self,
        plan: BatchPlan | str,
        *,
        expected_generation: int | None = None,
    ) -> BatchCommitReport:
        """Commits every group of a plan through the transactional orchestrator."""
        with self._lock:
            if isinstance(plan, str):
                plan = self.get_plan(plan)
            generation_before = self._orch.db.get_generation()
            group_reports: list[GroupCommitReport] = []
            all_checks: list[FurnaceParityCheck] = []
            committed_bells: list[str] = []
            skipped_empty: list[str] = []

            for group in plan.groups:
                members = [self._assemblies[lid] for lid in group.load_ids if lid in self._assemblies]
                if not members:
                    # Already committed (idempotent replay path): reconstruct
                    # a lightweight report from the ledger receipt.
                    batch_key = group.batch_key or self._default_batch_key(plan.plan_id, group.group_index)
                    existing = self._orch.db.get_commit(batch_key)
                    if existing is None:
                        continue
                    receipt = {
                        "batch_key": str(existing["batch_key"]),
                        "version_id": int(existing["version_id"]),
                        "generation": int(existing["generation"]),
                        "status": str(existing["status"]),
                        "replayed": True,
                        "spool_count": int(existing["spool_count"]),
                        "payload_digest": str(existing["payload_digest"]),
                    }
                    group_reports.append(
                        GroupCommitReport(
                            group_id=group.group_id,
                            batch_key=batch_key,
                            replayed=True,
                            receipt=receipt,
                            furnace_bells=group.furnace_bells,
                            record_count=group.record_count,
                            parity=(),
                            aggregate={},
                            step={},
                            drift={},
                        )
                    )
                    continue

                batch_key = group.batch_key or self._default_batch_key(plan.plan_id, group.group_index)
                group = group.with_batch_key(batch_key)
                cutoff_ts = members[0].cutoff_ts
                # The spool tuple drives drift filtering, the gradient buffer,
                # and record keys; the aggregate is finalized by merging the
                # retained per-bell compensated states instead of re-folding
                # every spool (single numerical pass end-to-end).
                group_spools = tuple(
                    sorted(
                        (spool for assembly in members for spool in assembly.spools),
                        key=lambda s: s.canonical_key(),
                    )
                )
                bell_states: dict[str, BellFoldState] = {}
                for assembly in members:
                    bell = assembly.furnace_bell
                    if bell in bell_states:
                        bell_states[bell] = self._orch.reducer.merge_bell_state(
                            bell_states[bell], assembly.bell_state
                        )
                    else:
                        bell_states[bell] = assembly.bell_state
                group_aggregate = self._orch.reducer.finalize_states(bell_states)
                payload_digest = self._group_payload_digest(plan.plan_id, group.group_id, members)
                intake_summary = {
                    "accepted_count": sum(a.accepted_count for a in members),
                    "rejected_count": 0,
                    "leader_masked_count": 0,
                    "future_dropped_count": 0,
                    "non_finite_dropped_count": 0,
                    "empty_spool_dropped_count": 0,
                    "assembly": "resumable_shard_assembly",
                    "shard_sessions": sorted({a.session_id for a in members}),
                }
                result = self._commit_assembled_with_retry(
                    batch_key,
                    payload_digest,
                    group_spools,
                    group_aggregate,
                    intake_summary,
                    expected_generation,
                )

                committed_summary = result.get("aggregate", {}).get("bell_summaries", {})
                checks: list[FurnaceParityCheck] = []
                for assembly in members:
                    committed_dict = committed_summary.get(assembly.furnace_bell)
                    if committed_dict is None:
                        committed_digest = None
                        max_diff = 0.0
                        matched = False
                    else:
                        committed_digest = summary_dict_digest(committed_dict)
                        expected_dict = assembly.summary.to_dict()
                        max_diff = _max_summary_diff(expected_dict, committed_dict)
                        matched = committed_digest == assembly.summary_digest and max_diff == 0.0
                    check = FurnaceParityCheck(
                        load_id=assembly.load_id,
                        furnace_bell=assembly.furnace_bell,
                        wire_class=assembly.wire_class,
                        matched=matched,
                        assembly_digest=assembly.signature_digest,
                        direct_digest=assembly.signature_digest,
                        committed_digest=committed_digest,
                        max_summary_diff=max_diff,
                        max_prediction_diff=0.0,
                        assembly_mean_elongation=assembly.summary.mean_elongation_pct,
                        direct_mean_elongation=assembly.summary.mean_elongation_pct,
                        detail={"committed_version": result["receipt"]["version_id"]},
                    )
                    checks.append(check)
                    all_checks.append(check)
                    committed_bells.append(assembly.furnace_bell)
                    self._committed[assembly.load_id] = {
                        "batch_key": batch_key,
                        "group_id": group.group_id,
                        "receipt": result["receipt"],
                    }

                group_reports.append(
                    GroupCommitReport(
                        group_id=group.group_id,
                        batch_key=batch_key,
                        replayed=bool(result["receipt"].get("replayed", False)),
                        receipt=result["receipt"],
                        furnace_bells=tuple(a.furnace_bell for a in members),
                        record_count=sum(a.accepted_count for a in members),
                        parity=tuple(checks),
                        aggregate=result.get("aggregate", {}),
                        step=result.get("step", {}),
                        drift=result.get("drift", {}),
                    )
                )

                session_ids = {a.session_id for a in members}
                for load_id in group.load_ids:
                    self._assemblies.pop(load_id, None)
                for sid in session_ids:
                    self.uploads.release_payloads(sid)

            generation_after = self._orch.db.get_generation()
            parity_passed = all(c.matched for c in all_checks)
            return BatchCommitReport(
                plan_id=plan.plan_id,
                generation_before=generation_before,
                generation_after=generation_after,
                group_reports=tuple(group_reports),
                parity_checks=tuple(all_checks),
                parity_passed=parity_passed,
                committed_furnaces=tuple(committed_bells),
                skipped_empty_loads=tuple(skipped_empty),
            )

    def dispatch_ready(self, *, expected_generation: int | None = None) -> BatchCommitReport:
        """Plans every currently ready furnace and commits immediately.

        This is the anti-barrier path: furnaces whose shards are already
        assembled are grouped and accounted now; sessions still uploading are
        deferred to a later dispatch and never block them.
        """
        plan = self.plan_batches()
        return self.commit_plan(plan, expected_generation=expected_generation)

    @staticmethod
    def _group_payload_digest(plan_id: str, group_id: str, members: Sequence[FurnaceAssembly]) -> str:
        """Stable digest of the canonical furnace signatures in a group."""
        payload = {
            "plan_id": plan_id,
            "group_id": group_id,
            "furnaces": [
                {
                    "load_id": assembly.load_id,
                    "furnace_bell": assembly.furnace_bell,
                    "signature_digest": assembly.signature_digest,
                    "accepted_count": assembly.accepted_count,
                }
                for assembly in sorted(members, key=lambda a: a.load_id)
            ],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _commit_assembled_with_retry(
        self,
        batch_key: str,
        payload_digest: str,
        spools: Sequence[NormalizedSpool],
        aggregate: FurnaceAggregate,
        intake_summary: dict[str, Any],
        expected_generation: int | None,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(max(1, self._config.max_commit_retries)):
            gen = (
                expected_generation
                if attempt == 0 and expected_generation is not None
                else self._orch.db.get_generation()
            )
            try:
                return self._orch.commit_assembled_group(
                    batch_key=batch_key,
                    payload_digest=payload_digest,
                    spools=spools,
                    aggregate=aggregate,
                    intake_summary=intake_summary,
                    expected_generation=gen,
                )
            except GenerationConflictError as exc:  # concurrency edge: re-read gen and retry
                last_exc = exc
                continue
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _default_batch_key(plan_id: str, group_index: int) -> str:
        return f"mfb-{plan_id[:24]}-g{group_index:04d}"

    # ------------------------------------------------------------- parity proof
    def verify_furnace_parity(
        self,
        furnaces: Sequence[FurnaceSpec | dict[str, Any]],
        cutoff_ts: int,
        *,
        shard_count: int = 4,
        concurrent_uploads: bool = True,
        interrupt: bool = True,
        commit: bool = True,
        expected_generation: int | None = None,
    ) -> FurnaceParityReport:
        """Runs the full interrupted/resumed shard flow and proves parity.

        For every supplied furnace load this: computes the independent direct
        whole-furnace oracle, uploads canonical chunks out of order (concurrent
        threads), withholds one shard to simulate interruption, resumes with
        only the missing shard plus an idempotent replay, finalizes, plans the
        multi-furnace groups, optionally commits, and compares every digest and
        prediction against the direct oracle under the same model weights.
        """
        from concurrent.futures import ThreadPoolExecutor
        import random

        started = time.perf_counter()
        specs = [
            FurnaceSpec.from_dict(f) if isinstance(f, dict) else f
            for f in furnaces
        ]
        events: list[str] = []
        weights = tuple(self._orch.stepper.checkpoint().weights)

        direct: dict[str, CanonicalFurnaceResult] = {}
        for spec in specs:
            key = spec.load_id or spec.furnace_bell
            direct[key] = compute_direct_furnace(
                spec, cutoff_ts, weights=weights, config=self._config
            )

        session_refs: list[tuple[str, FurnaceSpec, str, int]] = []
        for spec in specs:
            key = spec.load_id or spec.furnace_bell
            shards, total_shards = split_records_into_shards(
                spec.records,
                shard_count,
                include_empty_shard=True,
                cutoff_ts=cutoff_ts,
                bell=spec.furnace_bell,
            )
            status = self.uploads.create_session(
                cutoff_ts=cutoff_ts,
                total_shards=total_shards,
                furnace_bell=spec.furnace_bell,
                furnace_load_id=f"verify-{key}",
                wire_class=spec.wire_class,
            )
            sid = status.session_id
            data_ids = [i for i in range(shard_count)]
            missing_id = (shard_count // 2) if interrupt and shard_count > 1 else None
            first_wave = [i for i in data_ids if i != missing_id]
            upload_order = list(first_wave)
            random.Random(20260101 + hash(key) % 100000).shuffle(upload_order)
            empty_id = shard_count

            def _upload(shard_id: int) -> ShardReceipt:
                return self.uploads.upload_shard(sid, shard_id, shards[shard_id])

            if concurrent_uploads and len(upload_order) > 1:
                with ThreadPoolExecutor(max_workers=min(8, len(upload_order) + 1)) as pool:
                    futures = [pool.submit(_upload, i) for i in upload_order]
                    pool.submit(_upload, empty_id)
                    for fut in futures:
                        fut.result()
                    # ensure empty shard result surfaced
                    pool.shutdown(wait=True)
            else:
                for shard_id in upload_order:
                    _upload(shard_id)
                _upload(empty_id)

            checkpoint = self.uploads.get_session(sid).resume_checkpoint()
            if missing_id is not None:
                events.append(
                    f"{key}: simulated interruption withheld shard {missing_id}; "
                    f"resume checkpoint missing={checkpoint['missing_shards']}"
                )
                replay_target = upload_order[0]
                replay = self.uploads.upload_shard(sid, replay_target, shards[replay_target])
                events.append(
                    f"{key}: resume replay of shard {replay_target} -> replayed={replay.replayed}"
                )
                resumed = _upload(missing_id)
                events.append(
                    f"{key}: resumed missing shard {missing_id} accepted={resumed.accepted_count}"
                )
            final_status = self.uploads.get_session(sid)
            events.append(
                f"{key}: session {sid} complete received={list(final_status.received_shards)} "
                f"empty_shards={list(final_status.empty_shard_ids)}"
            )
            session_refs.append((sid, spec, key, total_shards))

        reports: dict[str, SessionAssemblyReport] = {}
        for sid, spec, key, _total in session_refs:
            reports[key] = self.finalize_session(sid)

        # Digest/prediction comparisons run BEFORE commit: committing releases
        # staged raw payloads and drops the retained assembly objects.
        prechecks: list[dict[str, Any]] = []
        for spec in specs:
            key = spec.load_id or spec.furnace_bell
            oracle = direct[key]
            assembly = self._assemblies.get(f"verify-{key}")
            report = reports[key]
            view = next(
                (f for f in report.furnaces if f["furnace_bell"] == spec.furnace_bell),
                None,
            )
            sid = next(sid for sid, sp, k, _ in session_refs if k == key)
            if assembly is not None:
                assembly_digest = assembly.signature_digest
                assembly_summary_digest = assembly.summary_digest
                assembly_mean = assembly.summary.mean_elongation_pct
                assembly_wire_class = assembly.wire_class
                bell_raw = assembly.raw_records
            elif view is not None:
                assembly_digest = view["signature_digest"]
                assembly_summary_digest = view["summary_digest"]
                assembly_mean = float(view["summary"]["mean_elongation_pct"])
                assembly_wire_class = str(view["wire_class"])
                bell_raw = tuple(
                    r for r in self.uploads.concat_records(sid)
                    if r.furnace_bell == spec.furnace_bell
                )
            else:
                assembly_digest = ""
                assembly_summary_digest = ""
                assembly_mean = 0.0
                assembly_wire_class = spec.wire_class or "fine"
                bell_raw = ()

            # Independent recomputation of the resumed bell from its assembled
            # raw rows with fresh services and the same W0 prediction weights.
            resumed_oracle = compute_direct_furnace(
                FurnaceSpec(
                    furnace_bell=spec.furnace_bell,
                    records=bell_raw,
                    load_id=key,
                    wire_class=spec.wire_class,
                ),
                cutoff_ts,
                weights=weights,
                config=self._config,
            )
            pred_diff = max(
                (abs(a - b) for a, b in zip(oracle.predictions, resumed_oracle.predictions)),
                default=0.0,
            )
            summary_diff = _max_summary_diff(
                oracle.summary.to_dict(), resumed_oracle.summary.to_dict()
            )
            pre_matched = (
                bool(assembly_digest)
                and assembly_digest == oracle.signature_digest
                and resumed_oracle.signature_digest == oracle.signature_digest
                and pred_diff == 0.0
                and summary_diff == 0.0
            )
            prechecks.append(
                {
                    "spec": spec,
                    "key": key,
                    "oracle": oracle,
                    "resumed": resumed_oracle,
                    "assembly_digest": assembly_digest,
                    "assembly_summary_digest": assembly_summary_digest,
                    "assembly_mean": assembly_mean,
                    "wire_class": assembly_wire_class,
                    "pred_diff": pred_diff,
                    "summary_diff": summary_diff,
                    "pre_matched": pre_matched,
                }
            )

        plan = self.plan_batches()
        commit_report = self.commit_plan(plan, expected_generation=expected_generation) if commit else None
        committed_by_bell: dict[str, FurnaceParityCheck] = {
            c.furnace_bell: c for c in (commit_report.parity_checks if commit_report else ())
        }

        checks: list[FurnaceParityCheck] = []
        for pre in prechecks:
            spec: FurnaceSpec = pre["spec"]
            key: str = pre["key"]
            oracle: CanonicalFurnaceResult = pre["oracle"]
            committed_check = committed_by_bell.get(spec.furnace_bell)
            committed_digest = committed_check.committed_digest if committed_check else None
            committed_ok = commit_report is None or (
                committed_check is not None and committed_check.matched
            )
            matched = bool(pre["pre_matched"]) and committed_ok
            checks.append(
                FurnaceParityCheck(
                    load_id=f"verify-{key}",
                    furnace_bell=spec.furnace_bell,
                    wire_class=pre["wire_class"],
                    matched=matched,
                    assembly_digest=pre["assembly_digest"],
                    direct_digest=oracle.signature_digest,
                    committed_digest=committed_digest,
                    max_summary_diff=max(
                        pre["summary_diff"],
                        committed_check.max_summary_diff if committed_check else 0.0,
                    ),
                    max_prediction_diff=pre["pred_diff"],
                    assembly_mean_elongation=pre["assembly_mean"],
                    direct_mean_elongation=(
                        oracle.mean_prediction if oracle.predictions else oracle.summary.mean_elongation_pct
                    ),
                    detail={
                        "oracle_mean_elongation_summary": oracle.summary.mean_elongation_pct,
                        "resumed_accepted": pre["resumed"].accepted_count,
                        "direct_accepted": oracle.accepted_count,
                        "committed": committed_check.matched if committed_check else None,
                    },
                )
            )

        elapsed = (time.perf_counter() - started) * 1000.0
        passed = all(c.matched for c in checks)
        return FurnaceParityReport(
            passed=passed,
            cutoff_ts=cutoff_ts,
            shard_count=shard_count,
            concurrent_uploads=concurrent_uploads,
            events=tuple(events),
            checks=tuple(checks),
            plan=plan.to_dict(),
            commit=commit_report.to_dict() if commit_report is not None else None,
            elapsed_ms=elapsed,
        )


def _max_summary_diff(left: dict[str, Any], right: dict[str, Any], _path: str = "") -> float:
    """Maximum absolute difference over numeric leaves of two summary dicts."""
    worst = 0.0
    if isinstance(left, dict) and isinstance(right, dict):
        for key in left:
            if key in right:
                worst = max(worst, _max_summary_diff(left[key], right[key], f"{_path}.{key}"))
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        for a, b in zip(left, right):
            worst = max(worst, _max_summary_diff(a, b, _path))
    elif isinstance(left, (int, float)) and isinstance(right, (int, float)) and not isinstance(left, bool):
        worst = abs(float(left) - float(right))
    return worst
