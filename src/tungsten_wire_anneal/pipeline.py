"""End-to-end tungsten wire bell-furnace annealing orchestration pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import threading
from typing import Any, Sequence

from tungsten_wire_anneal.anneal_grad_step.contracts import GradConfig
from tungsten_wire_anneal.anneal_grad_step.service import AnnealGradientStepper
from tungsten_wire_anneal.bell_furnace_sum.contracts import BellFoldState, FoldConfig, FurnaceAggregate
from tungsten_wire_anneal.bell_furnace_sum.service import BellFurnaceReducer
from tungsten_wire_anneal.brittle_drift_gate.contracts import DriftConfig
from tungsten_wire_anneal.brittle_drift_gate.service import BrittleDriftGateService
from tungsten_wire_anneal.ductility_shift_norm.contracts import NormConfig, NormalizedSpool
from tungsten_wire_anneal.ductility_shift_norm.service import DuctilityShiftNormalizer
from tungsten_wire_anneal.filament_ckpt_db.contracts import (
    BatchNotFoundError,
    BatchPayloadConflictError,
    CommitRequest,
)
from tungsten_wire_anneal.filament_ckpt_db.service import FilamentCheckpointDB
from tungsten_wire_anneal.furnace_batch.contracts import BatchCoordConfig
from tungsten_wire_anneal.furnace_batch.coordinator import FurnaceBatchCoordinator
from tungsten_wire_anneal.swaging_spool_intake.contracts import IntakeConfig, RawSpoolTelemetry
from tungsten_wire_anneal.swaging_spool_intake.service import SpoolIntakeService
from tungsten_wire_anneal.wire_parity_bench.contracts import ParityAuditReport
from tungsten_wire_anneal.wire_parity_bench.service import WireParityBenchService


@dataclass(frozen=True)
class PipelineConfig:
    """Unified configuration for all seven annealing pipeline subpackages."""

    db_path: str = ":memory:"
    thermal_profile: str = "bell-h2-1450c"
    intake: IntakeConfig = IntakeConfig()
    norm: NormConfig = NormConfig()
    fold: FoldConfig = FoldConfig()
    grad: GradConfig = GradConfig()
    drift: DriftConfig = DriftConfig()
    batch: BatchCoordConfig = BatchCoordConfig()
    retain_committed_spools: bool = True

    @classmethod
    def from_json_file(cls, path: Path, db_path_override: str | None = None) -> PipelineConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        svc, ik, nm, op, dr = (raw.get(k, {}) for k in ("service", "intake", "normalization", "optimization", "drift_gate"))
        bc = raw.get("batch_coordination", {})
        return cls(
            db_path=db_path_override or str(svc.get("db_path", ":memory:")),
            thermal_profile=str(svc.get("thermal_profile", "bell-h2-1450c")),
            retain_committed_spools=bool(svc.get("retain_committed_spools", True)),
            intake=IntakeConfig(int(ik.get("num_shards", 4)), float(ik.get("min_weight", 1e-6)), float(ik.get("min_temp_c", 200.0)), float(ik.get("max_temp_c", 2600.0))),
            norm=NormConfig(float(nm.get("trim_fraction", 0.25)), float(nm.get("min_scale_eps", 1e-9))),
            grad=GradConfig(float(op.get("lr_max", 0.08)), float(op.get("lr_min", 0.005)), float(op.get("momentum", 0.85)), int(op.get("max_steps", 64)), float(op.get("max_grad_norm", 2.5)), float(op.get("l2_decay", 0.0005))),
            drift=DriftConfig(float(dr.get("quarantine_z_threshold", 3.5)), float(dr.get("dewpoint_alarm_c", -35.0)), float(dr.get("softmax_temperature", 1.0)), float(dr.get("drift_alert_threshold", 0.45))),
            batch=BatchCoordConfig(
                num_shards=int(bc.get("num_shards", 4)),
                max_group_furnaces=int(bc.get("max_group_furnaces", 4)),
                max_group_records=int(bc.get("max_group_records", 4000)),
                temp_band_c=float(bc.get("temp_band_c", 25.0)),
                dewpoint_band_c=float(bc.get("dewpoint_band_c", 12.0)),
                ultra_fine_reduction_min=float(bc.get("ultra_fine_reduction_min", 26.0)),
                ultra_fine_tension_min=float(bc.get("ultra_fine_tension_min", 60.0)),
                fine_reduction_min=float(bc.get("fine_reduction_min", 21.0)),
                fine_tension_min=float(bc.get("fine_tension_min", 48.0)),
                coarse_reduction_max=float(bc.get("coarse_reduction_max", 21.0)),
                coarse_tension_max=float(bc.get("coarse_tension_max", 48.0)),
                max_commit_retries=int(bc.get("max_commit_retries", 3)),
            ),
        )


class AnnealOrchestrator:
    """Coordinates intake, normalization, folding, gradient step, drift gate, and WAL DB."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self._state_lock = threading.RLock()
        self._db = FilamentCheckpointDB(self._config.db_path, thermal_profile=self._config.thermal_profile)
        active = self._db.get_active_version()
        self._intake = SpoolIntakeService(self._config.intake)
        self._norm = DuctilityShiftNormalizer(self._config.norm, initial_version=active.version_id)
        self._reducer = BellFurnaceReducer(self._config.fold)
        self._stepper = AnnealGradientStepper(self._config.grad, active.weights, active.velocity, active.version_id, active.step_index)
        self._drift = BrittleDriftGateService(self._config.drift, active.version_id, active.thermal_profile)
        self._drift.reset_to_version(active.version_id, active.drift_baseline, active.thermal_profile)
        self._bench = WireParityBenchService(num_shards=self._config.intake.num_shards)
        self._committed_spools: dict[str, tuple[NormalizedSpool, ...]] = {}
        self._live_fold_states: dict[str, BellFoldState] = {}
        self._batch = FurnaceBatchCoordinator(orchestrator=self, config=self._config.batch)

    @property
    def config(self) -> PipelineConfig:
        return self._config

    @property
    def db(self) -> FilamentCheckpointDB:
        return self._db

    @property
    def intake(self) -> SpoolIntakeService:
        return self._intake

    @property
    def reducer(self) -> BellFurnaceReducer:
        return self._reducer

    @property
    def normalizer(self) -> DuctilityShiftNormalizer:
        return self._norm

    @property
    def stepper(self) -> AnnealGradientStepper:
        return self._stepper

    @property
    def drift_gate(self) -> BrittleDriftGateService:
        return self._drift

    @property
    def batch_coordinator(self) -> FurnaceBatchCoordinator:
        return self._batch

    # ------------------------------------------------- resumable batch facade
    def create_upload_session(self, **kwargs: Any) -> dict[str, Any]:
        """Opens a concurrent resumable shard-upload session (JSON-friendly)."""
        return self._batch.create_upload_session(**kwargs).to_dict()

    def upload_spool_shard(
        self,
        session_id: str,
        shard_id: int,
        records: Sequence[RawSpoolTelemetry | dict[str, Any]],
        shard_digest: str | None = None,
    ) -> dict[str, Any]:
        """Uploads one numbered shard; identical replays are idempotent."""
        return self._batch.upload_shard(session_id, shard_id, records, shard_digest).to_dict()

    #: Short alias matching the HTTP route vocabulary.
    upload_shard = upload_spool_shard

    def get_upload_session(self, session_id: str) -> dict[str, Any]:
        """Returns the resume checkpoint (received/missing shard ids)."""
        return self._batch.get_upload_session(session_id).to_dict()

    upload_session_status = get_upload_session
    resume_upload_checkpoint = get_upload_session

    def finalize_upload_session(self, session_id: str, force: bool = False) -> dict[str, Any]:
        """Assembles out-of-order shards into canonical per-furnace results."""
        return self._batch.finalize_session(session_id, force=force).to_dict()

    complete_upload_session = finalize_upload_session

    def plan_furnace_batches(self, **kwargs: Any) -> dict[str, Any]:
        """Asks the system planner to group currently ready furnaces with basis."""
        return self._batch.plan_batches(**kwargs).to_dict()

    plan_batches = plan_furnace_batches

    def commit_furnace_batches(
        self,
        plan_id: str | None = None,
        *,
        dispatch: bool = False,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        """Commits a planned batch (or plans+dispatches all ready furnaces)."""
        if dispatch or plan_id is None:
            report = self._batch.dispatch_ready(expected_generation=expected_generation)
        else:
            report = self._batch.commit_plan(plan_id, expected_generation=expected_generation)
        return report.to_dict()

    commit_batch_plan = commit_furnace_batches
    dispatch_furnace_batches = commit_furnace_batches

    def verify_furnace_parity(
        self,
        furnaces: Sequence[Any],
        cutoff_ts: int,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Runs the interrupted/resumed shard flow and proves per-furnace parity."""
        return self._batch.verify_furnace_parity(furnaces, cutoff_ts, **kwargs).to_dict()

    # Additional verb aliases covering common call-site vocabularies.
    def start_upload_session(self, **kwargs: Any) -> dict[str, Any]:
        return self.create_upload_session(**kwargs)

    open_upload_session = start_upload_session

    def submit_spool_shard(
        self,
        session_id: str,
        shard_id: int,
        records: Sequence[RawSpoolTelemetry | dict[str, Any]],
        shard_digest: str | None = None,
    ) -> dict[str, Any]:
        return self.upload_spool_shard(session_id, shard_id, records, shard_digest)

    receive_shard = submit_spool_shard

    def get_upload_status(self, session_id: str) -> dict[str, Any]:
        return self.get_upload_session(session_id)

    upload_session = get_upload_status

    def assemble_upload_session(self, session_id: str, force: bool = False) -> dict[str, Any]:
        return self.finalize_upload_session(session_id, force=force)

    complete_shard_upload = assemble_upload_session

    def create_batch_plan(self, **kwargs: Any) -> dict[str, Any]:
        return self.plan_furnace_batches(**kwargs)

    build_batch_plan = create_batch_plan

    def execute_batch_plan(
        self,
        plan_id: str | None = None,
        *,
        dispatch: bool = False,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        return self.commit_furnace_batches(
            plan_id, dispatch=dispatch, expected_generation=expected_generation
        )

    run_batch_plan = execute_batch_plan

    def commit_batch(
        self, batch_key: str, raw_records: Sequence[RawSpoolTelemetry], cutoff_ts: int,
        expected_generation: int | None = None, thermal_profile: str | None = None,
    ) -> dict[str, Any]:
        """Executes intake -> per-bell norm -> fold -> drift -> grad -> WAL ledger commit.

        Normalization anchors are fitted per furnace bell over the complete
        accepted cohort, so a batch that mixes several furnaces (for example a
        coarse-wire bell together with an ultra-fine-wire bell) cannot change
        any individual furnace's coordinates or prediction; each bell matches
        its standalone whole-furnace calculation.
        """
        with self._state_lock:
            return self._commit_batch_locked(
                batch_key, raw_records, cutoff_ts, expected_generation, thermal_profile
            )

    def _commit_batch_locked(
        self, batch_key: str, raw_records: Sequence[RawSpoolTelemetry], cutoff_ts: int,
        expected_generation: int | None, thermal_profile: str | None,
    ) -> dict[str, Any]:
        """Internal commit body; caller holds ``_state_lock``."""
        intake_res = self._intake.ingest(raw_records, cutoff_ts=cutoff_ts)
        existing = self._db.get_commit(batch_key)
        if existing is not None:
            if str(existing["payload_digest"]) != intake_res.payload_digest:
                raise BatchPayloadConflictError(f"batch_key '{batch_key}' already committed with different payload")
            snap = self._db.get_snapshot(limit=5)
            return {
                "receipt": {"batch_key": str(existing["batch_key"]), "version_id": int(existing["version_id"]), "generation": int(existing["generation"]), "status": str(existing["status"]), "replayed": True, "spool_count": int(existing["spool_count"]), "payload_digest": str(existing["payload_digest"])},
                "intake": {"accepted_count": len(intake_res.accepted), "rejected_count": len(intake_res.rejected), "leader_masked_count": intake_res.leader_masked_count, "future_dropped_count": intake_res.future_dropped_count},
                "active_version": snap.active_version.to_dict(),
            }

        active = self._db.get_active_version()
        profile = thermal_profile or active.thermal_profile
        norm_out = self._norm.fit_and_transform_per_bell(intake_res.accepted, version_id=active.version_id)
        aggregate = self._reducer.fold(norm_out.spools)
        drift_dec = self._drift.evaluate_aggregate(aggregate, version_id=active.version_id, thermal_profile=profile)
        healthy = self._drift.filter_healthy_spools(norm_out.spools, drift_dec)
        self._stepper.stage_micro_batch(healthy, version_id=active.version_id)
        step_res = self._stepper.apply_staged_step(version_id=active.version_id)

        req = CommitRequest(
            batch_key=batch_key, payload_digest=intake_res.payload_digest, spool_count=len(norm_out.spools),
            aggregate_json=json.dumps(aggregate.to_dict()),
            record_keys=tuple(f"{s.furnace_bell}:{s.spool_id}:{s.pass_seq}" for s in norm_out.spools),
            new_weights=step_res.updated_weights, new_velocity=step_res.updated_velocity,
            new_step_index=step_res.step_index, new_drift_baseline=drift_dec.updated_baseline,
            thermal_profile=profile, expected_generation=expected_generation,
        )
        try:
            receipt = self._db.commit_batch(req)
        except Exception:
            self._sync_modules_to_version(active.version_id)
            raise

        self._sync_modules_to_version(receipt.version_id, keep_norm_cache=True)
        if self._config.retain_committed_spools:
            self._committed_spools[batch_key] = norm_out.spools
        self._live_fold_states = self._reducer.merge_state_maps([self._live_fold_states, aggregate.bell_states])
        return {
            "receipt": receipt.to_dict(),
            "intake": {"accepted_count": len(intake_res.accepted), "rejected_count": len(intake_res.rejected), "leader_masked_count": intake_res.leader_masked_count, "future_dropped_count": intake_res.future_dropped_count, "non_finite_dropped_count": intake_res.non_finite_dropped_count, "empty_spool_dropped_count": intake_res.empty_spool_count},
            "aggregate": aggregate.to_dict(),
            "step": step_res.to_dict(),
            "drift": drift_dec.to_dict(),
        }

    def commit_assembled_group(
        self,
        *,
        batch_key: str,
        payload_digest: str,
        spools: Sequence[NormalizedSpool],
        aggregate: FurnaceAggregate,
        intake_summary: dict[str, Any],
        expected_generation: int | None = None,
        thermal_profile: str | None = None,
    ) -> dict[str, Any]:
        """Persists a group already canonically assembled by the batch coordinator.

        This is the single-numerical-pass entry point for the resumable shard
        flow: the coordinator has already run per-bell normalization and the
        compensated fold over the complete furnace cohorts, so the commit must
        not re-normalize or re-fold (which would both double latency and risk
        order-dependent drift).  Drift evaluation, the gradient step, the WAL
        transaction, fencing sync, and idempotency are identical to
        :meth:`commit_batch`.
        """
        with self._state_lock:
            existing = self._db.get_commit(batch_key)
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise BatchPayloadConflictError(
                        f"batch_key '{batch_key}' already committed with different payload"
                    )
                return {
                    "receipt": {
                        "batch_key": str(existing["batch_key"]),
                        "version_id": int(existing["version_id"]),
                        "generation": int(existing["generation"]),
                        "status": str(existing["status"]),
                        "replayed": True,
                        "spool_count": int(existing["spool_count"]),
                        "payload_digest": str(existing["payload_digest"]),
                    },
                    "intake": intake_summary,
                    "active_version": self._db.get_snapshot(limit=5).active_version.to_dict(),
                }

            active = self._db.get_active_version()
            profile = thermal_profile or active.thermal_profile
            drift_dec = self._drift.evaluate_aggregate(
                aggregate, version_id=active.version_id, thermal_profile=profile
            )
            healthy = self._drift.filter_healthy_spools(spools, drift_dec)
            self._stepper.stage_micro_batch(healthy, version_id=active.version_id)
            step_res = self._stepper.apply_staged_step(version_id=active.version_id)

            req = CommitRequest(
                batch_key=batch_key,
                payload_digest=payload_digest,
                spool_count=len(spools),
                aggregate_json=json.dumps(aggregate.to_dict()),
                record_keys=tuple(
                    f"{s.furnace_bell}:{s.spool_id}:{s.pass_seq}" for s in spools
                ),
                new_weights=step_res.updated_weights,
                new_velocity=step_res.updated_velocity,
                new_step_index=step_res.step_index,
                new_drift_baseline=drift_dec.updated_baseline,
                thermal_profile=profile,
                expected_generation=expected_generation,
            )
            try:
                receipt = self._db.commit_batch(req)
            except Exception:
                self._sync_modules_to_version(active.version_id)
                raise

            self._sync_modules_to_version(receipt.version_id, keep_norm_cache=True)
            spool_tuple = tuple(spools)
            if self._config.retain_committed_spools:
                self._committed_spools[batch_key] = spool_tuple
            self._live_fold_states = self._reducer.merge_state_maps(
                [self._live_fold_states, aggregate.bell_states]
            )
            return {
                "receipt": receipt.to_dict(),
                "intake": intake_summary,
                "aggregate": aggregate.to_dict(),
                "step": step_res.to_dict(),
                "drift": drift_dec.to_dict(),
            }

    def _sync_modules_to_version(self, version_id: int, keep_norm_cache: bool = False) -> None:
        ver = self._db.get_version(version_id)
        if not keep_norm_cache:
            self._norm.reset_for_version(ver.version_id)
        self._stepper.rollback_to_version(ver.version_id, ver.weights, ver.velocity, ver.step_index)
        self._drift.reset_to_version(ver.version_id, ver.drift_baseline, ver.thermal_profile)

    def retract_batch(self, batch_key: str, reason: str = "late_telemetry_retraction", expected_generation: int | None = None) -> dict[str, Any]:
        """Retracts a previously committed spool batch and updates aggregate state."""
        with self._state_lock:
            spools = self._committed_spools.get(batch_key)
            if spools is None:
                raise BatchNotFoundError(f"Batch '{batch_key}' not tracked in active fold state")
            updated_agg, delta = self._reducer.retract_spools(self._live_fold_states, spools)
            retraction = self._db.record_retraction(batch_key, reason, json.dumps(delta.to_dict()), expected_generation=expected_generation)
            self._live_fold_states = dict(updated_agg.bell_states)
            del self._committed_spools[batch_key]
            return {"retraction": retraction.to_dict(), "delta": delta.to_dict(), "remaining_aggregate": updated_agg.to_dict()}

    def rollback_to_version(self, target_version: int, expected_generation: int | None = None) -> dict[str, Any]:
        """Atomically rolls back WAL ledger and fences norm, grad, and drift modules."""
        with self._state_lock:
            report = self._db.rollback_to_version(target_version, expected_generation=expected_generation)
            self._sync_modules_to_version(report.restored_version.version_id, keep_norm_cache=False)
            for batch_key in report.rolled_back_batches:
                self._committed_spools.pop(batch_key, None)
            remaining = [s for batch in self._committed_spools.values() for s in batch]
            self._live_fold_states = self._reducer.fold_to_states(remaining)
            return {
                "rollback": report.to_dict(),
                "norm_state": self._norm.get_cached_summary(),
                "stepper_state": self._stepper.checkpoint().to_dict(),
                "staged_spools": self._stepper.staged_buffer.spool_count,
                "drift_state": self._drift.snapshot().to_dict(),
            }

    def get_ledger_state(self, limit: int = 20) -> dict[str, Any]:
        """Returns consolidated ledger, model checkpoint, and drift state."""
        return {
            "ledger": self._db.get_snapshot(limit=limit).to_dict(),
            "stepper_checkpoint": self._stepper.checkpoint().to_dict(),
            "staged_spools": self._stepper.staged_buffer.spool_count,
            "drift_snapshot": self._drift.snapshot().to_dict(),
            "norm_cohorts": list(self._norm.cached_cohorts),
        }

    def run_parity_audit(self, raw_records: Sequence[RawSpoolTelemetry] | None = None, cutoff_ts: int | None = None) -> ParityAuditReport:
        """Runs six-mode execution parity on supplied or deterministic sample records."""
        ts = 1733800000 if cutoff_ts is None else cutoff_ts
        records = list(raw_records) if raw_records is not None else self._bench.generate_synthetic_spools(24, base_ts=ts, seed=1515)
        return self._bench.run_six_mode_parity(records, cutoff_ts=ts)

    def load_sample_dataset(self, count: int = 24, base_ts: int = 1733800000) -> list[RawSpoolTelemetry]:
        return self._bench.generate_synthetic_spools(count=count, base_ts=base_ts, seed=1515)

    def close(self) -> None:
        self._db.close()
