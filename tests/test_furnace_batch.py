"""Tests for resumable concurrent shard upload, multi-furnace batch planning,
per-furnace parity, empty-shard accounting, HTTP endpoints, and performance.

These tests encode the operational invariants from the task brief:

* interrupted transfers resume from a server-side shard checkpoint;
* shards arrive out of order and concurrently without losing or duplicating;
* out-of-order shard aggregation reproduces the direct whole-furnace prediction;
* adding an ultra-fine furnace never changes a coarse furnace's result;
* shards containing only empty/leader spools are stored but never accounted;
* the system planner groups compatible furnaces with explicit rationale and
  never blocks ready furnaces on unfinished ones;
* large-batch latency and tracemalloc peak stay within the existing baseline.
"""

from __future__ import annotations

import io
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout

from tungsten_wire_anneal.anneal_grad_step.contracts import GradConfig
from tungsten_wire_anneal.anneal_grad_step.service import AnnealGradientStepper
from tungsten_wire_anneal.cli import main as cli_main
from tungsten_wire_anneal.furnace_batch.contracts import (
    BatchCoordConfig,
    FurnaceReadiness,
    FurnaceSpec,
    ShardConflictError,
    UploadSessionIncompleteError,
    UploadSessionNotFoundError,
)
from tungsten_wire_anneal.furnace_batch.coordinator import (
    FurnaceBatchCoordinator,
    compute_direct_furnace,
    split_records_into_shards,
)
from tungsten_wire_anneal.furnace_batch.flow import (
    generate_class_furnace_load,
    run_batch_scale_benchmark,
)
from tungsten_wire_anneal.furnace_batch.planner import FurnaceBatchPlanner
from tungsten_wire_anneal.furnace_batch.upload_service import ResumableSpoolUploadService
from tungsten_wire_anneal.http_api import AnnealRequestDispatcher
from tungsten_wire_anneal.pipeline import AnnealOrchestrator, PipelineConfig
from tungsten_wire_anneal.swaging_spool_intake.contracts import RawSpoolTelemetry

TS = 1733800000


def raw_spool(
    spool_id: str,
    bell: str = "bell-A1",
    seq: int = 1,
    cycle_ts: int = TS - 600,
    *,
    wire_class: str = "coarse",
    elongation: float = 3.9,
    **overrides: object,
) -> RawSpoolTelemetry:
    """Builds a valid in-causal-window telemetry row."""
    if wire_class == "ultra_fine":
        temp, dew, red, tens = 1435.0, -47.5, 30.5, 72.0
    elif wire_class == "fine":
        temp, dew, red, tens = 1446.0, -50.5, 22.5, 49.0
    else:
        temp, dew, red, tens = 1452.0, -52.0, 16.5, 38.0
    params: dict[str, object] = dict(
        furnace_bell=bell,
        spool_id=spool_id,
        pass_seq=seq,
        cycle_ts=cycle_ts,
        anneal_temp_c=temp,
        h2_dewpoint_c=dew,
        draw_reduction_pct=red,
        spool_tension_n=tens,
        elongation_pct=elongation,
        is_leader_wire=False,
        weight=1.0,
    )
    params.update(overrides)
    return RawSpoolTelemetry(**params)  # type: ignore[arg-type]


def make_orchestrator() -> AnnealOrchestrator:
    return AnnealOrchestrator(PipelineConfig(db_path=":memory:"))


class TestResumableUploadService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ResumableSpoolUploadService()

    def test_resume_checkpoint_reports_missing_shards_and_replays(self) -> None:
        status = self.svc.create_session(cutoff_ts=TS, total_shards=4)
        sid = status.session_id
        shards = {
            i: [raw_spool(f"W-{i}-{j}", seq=j) for j in range(3)]
            for i in range(4)
        }
        self.svc.upload_shard(sid, 0, shards[0])
        self.svc.upload_shard(sid, 1, shards[1])
        self.svc.upload_shard(sid, 3, shards[3])

        checkpoint = self.svc.get_session(sid).resume_checkpoint()
        self.assertEqual(checkpoint["missing_shards"], [2])
        self.assertFalse(checkpoint["all_shards_received"])
        self.assertEqual(checkpoint["next_action"], "upload_missing_shards")

        replay = self.svc.upload_shard(sid, 0, shards[0])
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.shard_digest, self.svc.get_session(sid).shards[0].shard_digest)

        resumed = self.svc.upload_shard(sid, 2, shards[2])
        self.assertFalse(resumed.replayed)
        final = self.svc.get_session(sid)
        self.assertEqual(final.missing_shards, ())
        self.assertEqual(final.received_shards, (0, 1, 2, 3))
        self.assertEqual(final.record_count, 12)
        self.assertEqual(final.accepted_count, 12)

    def test_shard_id_reuse_with_mutated_payload_conflicts(self) -> None:
        status = self.svc.create_session(cutoff_ts=TS, total_shards=2)
        sid = status.session_id
        self.svc.upload_shard(sid, 0, [raw_spool("W-1")])
        with self.assertRaises(ShardConflictError):
            self.svc.upload_shard(sid, 0, [raw_spool("W-DIFFERENT")])
        with self.assertRaises(ShardConflictError):
            self.svc.upload_shard(sid, 1, [raw_spool("W-2")], shard_digest="0" * 64)

    def test_concurrent_out_of_order_uploads_are_lossless(self) -> None:
        n_shards = 16
        status = self.svc.create_session(cutoff_ts=TS, total_shards=n_shards)
        sid = status.session_id

        def upload(i: int) -> object:
            rows = [raw_spool(f"C-{i}-{j}", bell="bell-C", seq=j) for j in range(5)]
            return self.svc.upload_shard(sid, i, rows)

        with ThreadPoolExecutor(max_workers=8) as pool:
            receipts = list(pool.map(upload, range(n_shards)))
        self.assertTrue(all(r.accounted for r in receipts))  # type: ignore[attr-defined]

        final = self.svc.get_session(sid)
        self.assertEqual(final.received_shards, tuple(range(n_shards)))
        self.assertEqual(final.record_count, n_shards * 5)

        # Concurrent identical re-uploads are all idempotent replays.
        shard0 = [raw_spool(f"C-0-{j}", bell="bell-C", seq=j) for j in range(5)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            replays = list(pool.map(lambda _: self.svc.upload_shard(sid, 0, shard0), range(8)))
        self.assertTrue(all(r.replayed for r in replays))

    def test_empty_only_shards_are_never_accounted(self) -> None:
        status = self.svc.create_session(cutoff_ts=TS, total_shards=3)
        sid = status.session_id

        empty_payload = self.svc.upload_shard(sid, 0, [])
        self.assertTrue(empty_payload.empty)
        self.assertFalse(empty_payload.accounted)
        self.assertEqual(empty_payload.accepted_count, 0)

        padding_only = [
            RawSpoolTelemetry(
                "bell-E", "LEADER-1", 0, TS - 5, 1450.0, -52.0, 18.0, 40.0, 2.0, True, 1.0
            ),
            RawSpoolTelemetry(
                "bell-E", "EMPTY-AXIS", 0, TS - 4, 1450.0, -52.0, 18.0, 40.0, 0.0,
                False, 1.0, is_empty_spool=True,
            ),
        ]
        padding_receipt = self.svc.upload_shard(sid, 1, padding_only)
        self.assertTrue(padding_receipt.empty)
        self.assertFalse(padding_receipt.accounted)

        good = self.svc.upload_shard(sid, 2, [raw_spool("W-OK", bell="bell-E")])
        self.assertTrue(good.accounted)

        session = self.svc.get_session(sid)
        self.assertEqual(session.empty_shard_ids, (0, 1))
        self.assertTrue(session.accounted)
        self.assertEqual(session.accepted_count, 1)

        # A session consisting solely of empty shards is not accounted at all.
        empty_session = self.svc.create_session(cutoff_ts=TS, total_shards=1)
        receipt = self.svc.upload_shard(empty_session.session_id, 0, padding_only)
        self.assertFalse(receipt.accounted)
        self.assertFalse(self.svc.get_session(empty_session.session_id).accounted)

    def test_unknown_session_and_incomplete_finalize_guards(self) -> None:
        with self.assertRaises(UploadSessionNotFoundError):
            self.svc.get_session("does-not-exist")

        orch = make_orchestrator()
        try:
            coord = FurnaceBatchCoordinator(orch, upload_service=self.svc)
            status = coord.create_upload_session(cutoff_ts=TS, total_shards=3)
            coord.upload_shard(status.session_id, 0, [raw_spool("W-1")])
            with self.assertRaises(UploadSessionIncompleteError):
                coord.finalize_session(status.session_id)
            report = coord.finalize_session(status.session_id, force=True)
            self.assertTrue(report.accounted)
        finally:
            orch.close()


class TestWholeFurnaceParity(unittest.TestCase):
    def test_full_resume_flow_matches_direct_whole_furnace_exactly(self) -> None:
        orch = make_orchestrator()
        try:
            coord = FurnaceBatchCoordinator(orch)
            coarse = generate_class_furnace_load("bell-coarse-A", "coarse", 24, TS, seed=3101)
            ultra = generate_class_furnace_load("bell-ultra-B", "ultra_fine", 24, TS, seed=3202)
            specs = [
                FurnaceSpec("bell-coarse-A", tuple(coarse), load_id="coarse-load", wire_class="coarse"),
                FurnaceSpec("bell-ultra-B", tuple(ultra), load_id="ultra-load", wire_class="ultra_fine"),
            ]
            report = coord.verify_furnace_parity(
                specs,
                TS,
                shard_count=4,
                concurrent_uploads=True,
                interrupt=True,
                commit=True,
            )
            self.assertTrue(report.passed, msg=json.dumps(report.to_dict(), default=str)[:2000])
            self.assertEqual(len(report.checks), 2)
            for check in report.checks:
                self.assertTrue(check.matched, check)
                self.assertEqual(check.max_prediction_diff, 0.0)
                self.assertEqual(check.max_summary_diff, 0.0)
                self.assertEqual(check.assembly_digest, check.direct_digest)
            self.assertTrue(report.commit is not None and report.commit["parity_passed"])
            # Two incompatible wire classes -> two groups, two ledger versions.
            self.assertEqual(report.commit["group_count"], 2)
            self.assertEqual(
                report.commit["generation_after"],
                report.commit["generation_before"] + 2,
            )
            event_blob = "\n".join(report.events)
            self.assertIn("missing=[2]", event_blob)
            self.assertIn("replayed=True", event_blob)
            self.assertIn("empty_shards=[4]", event_blob)
        finally:
            orch.close()

    def test_granular_out_of_order_shards_reproduce_direct_predictions(self) -> None:
        orch = make_orchestrator()
        try:
            coord = FurnaceBatchCoordinator(orch)
            records = generate_class_furnace_load("bell-C", "coarse", 20, TS, seed=5505)
            weights = (0.02, -0.015, 0.03, 0.005, 3.8)
            oracle = compute_direct_furnace(
                FurnaceSpec("bell-C", tuple(records), wire_class="coarse"),
                TS,
                weights=weights,
            )

            shards, total = split_records_into_shards(records, 3, include_empty_shard=False)
            status = coord.create_upload_session(
                cutoff_ts=TS,
                total_shards=total,
                furnace_bell="bell-C",
                furnace_load_id="furnace-C",
                wire_class="coarse",
            )
            for shard_id in (2, 0, 1):  # deliberately out of order
                coord.upload_shard(status.session_id, shard_id, shards[shard_id])

            report = coord.finalize_session(status.session_id)
            self.assertTrue(report.accounted)
            assembly = coord.assemblies["furnace-C"]
            self.assertEqual(assembly.signature_digest, oracle.signature_digest)
            self.assertEqual(assembly.summary.to_dict(), oracle.summary.to_dict())

            stepper = AnnealGradientStepper(GradConfig(), initial_weights=weights)  # type: ignore[arg-type]
            assembly_preds = [stepper.predict_elongation(spool) for spool in assembly.spools]
            self.assertEqual(assembly_preds, list(oracle.predictions))

            plan = coord.plan_batches()
            commit_report = coord.commit_plan(plan)
            self.assertTrue(commit_report.parity_passed)
            self.assertEqual(orch.db.get_snapshot().commit_count, 1)

            # Re-committing the same deterministic plan is an idempotent replay.
            replay_report = coord.commit_plan(plan)
            self.assertEqual(len(replay_report.group_reports), 1)
            self.assertTrue(replay_report.group_reports[0].replayed)
            self.assertEqual(orch.db.get_snapshot().commit_count, 1)
        finally:
            orch.close()

    def test_empty_session_finalizes_without_ledger_entry(self) -> None:
        orch = make_orchestrator()
        try:
            coord = FurnaceBatchCoordinator(orch)
            status = coord.create_upload_session(cutoff_ts=TS, total_shards=1)
            coord.upload_shard(
                status.session_id,
                0,
                [RawSpoolTelemetry(
                    "bell-E", "LEADER", 0, TS - 5, 1450.0, -52.0, 18.0, 40.0, 2.0, True, 1.0
                )],
            )
            report = coord.finalize_session(status.session_id)
            self.assertFalse(report.accounted)
            self.assertEqual(report.furnaces, ())
            commit = coord.dispatch_ready()
            self.assertEqual(commit.group_reports, ())
            self.assertTrue(commit.parity_passed)
            self.assertEqual(orch.db.get_snapshot().commit_count, 0)
        finally:
            orch.close()


class TestCrossFurnaceIsolation(unittest.TestCase):
    def test_mixed_coarse_ultra_commit_leaves_coarse_summary_identical(self) -> None:
        coarse = generate_class_furnace_load("bell-coarse-A", "coarse", 18, TS, seed=3101)
        ultra = generate_class_furnace_load("bell-ultra-B", "ultra_fine", 18, TS, seed=3202)

        orch_alone = make_orchestrator()
        try:
            alone = orch_alone.commit_batch(
                "coarse-alone", coarse, cutoff_ts=TS, expected_generation=0
            )["aggregate"]["bell_summaries"]["bell-coarse-A"]
        finally:
            orch_alone.close()

        orch_mixed = make_orchestrator()
        try:
            mixed_result = orch_mixed.commit_batch(
                "mixed-coarse-ultra", coarse + ultra, cutoff_ts=TS, expected_generation=0
            )
            mixed = mixed_result["aggregate"]["bell_summaries"]["bell-coarse-A"]
            ultra_summary = mixed_result["aggregate"]["bell_summaries"]["bell-ultra-B"]
        finally:
            orch_mixed.close()

        # The headline defect: merging the ultra-fine furnace must not move the
        # coarse furnace's finalized prediction statistics at all.
        self.assertEqual(mixed, alone)
        self.assertNotEqual(ultra_summary["mean_temp_c"], alone["mean_temp_c"])
        self.assertEqual(mixed["mean_elongation_pct"], alone["mean_elongation_pct"])

    def test_flow_isolation_witness_reports_zero_coordinate_diff(self) -> None:
        from tungsten_wire_anneal.furnace_batch.flow import (
            build_demo_furnaces,
            _cross_furnace_isolation_witness,
        )

        orch = make_orchestrator()
        try:
            coord = FurnaceBatchCoordinator(orch)
            furnaces = build_demo_furnaces(spools_per_furnace=12, furnace_count=2, base_ts=TS)
            witness = _cross_furnace_isolation_witness(coord, furnaces, TS)
            self.assertTrue(witness["matched"], witness)
            self.assertEqual(witness["max_normalized_coord_diff"], 0.0)
            self.assertEqual(
                witness["coarse_alone_signature"],
                witness["coarse_in_mixed_batch_signature"],
            )
        finally:
            orch.close()


class TestFurnaceBatchPlanner(unittest.TestCase):
    def readiness(
        self,
        load_id: str,
        bell: str,
        wire_class: str,
        mean_temp: float,
        *,
        accepted: int = 20,
        ready: bool = True,
        received: int = 0,
        total: int = 0,
    ) -> FurnaceReadiness:
        return FurnaceReadiness(
            load_id=load_id,
            furnace_bell=bell,
            cutoff_ts=TS,
            record_count=accepted,
            accepted_count=accepted,
            wire_class=wire_class,
            mean_temp_c=mean_temp,
            ready=ready,
            received_shards=received,
            total_shards=total,
        )

    def test_groups_compatible_furnaces_with_rationale_and_defers_pending(self) -> None:
        planner = FurnaceBatchPlanner(BatchCoordConfig())
        loads = [
            self.readiness("c0", "bell-coarse-0", "coarse", 1451.0),
            self.readiness("c1", "bell-coarse-1", "coarse", 1452.5),
            self.readiness("u0", "bell-ultra-0", "ultra_fine", 1435.0),
            self.readiness(
                "p0", "bell-late", "coarse", 1450.0,
                ready=False, received=2, total=4,
            ),
        ]
        plan = planner.plan(loads)

        merged = [g for g in plan.groups if g.furnace_count > 1]
        self.assertEqual(len(merged), 1)
        self.assertEqual(set(merged[0].furnace_bells), {"bell-coarse-0", "bell-coarse-1"})
        self.assertGreater(merged[0].compatibility_score, 0.9)
        rationale_blob = " | ".join(merged[0].rationale)
        self.assertIn("compatible_wire_class:coarse", rationale_blob)
        self.assertIn("thermal_band", rationale_blob)
        self.assertIn("per_furnace_isolation", rationale_blob)
        self.assertTrue(all(g.rationale for g in plan.groups))

        self.assertEqual(len(plan.deferred), 1)
        self.assertEqual(plan.deferred[0].furnace_bell, "bell-late")
        self.assertIn("shard_progress=2/4", plan.deferred[0].reasons[1])
        self.assertTrue(any("barrier" in line for line in plan.deferred[0].reasons))

        # Deterministic under permuted input.
        plan_rev = planner.plan(list(reversed(loads)))
        self.assertEqual(plan_rev.plan_digest, plan.plan_digest)
        self.assertEqual(
            [g.group_id for g in plan_rev.groups],
            [g.group_id for g in plan.groups],
        )
        self.assertEqual(
            [g.furnace_bells for g in plan_rev.groups],
            [g.furnace_bells for g in plan.groups],
        )

    def test_oversized_furnace_keeps_standalone_group_and_is_never_split(self) -> None:
        planner = FurnaceBatchPlanner(BatchCoordConfig(max_group_records=100))
        plan = planner.plan([
            self.readiness("big", "bell-big", "coarse", 1450.0, accepted=500),
            self.readiness("small", "bell-small", "coarse", 1450.0, accepted=10),
        ])
        big_groups = [g for g in plan.groups if "bell-big" in g.furnace_bells]
        self.assertEqual(len(big_groups), 1)
        self.assertEqual(big_groups[0].furnace_count, 1)
        self.assertTrue(any("capacity" in r for r in big_groups[0].rationale))

    def test_dispatch_commits_ready_furnace_without_waiting_for_pending(self) -> None:
        orch = make_orchestrator()
        try:
            coord = FurnaceBatchCoordinator(orch)
            ready = coord.create_upload_session(
                cutoff_ts=TS, total_shards=1,
                furnace_bell="bell-ready", furnace_load_id="ready-load", wire_class="coarse",
            )
            coord.upload_shard(
                ready.session_id, 0,
                [raw_spool(f"R-{i}", bell="bell-ready", seq=i) for i in range(6)],
            )
            coord.finalize_session(ready.session_id)

            late = coord.create_upload_session(
                cutoff_ts=TS, total_shards=4,
                furnace_bell="bell-late", furnace_load_id="late-load", wire_class="ultra_fine",
            )

            first = coord.dispatch_ready()
            self.assertEqual(len(first.group_reports), 1)
            self.assertEqual(first.committed_furnaces, ("bell-ready",))
            self.assertEqual(orch.db.get_snapshot().commit_count, 1)

            for shard_id in range(4):
                coord.upload_shard(
                    late.session_id, shard_id,
                    [raw_spool(f"L-{shard_id}-{j}", bell="bell-late", wire_class="ultra_fine", seq=j)
                     for j in range(3)],
                )
            coord.finalize_session(late.session_id)
            second = coord.dispatch_ready()
            self.assertEqual(len(second.group_reports), 1)
            self.assertEqual(second.committed_furnaces, ("bell-late",))
            self.assertEqual(orch.db.get_snapshot().commit_count, 2)
        finally:
            orch.close()


class TestFurnaceBatchHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.orch = make_orchestrator()
        self.disp = AnnealRequestDispatcher(self.orch)

    def tearDown(self) -> None:
        self.orch.close()

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        return self.disp.dispatch("POST", path, json.dumps(payload).encode("utf-8"))

    def _get(self, path: str) -> tuple[int, dict]:
        return self.disp.dispatch("GET", path, b"")

    def test_http_resume_plan_commit_and_verify_endpoints(self) -> None:
        records = [r.to_dict() for r in generate_class_furnace_load(
            "bell-coarse-A", "coarse", 10, TS, seed=9901
        )]
        status, body = self._post("/api/v1/uploads/sessions", {
            "cutoff_ts": TS,
            "total_shards": 2,
            "furnace_bell": "bell-coarse-A",
            "furnace_load_id": "http-coarse",
            "wire_class": "coarse",
        })
        self.assertEqual(status, 200)
        sid = body["session_id"]
        half = len(records) // 2

        st1, r1 = self._post(f"/api/v1/uploads/sessions/{sid}/shards",
                             {"shard_id": 0, "records": records[:half]})
        self.assertEqual(st1, 200)
        self.assertFalse(r1["empty"])

        st_status, status_body = self._get(f"/api/v1/uploads/sessions/{sid}")
        self.assertEqual(st_status, 200)
        self.assertEqual(list(status_body["missing_shards"]), [1])

        # Mutated reuse of shard 0 is a 409 conflict.
        st_conflict, err = self._post(
            f"/api/v1/uploads/sessions/{sid}/shards",
            {"shard_id": 0, "records": records[half:]},
        )
        self.assertEqual(st_conflict, 409)
        self.assertEqual(err["error"], "ShardConflictError")

        st2, _ = self._post(f"/api/v1/uploads/sessions/{sid}/shards",
                             {"shard_id": 1, "records": records[half:]})
        self.assertEqual(st2, 200)
        st_replay, replay = self._post(
            f"/api/v1/uploads/sessions/{sid}/shards",
            {"shard_id": 1, "records": records[half:]},
        )
        self.assertEqual(st_replay, 200)
        self.assertTrue(replay["replayed"])

        st_final, final = self._post(f"/api/v1/uploads/sessions/{sid}/finalize", {})
        self.assertEqual(st_final, 200)
        self.assertTrue(final["accounted"])
        self.assertEqual(len(final["furnaces"]), 1)

        st_plan, plan = self._post("/api/v1/batches/plan", {})
        self.assertEqual(st_plan, 200)
        self.assertTrue(plan["groups"])
        self.assertTrue(all(g["rationale"] for g in plan["groups"]))

        st_commit, commit = self._post("/api/v1/batches/commit", {"dispatch": True})
        self.assertEqual(st_commit, 200)
        self.assertTrue(commit["parity_passed"])

        st_404, missing = self._get("/api/v1/uploads/sessions/does-not-exist")
        self.assertEqual(st_404, 404)
        self.assertEqual(missing["error"], "UploadSessionNotFoundError")

        ultra_records = [r.to_dict() for r in generate_class_furnace_load(
            "bell-ultra-B", "ultra_fine", 8, TS, seed=77
        )]
        st_verify, report = self._post("/api/v1/furnace-batch/verify", {
            "cutoff_ts": TS,
            "furnaces": [{
                "furnace_bell": "bell-ultra-B",
                "wire_class": "ultra_fine",
                "records": ultra_records,
            }],
            "shard_count": 2,
            "concurrent_uploads": False,
            "interrupt": True,
        })
        self.assertEqual(st_verify, 200)
        self.assertTrue(report["passed"], msg=json.dumps(report, default=str)[:1200])

    def test_concurrent_dispatcher_shard_uploads(self) -> None:
        status, body = self._post("/api/v1/uploads/sessions", {
            "cutoff_ts": TS, "total_shards": 12,
        })
        self.assertEqual(status, 200)
        sid = body["session_id"]

        def upload(i: int) -> tuple[int, dict]:
            rows = [raw_spool(f"H-{i}-{j}", bell="bell-H", seq=j).to_dict() for j in range(4)]
            return self.disp.dispatch(
                "POST",
                f"/api/v1/uploads/sessions/{sid}/shards",
                json.dumps({"shard_id": i, "records": rows}).encode("utf-8"),
            )

        with ThreadPoolExecutor(max_workers=12) as pool:
            responses = list(pool.map(upload, range(12)))
        self.assertTrue(all(code == 200 for code, _ in responses))

        st, session = self._get(f"/api/v1/uploads/sessions/{sid}")
        self.assertEqual(st, 200)
        self.assertEqual(list(session["received_shards"]), list(range(12)))


class TestPerformanceAndCli(unittest.TestCase):
    def test_scale_benchmark_keeps_memory_ratio_within_baseline(self) -> None:
        metrics = run_batch_scale_benchmark(
            items=1200, num_furnaces=4, shard_count=4, wave_furnaces=1,
        )
        self.assertEqual(metrics.items, 1200)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertLess(metrics.elapsed_ms, 60_000.0)
        # Streaming per-furnace dispatch stays at or near the existing baseline.
        self.assertLessEqual(metrics.peak_ratio_vs_baseline, 2.0)
        self.assertTrue(metrics.peak_within_baseline)

    def test_cli_batch_flow_json_report_passes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main([
                "batch-flow",
                "--spools-per-furnace", "8",
                "--furnaces", "2",
                "--shards", "2",
                "--items", "160",
                "--scale-furnaces", "2",
            ])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertTrue(payload["parity"]["passed"])
        self.assertTrue(payload["cross_furnace_isolation"]["matched"])
        self.assertTrue(payload["scale_benchmark"]["peak_within_baseline"])


if __name__ == "__main__":
    unittest.main()
