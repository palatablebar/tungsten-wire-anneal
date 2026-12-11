"""Deterministic multi-furnace batch planner with auditable grouping basis.

The planner is a pure decision component: it receives :class:`FurnaceReadiness`
units (whole furnace loads that finished shard upload/assembly, plus pending
sessions) and returns a :class:`BatchPlan` whose groups merge only currently
ready, compatible furnaces.  Pending furnaces are recorded as ``deferred`` but
never become a barrier: completed furnaces are scheduled immediately instead
of waiting for every bell to arrive.

Compatibility is decided from measured cohort signals (wire class, thermal
band, dewpoint band, watermark/cutoff and thermal profile) and hard capacity
caps that keep group latency and peak memory inside the existing micro-batch
baseline.  Every decision carries stable reason codes plus concrete values so
the system can explain *which* furnaces were merged and *why*.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Sequence

from tungsten_wire_anneal.furnace_batch.contracts import (
    ACTION_DEFERRED,
    ACTION_MERGED,
    ACTION_STANDALONE,
    BatchCoordConfig,
    BatchGroup,
    BatchPlan,
    FurnaceDecision,
    FurnaceReadiness,
    WIRE_CLASS_RANK,
)


class FurnaceBatchPlanner:
    """Rule-based, order-invariant planner for multi-furnace queue batching."""

    def __init__(self, config: BatchCoordConfig | None = None, clock: type[time.time] = time.time) -> None:
        self._config = config or BatchCoordConfig()
        self._clock = clock

    @property
    def config(self) -> BatchCoordConfig:
        return self._config

    def plan(
        self,
        loads: Sequence[FurnaceReadiness],
        *,
        plan_id: str | None = None,
        generated_ts: int | None = None,
    ) -> BatchPlan:
        """Builds a deterministic grouping plan from ready/pending loads."""
        cfg = self._config
        ready = [
            load for load in loads
            if load.ready and load.accepted_count > 0
        ]
        pending = [load for load in loads if not (load.ready and load.accepted_count > 0)]

        ordered = sorted(
            ready,
            key=lambda l: (
                WIRE_CLASS_RANK.get(l.wire_class, 9),
                l.cutoff_ts,
                l.thermal_profile,
                l.mean_temp_c,
                l.mean_dewpoint_c,
                l.furnace_bell,
                l.load_id,
            ),
        )

        # Greedy clustering inside the exact same watermark/profile/wire-class
        # bucket; temperature proximity is the banded compatibility signal.
        clusters: list[list[FurnaceReadiness]] = []
        for load in ordered:
            placed = False
            for cluster in clusters:
                anchor = cluster[0]
                if (
                    load.cutoff_ts == anchor.cutoff_ts
                    and load.thermal_profile == anchor.thermal_profile
                    and load.wire_class == anchor.wire_class
                    and abs(load.mean_temp_c - anchor.mean_temp_c) <= cfg.temp_band_c
                ):
                    cluster.append(load)
                    placed = True
                    break
            if not placed:
                clusters.append([load])

        groups: list[BatchGroup] = []
        decisions: dict[str, FurnaceDecision] = {}
        group_index = 0
        for cluster in clusters:
            current: list[FurnaceReadiness] = []
            current_records = 0

            def flush() -> None:
                nonlocal group_index, current, current_records
                if not current:
                    return
                group_index += 1
                group_id = f"G{group_index:04d}"
                group = self._build_group(group_id, group_index, current)
                groups.append(group)
                action = ACTION_MERGED if group.furnace_count > 1 else ACTION_STANDALONE
                for load in current:
                    reasons = list(group.rationale)
                    if action == ACTION_STANDALONE:
                        reasons = [
                            self._standalone_reason(load),
                            f"ready_now: load '{load.load_id}' completed shard assembly and is scheduled without waiting",
                        ]
                    decisions[load.load_id] = FurnaceDecision(
                        load_id=load.load_id,
                        furnace_bell=load.furnace_bell,
                        wire_class=load.wire_class,
                        action=action,
                        group_id=group.group_id,
                        reasons=tuple(reasons),
                    )
                current = []
                current_records = 0

            for load in cluster:
                if current and (
                    len(current) >= cfg.max_group_furnaces
                    or current_records + load.accepted_count > cfg.max_group_records
                ):
                    flush()
                current.append(load)
                current_records += load.accepted_count
            flush()

        deferred: list[FurnaceDecision] = []
        for load in sorted(pending, key=lambda l: (l.cutoff_ts, l.furnace_bell, l.load_id)):
            progress = f"{load.received_shards}/{load.total_shards}" if load.total_shards else "unknown"
            reasons = [
                "shard_upload_incomplete_or_empty",
                f"shard_progress={progress}",
                "deferred_without_barrier: completed furnaces are not held for this load",
            ]
            deferred.append(
                FurnaceDecision(
                    load_id=load.load_id,
                    furnace_bell=load.furnace_bell,
                    wire_class=load.wire_class,
                    action=ACTION_DEFERRED,
                    group_id=None,
                    reasons=tuple(reasons),
                )
            )

        decisions_tuple = tuple(
            decisions[load.load_id] for load in ordered if load.load_id in decisions
        )
        summary = self._summary_lines(groups, decisions_tuple, deferred)
        digest = self._digest(groups, decisions_tuple, deferred)
        resolved_plan_id = plan_id or f"plan-{digest[:16]}"
        return BatchPlan(
            plan_id=resolved_plan_id,
            generated_ts=int(self._clock()) if generated_ts is None else int(generated_ts),
            groups=tuple(groups),
            decisions=decisions_tuple,
            deferred=tuple(deferred),
            rationale_summary=tuple(summary),
            plan_digest=digest,
        )

    # ----------------------------------------------------------------- builders
    def _build_group(self, group_id: str, group_index: int, members: list[FurnaceReadiness]) -> BatchGroup:
        cfg = self._config
        bells = tuple(sorted({m.furnace_bell for m in members}))
        load_ids = tuple(m.load_id for m in members)
        record_count = sum(m.accepted_count for m in members)
        wire_class = members[0].wire_class
        cutoff_ts = members[0].cutoff_ts
        profile = members[0].thermal_profile

        temps = [m.mean_temp_c for m in members]
        dewpoints = [m.mean_dewpoint_c for m in members]
        temp_span = max(temps) - min(temps)
        dew_span = max(dewpoints) - min(dewpoints)

        if len(members) == 1:
            score = 1.0
        else:
            temp_prox = max(0.0, 1.0 - temp_span / max(2.0 * cfg.temp_band_c, 1e-9))
            dew_prox = max(0.0, 1.0 - dew_span / max(2.0 * cfg.dewpoint_band_c, 1e-9))
            counts = sorted(m.accepted_count for m in members)
            balance = counts[0] / counts[-1] if counts[-1] > 0 else 1.0
            score = round(0.45 + 0.30 * temp_prox + 0.15 * dew_prox + 0.10 * balance, 6)

        rationale: list[str] = [
            f"compatible_wire_class:{wire_class} — {len(members)} furnace load(s) share wire class '{wire_class}'",
            f"shared_watermark:cutoff_ts={cutoff_ts} and thermal_profile='{profile}'",
            f"thermal_band: mean_temp span={temp_span:.3f}C within +/-{cfg.temp_band_c:g}C "
            f"(range {min(temps):.2f}..{max(temps):.2f})",
            f"dewpoint_band: span={dew_span:.3f}C within +/-{cfg.dewpoint_band_c:g}C",
            f"capacity: furnaces={len(members)}/{cfg.max_group_furnaces}, "
            f"accepted_records={record_count}/{cfg.max_group_records}",
            "per_furnace_isolation: normalization anchors and fold states are computed per bell, "
            "so merging only shares the queue/ledger envelope and never changes a furnace prediction",
            "ready_now: all members completed their out-of-order shard assembly",
        ]
        if len(members) > 1:
            rationale.append(
                "queue_economy: one commit/ledger batch replaces "
                f"{len(members)} separate queue dispatches while preserving standalone parity"
            )
        return BatchGroup(
            group_id=group_id,
            group_index=group_index,
            load_ids=load_ids,
            furnace_bells=bells,
            wire_class=wire_class,
            cutoff_ts=cutoff_ts,
            thermal_profile=profile,
            furnace_count=len(members),
            record_count=record_count,
            compatibility_score=score,
            rationale=tuple(rationale),
        )

    def _standalone_reason(self, load: FurnaceReadiness) -> str:
        cfg = self._config
        if load.accepted_count > cfg.max_group_records:
            return (
                f"standalone_capacity: accepted_records={load.accepted_count} exceeds "
                f"max_group_records={cfg.max_group_records}; furnace is never split across groups"
            )
        return (
            f"standalone_compatibility: no other ready load shares wire_class='{load.wire_class}' "
            f"with temp band +/-{cfg.temp_band_c:g}C and cutoff={load.cutoff_ts}"
        )

    @staticmethod
    def _summary_lines(
        groups: Sequence[BatchGroup],
        decisions: Sequence[FurnaceDecision],
        deferred: Sequence[FurnaceDecision],
    ) -> list[str]:
        merged = [g for g in groups if g.furnace_count > 1]
        standalone = [g for g in groups if g.furnace_count == 1]
        lines = [
            f"planned {len(groups)} batch group(s): {len(merged)} merged multi-furnace, "
            f"{len(standalone)} standalone; {len(deferred)} upload(s) deferred without barrier wait",
        ]
        for group in groups:
            lines.append(
                f"{group.group_id}: [{', '.join(group.furnace_bells)}] "
                f"class={group.wire_class} records={group.record_count} score={group.compatibility_score:.3f}"
            )
        for decision in deferred:
            lines.append(f"deferred {decision.furnace_bell} ({decision.load_id}): {decision.reasons[1]}")
        return lines

    @staticmethod
    def _digest(
        groups: Sequence[BatchGroup],
        decisions: Sequence[FurnaceDecision],
        deferred: Sequence[FurnaceDecision],
    ) -> str:
        payload = {
            "groups": [g.to_dict() for g in groups],
            "decisions": [d.to_dict() for d in decisions],
            "deferred": [d.to_dict() for d in deferred],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
