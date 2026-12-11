"""Deterministic end-to-end scenario and bounded-scale benchmark for the
resumable multi-furnace batch subsystem.

``run_batch_flow_demo`` drives the exact operational story from the task:

1. a coarse-wire bell load and an ultra-fine-wire bell load are generated with
   clearly separated feature regimes;
2. each load is split into shards, uploaded out of order and concurrently,
   with one shard withheld to simulate interruption and then resumed;
3. a shard containing only empty-spool/leader padding is uploaded and must not
   be accounted;
4. the planner decides the groups and emits the basis;
5. the planned groups are committed through the WAL ledger;
6. every furnace is checked against its direct whole-furnace calculation;
7. a large-scale run measures latency and tracemalloc peak against the
   existing :class:`WireParityBenchService` baseline.
"""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from tungsten_wire_anneal.furnace_batch.contracts import (
    BatchCoordConfig,
    FurnaceSpec,
    ScaleBenchMetrics,
    WIRE_COARSE,
    WIRE_ULTRA_FINE,
)
from tungsten_wire_anneal.furnace_batch.coordinator import (
    FurnaceBatchCoordinator,
    split_records_into_shards,
)
from tungsten_wire_anneal.filament_ckpt_db import FilamentCheckpointDB  # noqa: F401  (kept for API symmetry)
from tungsten_wire_anneal.pipeline import AnnealOrchestrator, PipelineConfig
from tungsten_wire_anneal.swaging_spool_intake.contracts import RawSpoolTelemetry
from tungsten_wire_anneal.wire_parity_bench.service import WireParityBenchService


#: Feature regimes per wire class (means + deterministic jitter amplitudes).
CLASS_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    WIRE_COARSE: {
        "temp": (1452.0, 5.0),
        "dew": (-52.0, 3.0),
        "reduction": (16.5, 1.8),
        "tension": (38.0, 3.5),
        "elong_base": (4.25, 0.10),
    },
    "fine": {
        "temp": (1446.0, 4.5),
        "dew": (-50.5, 2.6),
        "reduction": (22.5, 2.0),
        "tension": (49.0, 4.5),
        "elong_base": (3.75, 0.10),
    },
    WIRE_ULTRA_FINE: {
        "temp": (1435.0, 4.0),
        "dew": (-47.5, 2.4),
        "reduction": (30.5, 2.2),
        "tension": (72.0, 5.5),
        "elong_base": (3.05, 0.10),
    },
}

DEFAULT_BELLS: dict[str, str] = {
    WIRE_COARSE: "bell-coarse-A",
    "fine": "bell-fine-A",
    WIRE_ULTRA_FINE: "bell-ultra-B",
}


def generate_class_furnace_load(
    bell: str,
    wire_class: str,
    count: int,
    base_ts: int,
    seed: int,
    *,
    start_index: int = 0,
) -> list[RawSpoolTelemetry]:
    """Generates a deterministic furnace load for a given wire class regime."""
    profile = CLASS_PROFILES.get(wire_class, CLASS_PROFILES["fine"])
    rng = random.Random(seed)
    temp_mu, temp_j = profile["temp"]
    dew_mu, dew_j = profile["dew"]
    red_mu, red_j = profile["reduction"]
    tens_mu, tens_j = profile["tension"]
    elong_mu, elong_j = profile["elong_base"]
    rows: list[RawSpoolTelemetry] = []
    for idx in range(count):
        g = start_index + idx
        temp_c = round(temp_mu + rng.uniform(-temp_j, temp_j), 4)
        dew_c = round(dew_mu + rng.uniform(-dew_j, dew_j), 4)
        red = round(red_mu + rng.uniform(-red_j, red_j), 4)
        tens = round(tens_mu + rng.uniform(-tens_j, tens_j), 4)
        elong = round(
            elong_mu
            + 0.03 * (temp_c - temp_mu)
            - 0.02 * (dew_c - dew_mu)
            - 0.04 * (red - red_mu)
            + 0.015 * (tens - tens_mu)
            + rng.uniform(-elong_j, elong_j),
            4,
        )
        rows.append(
            RawSpoolTelemetry(
                furnace_bell=bell,
                spool_id=f"{wire_class[:3].upper()}-W{g:05d}",
                pass_seq=(g % 5) + 1,
                cycle_ts=base_ts - 600 + (idx % 240),
                anneal_temp_c=temp_c,
                h2_dewpoint_c=dew_c,
                draw_reduction_pct=red,
                spool_tension_n=tens,
                elongation_pct=max(0.4, elong),
                is_leader_wire=False,
                weight=round(rng.uniform(0.8, 1.5), 4),
            )
        )
    return rows


def build_demo_furnaces(
    spools_per_furnace: int = 24,
    furnace_count: int = 2,
    base_ts: int = 1733800000,
) -> list[FurnaceSpec]:
    """Builds the canonical coarse + ultra-fine (plus optional fine) scenario.

    Every load owns a unique bell identifier: the planning unit is one complete
    furnace (bell) load, and grouping merges *distinct* furnaces.
    """
    classes = [WIRE_COARSE, WIRE_ULTRA_FINE, "fine", WIRE_COARSE]
    specs: list[FurnaceSpec] = []
    for i in range(max(1, furnace_count)):
        wire_class = classes[i % len(classes)]
        bell = f"bell-{wire_class}-{i:02d}"
        records = generate_class_furnace_load(
            bell, wire_class, spools_per_furnace, base_ts, seed=3100 + i * 97
        )
        specs.append(
            FurnaceSpec(
                furnace_bell=bell,
                records=tuple(records),
                load_id=f"load-{i:02d}-{wire_class}",
                wire_class=wire_class,
            )
        )
    return specs


def run_batch_flow_demo(
    orchestrator: AnnealOrchestrator | None = None,
    *,
    spools_per_furnace: int = 24,
    furnace_count: int = 2,
    shard_count: int = 4,
    base_ts: int = 1733800000,
    run_scale: bool = True,
    scale_items: int = 600,
    scale_furnaces: int = 4,
) -> dict[str, Any]:
    """Executes the full resume/batch/parity story and returns a JSON report."""
    owns_orchestrator = orchestrator is None
    if orchestrator is None:
        orchestrator = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
    coordinator = FurnaceBatchCoordinator(orchestrator)
    try:
        furnaces = build_demo_furnaces(
            spools_per_furnace=spools_per_furnace,
            furnace_count=furnace_count,
            base_ts=base_ts,
        )
        parity = coordinator.verify_furnace_parity(
            furnaces,
            cutoff_ts=base_ts,
            shard_count=shard_count,
            concurrent_uploads=True,
            interrupt=True,
            commit=True,
        )

        # Explicit cross-contamination witness: coarse-only direct prediction
        # vs the coarse bell result inside the committed mixed plan.
        isolation = _cross_furnace_isolation_witness(coordinator, furnaces, base_ts)

        scale = None
        if run_scale:
            scale = run_batch_scale_benchmark(
                items=scale_items,
                num_furnaces=scale_furnaces,
                shard_count=shard_count,
            ).to_dict()

        return {
            "command": "batch-flow",
            "passed": parity.passed and isolation["matched"],
            "parity": parity.to_dict(),
            "cross_furnace_isolation": isolation,
            "scale_benchmark": scale,
            "ledger": orchestrator.get_ledger_state(limit=10)["ledger"],
        }
    finally:
        if owns_orchestrator:
            orchestrator.close()


def _cross_furnace_isolation_witness(
    coordinator: FurnaceBatchCoordinator,
    furnaces: Sequence[FurnaceSpec],
    cutoff_ts: int,
) -> dict[str, Any]:
    """Proves adding an ultra-fine furnace cannot change a coarse furnace.

    Compares the coarse bell's canonical signature from (a) a coarse-only
    whole-furnace calculation and (b) the shared per-bell normalization path
    over the coarse + ultra-fine mixed load used by planned group commits.
    """
    from tungsten_wire_anneal.furnace_batch.coordinator import (
        canonical_signature,
        compute_direct_furnace,
    )
    from tungsten_wire_anneal.ductility_shift_norm.service import DuctilityShiftNormalizer
    from tungsten_wire_anneal.bell_furnace_sum.service import BellFurnaceReducer
    from tungsten_wire_anneal.swaging_spool_intake.service import SpoolIntakeService

    if len(furnaces) < 2:
        return {"matched": True, "rule": "single furnace scenario", "furnaces": []}

    coarse = next((f for f in furnaces if f.wire_class == WIRE_COARSE), furnaces[0])
    others = [f for f in furnaces if f is not coarse]

    # (a) coarse-only direct oracle.
    alone = compute_direct_furnace(coarse, cutoff_ts, weights=None, config=coordinator.config)

    # (b) mixed cohort through the exact per-bell path used by commit_batch.
    intake = SpoolIntakeService()
    mixed_raw: list[RawSpoolTelemetry] = list(coarse.records)
    for other in others:
        mixed_raw.extend(other.records)
    mixed_cleaned = intake.ingest(mixed_raw, cutoff_ts=cutoff_ts).accepted
    per_bell = DuctilityShiftNormalizer().fit_and_transform_per_bell(mixed_cleaned)
    coarse_spools = tuple(s for s in per_bell.spools if s.furnace_bell == coarse.furnace_bell)
    reducer = BellFurnaceReducer()
    states = reducer.fold_to_states(coarse_spools)
    mixed_summary = reducer.summarize_state(states[coarse.furnace_bell])
    _summary_digest, mixed_signature = canonical_signature(mixed_summary, coarse_spools)

    matched = mixed_signature == alone.signature_digest
    max_coord_diff = 0.0
    alone_spool_by_key = {
        s.canonical_key(): s for s in DuctilityShiftNormalizer().fit_and_transform(
            intake.ingest(coarse.records, cutoff_ts=cutoff_ts).accepted
        ).spools
    }
    for spool in coarse_spools:
        standalone = alone_spool_by_key[spool.canonical_key()]
        for a, b in zip(spool.norm_features, standalone.norm_features):
            max_coord_diff = max(max_coord_diff, abs(a - b))

    return {
        "matched": matched and max_coord_diff == 0.0,
        "rule": "each bell is anchored by its own trimmed midpoint/scale and folded "
        "independently; multi-furnace grouping shares only the ledger envelope",
        "coarse_furnace": coarse.furnace_bell,
        "other_furnaces": [f.furnace_bell for f in others],
        "coarse_alone_signature": alone.signature_digest,
        "coarse_in_mixed_batch_signature": mixed_signature,
        "max_normalized_coord_diff": max_coord_diff,
        "coarse_mean_elongation_alone": alone.summary.mean_elongation_pct,
        "coarse_mean_elongation_mixed": mixed_summary.mean_elongation_pct,
    }


def run_batch_scale_benchmark(
    items: int = 600,
    num_furnaces: int = 4,
    shard_count: int = 4,
    db_path: str = ":memory:",
    wave_furnaces: int = 1,
) -> ScaleBenchMetrics:
    """Measures the shard/batch flow latency and tracemalloc peak vs baseline.

    Defaults to one furnace per dispatch wave: each completed furnace is
    planned and committed immediately (the anti-barrier streaming mode), so a
    wave's working set matches one baseline micro-batch.  Set ``wave_furnaces>1``
    to measure coarser multi-furnace groups.
    """
    items = max(num_furnaces, int(items))
    num_furnaces = max(1, int(num_furnaces))
    per_furnace = items // num_furnaces
    total_items = per_furnace * num_furnaces
    base_ts = 1733800000
    classes = [WIRE_COARSE, "fine", WIRE_ULTRA_FINE, "fine"]

    # Existing baseline first (it manages its own tracemalloc lifecycle).
    baseline = WireParityBenchService().run_benchmark(
        items=total_items, batches=num_furnaces, db_path=":memory:"
    )

    orchestrator = AnnealOrchestrator(
        PipelineConfig(db_path=db_path, retain_committed_spools=False)
    )
    coordinator = FurnaceBatchCoordinator(orchestrator)
    already_tracing = tracemalloc.is_tracing()
    if already_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    wave_latencies: list[float] = []
    t0 = time.perf_counter()
    try:
        # Records are generated per wave (streaming), exactly as furnace loads
        # arrive on the line; the full dataset is never materialized at once.
        for wave_start in range(0, num_furnaces, max(1, wave_furnaces)):
            wave_indexes = list(range(wave_start, min(num_furnaces, wave_start + max(1, wave_furnaces))))
            wt0 = time.perf_counter()
            for i in wave_indexes:
                wire_class = classes[i % len(classes)]
                bell = f"bell-scale-{wire_class}-{i:02d}"
                records = generate_class_furnace_load(
                    bell, wire_class, per_furnace, base_ts, seed=7100 + i * 131
                )
                shards, total = split_records_into_shards(records, shard_count)
                status = coordinator.create_upload_session(
                    cutoff_ts=base_ts,
                    total_shards=total,
                    furnace_bell=bell,
                    furnace_load_id=f"scale-{bell}",
                    wire_class=wire_class,
                )
                sid = status.session_id
                # Fixed-seed shuffled, sequential upload (benchmark isolates
                # numerical/accounting cost rather than thread scheduling).
                order = list(shards.keys())
                rng = random.Random(9000 + wave_start)
                rng.shuffle(order)
                for shard_id in order:
                    coordinator.upload_shard(sid, shard_id, shards[shard_id])
                coordinator.finalize_session(sid)
            coordinator.dispatch_ready()
            wave_latencies.append((time.perf_counter() - wt0) * 1000.0)

        elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        current_b, peak_b = tracemalloc.get_traced_memory()
    finally:
        orchestrator.close()
        if not already_tracing:
            tracemalloc.stop()

    ordered = sorted(wave_latencies)
    if ordered:
        p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    else:
        p95 = 0.0
    peak_kib = peak_b / 1024.0
    baseline_peak_kib = baseline.peak_memory_kib
    ratio = peak_kib / baseline_peak_kib if baseline_peak_kib > 0 else float("inf")
    return ScaleBenchMetrics(
        items=total_items,
        furnaces=num_furnaces,
        shards=shard_count,
        waves=len(wave_latencies),
        elapsed_ms=round(elapsed_ms, 3),
        throughput_items_per_sec=round(total_items / (elapsed_ms / 1000.0), 2),
        p95_wave_ms=round(p95, 3),
        peak_memory_kib=round(peak_kib, 2),
        current_memory_kib=round(current_b / 1024.0, 2),
        baseline_items=baseline.items,
        baseline_batches=baseline.batches,
        baseline_p95_batch_ms=baseline.p95_batch_ms,
        baseline_peak_memory_kib=baseline_peak_kib,
        peak_ratio_vs_baseline=round(ratio, 3),
        peak_within_baseline=ratio <= 2.0,
    )
