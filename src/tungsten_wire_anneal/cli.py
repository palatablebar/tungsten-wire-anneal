"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from tungsten_wire_anneal.http_api import create_http_server
from tungsten_wire_anneal.pipeline import AnnealOrchestrator, PipelineConfig
from tungsten_wire_anneal.wire_parity_bench.service import WireParityBenchService


def _default_config_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    return candidate if candidate.exists() else None


def _build_pipeline_config(db_path: str | None = None) -> PipelineConfig:
    resolved_db = db_path or os.environ.get("ANNEAL_DB_PATH") or ":memory:"
    cfg_path = _default_config_path()
    if cfg_path is not None:
        return PipelineConfig.from_json_file(cfg_path, db_path_override=resolved_db)
    return PipelineConfig(db_path=resolved_db)


def build_parser() -> argparse.ArgumentParser:
    """Constructs the argument parser for all CLI subcommands."""
    parser = argparse.ArgumentParser(
        prog="tungsten-wire-anneal",
        description="Deterministic bell-furnace micro-batch aggregation and elongation estimator",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_p = subparsers.add_parser("demo", help="Run end-to-end commit, retraction, and rollback demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path")
    demo_p.add_argument("--spools", type=int, default=24, help="Number of synthetic spools per wave")

    bench_p = subparsers.add_parser("bench", help="Run throughput, P95 latency, and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Total spool records to process")
    bench_p.add_argument("--batches", type=int, default=8, help="Number of micro-batches")
    bench_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path")

    fault_p = subparsers.add_parser("fault-replay", help="Run six-mode parity and fault-replay suite")
    fault_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path")

    flow_p = subparsers.add_parser(
        "batch-flow",
        aliases=["batch", "resume-flow"],
        help="Resumable shard upload, multi-furnace planning, and per-furnace parity demo",
    )
    flow_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path")
    flow_p.add_argument("--spools-per-furnace", type=int, default=24, help="Records per furnace load")
    flow_p.add_argument("--furnaces", type=int, default=4, help="Number of furnace loads (coarse/fine/ultra-fine)")
    flow_p.add_argument("--shards", type=int, default=4, help="Data shards per furnace")
    flow_p.add_argument("--items", type=int, default=600, help="Total items for the scale benchmark")
    flow_p.add_argument("--scale-furnaces", type=int, default=4, help="Furnaces in the scale benchmark")
    flow_p.add_argument("--no-scale", action="store_true", help="Skip the latency/memory scale benchmark")

    serve_p = subparsers.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    serve_p.add_argument("--db-path", default=None, help="SQLite ledger path")

    return parser


def run_demo(db_path: str = ":memory:", spools: int = 24) -> dict:
    """Executes an end-to-end operational walkthrough and returns JSON-serializable output."""
    base_ts = 1733800000
    orch = AnnealOrchestrator(_build_pipeline_config(db_path=db_path))
    try:
        wave_a = orch.load_sample_dataset(count=max(8, spools // 2), base_ts=base_ts)
        bench = WireParityBenchService()
        wave_b = bench.generate_synthetic_spools(
            count=max(8, spools - len(wave_a)),
            base_ts=base_ts,
            seed=2026,
            start_index=len(wave_a),
        )
        c1 = orch.commit_batch("demo-wave-01", wave_a, cutoff_ts=base_ts, expected_generation=0)
        c2 = orch.commit_batch(
            "demo-wave-02",
            wave_b,
            cutoff_ts=base_ts,
            expected_generation=c1["receipt"]["generation"],
        )
        retract = orch.retract_batch(
            "demo-wave-02",
            reason="late_thermocouple_calibration_correction",
            expected_generation=c2["receipt"]["generation"],
        )
        rollback = orch.rollback_to_version(
            target_version=c1["receipt"]["version_id"],
            expected_generation=retract["retraction"]["generation"],
        )
        parity = orch.run_parity_audit(wave_a + wave_b, cutoff_ts=base_ts)
        return {
            "command": "demo",
            "wave_1_receipt": c1["receipt"],
            "wave_2_receipt": c2["receipt"],
            "retraction": retract["retraction"],
            "rollback": rollback["rollback"],
            "parity_passed": parity.passed,
            "parity_max_weight_diff": parity.max_weight_diff,
            "ledger_summary": orch.get_ledger_state(limit=5),
        }
    finally:
        orch.close()


def run_bench(items: int = 400, batches: int = 8, db_path: str = ":memory:") -> dict:
    """Runs the micro-batch throughput and memory benchmark."""
    service = WireParityBenchService()
    metrics = service.run_benchmark(items=items, batches=batches, db_path=db_path)
    return {"command": "bench", "metrics": metrics.to_dict()}


def run_fault_replay(db_path: str = ":memory:") -> dict:
    """Runs six-mode parity plus rollback, retraction, and concurrency checks."""
    service = WireParityBenchService()
    report = service.run_fault_replay(db_path=db_path)
    return {"command": "fault-replay", "report": report.to_dict()}


def run_batch_flow(
    db_path: str = ":memory:",
    spools_per_furnace: int = 24,
    furnaces: int = 2,
    shards: int = 4,
    items: int = 600,
    scale_furnaces: int = 4,
    run_scale: bool = True,
) -> dict:
    """Runs the resumable shard + multi-furnace batching + parity workflow."""
    from tungsten_wire_anneal.furnace_batch.flow import run_batch_flow_demo

    orch = AnnealOrchestrator(_build_pipeline_config(db_path=db_path))
    try:
        return run_batch_flow_demo(
            orch,
            spools_per_furnace=max(4, spools_per_furnace),
            furnace_count=max(1, furnaces),
            shard_count=max(1, shards),
            run_scale=run_scale,
            scale_items=max(64, items),
            scale_furnaces=max(1, scale_furnaces),
        )
    finally:
        orch.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning zero on success."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo(db_path=args.db_path, spools=args.spools)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["parity_passed"] else 1

    if args.command == "bench":
        payload = run_bench(items=args.items, batches=args.batches, db_path=args.db_path)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        payload = run_fault_replay(db_path=args.db_path)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["report"]["all_passed"] else 1

    if args.command in ("batch-flow", "batch", "resume-flow"):
        payload = run_batch_flow(
            db_path=args.db_path,
            spools_per_furnace=args.spools_per_furnace,
            furnaces=args.furnaces,
            shards=args.shards,
            items=args.items,
            scale_furnaces=args.scale_furnaces,
            run_scale=not args.no_scale,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        scale_ok = True
        if payload.get("scale_benchmark"):
            scale_ok = bool(payload["scale_benchmark"]["peak_within_baseline"])
        return 0 if payload["passed"] and scale_ok else 1

    if args.command == "serve":
        orch = AnnealOrchestrator(_build_pipeline_config(db_path=args.db_path))
        server = create_http_server(orch, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            orch.close()
        return 0

    return 2
