> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Tungsten Wire Anneal (`tungsten_wire_anneal`)

Deterministic micro-batch feature reduction, tensile elongation-at-break modeling, and bell-furnace checkpoint ledger for tungsten wire rotary swaging, drawing, and hydrogen bell-furnace annealing lines.

Implemented strictly with the Python 3.11 standard library (`sqlite3`, `decimal`, `math`, `http.server`, `unittest`, `tracemalloc`, `hashlib`, `argparse`, `json`).

## Local Quickstart & Verification

Run the complete test suite directly with Python 3.11:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is available in your local environment:

```bash
PYTHONPATH=src pytest -q
```

Execute the CLI workflows locally:

```bash
# End-to-end swaging/annealing batch commit, retraction, rollback, and parity report
PYTHONPATH=src python3 -m tungsten_wire_anneal demo

# Six-mode execution parity and transactional fault-replay suite
PYTHONPATH=src python3 -m tungsten_wire_anneal fault-replay

# Throughput, P95 batch latency, and tracemalloc peak memory benchmark
PYTHONPATH=src python3 -m tungsten_wire_anneal bench --items 600 --batches 12

# Resumable concurrent shard upload + system-decided multi-furnace batching
# with per-furnace whole-furnace parity and a baseline memory/latency check
PYTHONPATH=src python3 -m tungsten_wire_anneal batch-flow

# Start the local HTTP service on port 8000
PYTHONPATH=src python3 -m tungsten_wire_anneal serve --host 127.0.0.1 --port 8000
```

## Process Context & Architecture

In fine tungsten filament production, rotary-swaged rods undergo multi-pass die drawing followed by high-temperature annealing inside hydrogen-atmosphere bell furnaces near `1450°C`. Spool telemetry arrives asynchronously across multiple bell chambers, frequently containing leader-wire padding rows, out-of-order passes, late-arriving sensor records, and small thermal deviations riding on high baseline temperatures.

The codebase is organized into seven isolated subpackages under `src/tungsten_wire_anneal/`:

- `swaging_spool_intake`: Telemetry validation, causal furnace-cycle timestamp cutoff, leader-wire padding mask and non-finite filtering, and canonical `(furnace_bell, spool_id, pass_seq)` sharding.
- `ductility_shift_norm`: Trimmed midpoint-anchored feature standardization resilient to high baseline offsets, zero-variance cohorts, and empty bell chambers.
- `bell_furnace_sum`: Extended-precision (`prec=30`) compensated decimal reduction over canonical sorted spool keys with exact shard merging and late-spool retraction deltas.
- `anneal_grad_step`: Momentum and cosine-decay tensile elongation gradient step with L2 norm clipping, version fencing, and atomic staged-buffer reset on rollback.
- `brittle_drift_gate`: Cross-batch recrystallization embrittlement drift monitor, bounded max-shifted exponential bell weighting, outlier bell quarantine, and thermal-profile version fencing.
- `filament_ckpt_db`: SQLite WAL checkpoint ledger (`filament_versions`, `spool_commits`, `retracted_spools`) with `BEGIN IMMEDIATE` optimistic generation checks, idempotent batch replay/conflict handling, late retraction, and transactional version rollback.
- `wire_parity_bench`: Six-mode execution parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), fault-replay suite, and bounded-memory benchmark runner.
- `furnace_batch`: Resumable concurrent numbered-shard upload sessions (server-side received/missing checkpoint, idempotent replay, payload-conflict detection, empty-shard accounting guard), deterministic `FurnaceBatchPlanner` that groups only currently-ready compatible furnaces with explicit rationale and never barriers on unfinished furnaces, and `FurnaceBatchCoordinator` which assembles out-of-order shards into canonical **per-bell** cohorts and proves exact parity against direct whole-furnace computation.

Top-level orchestration lives in `pipeline.py`, `http_api.py`, and `cli.py`.

## HTTP API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Service liveness, active version, and optimistic generation |
| `GET` | `/routes` | JSON index of supported routes |
| `POST` | `/api/v1/spools/commit` | Ingest and commit a spool telemetry micro-batch with idempotent `batch_key` |
| `GET` | `/api/v1/spools/ledger` | Inspect active version, weights, drift baseline, and recent commits |
| `POST` | `/api/v1/spools/rollback` | Roll back the ledger and atomically fence downstream norm/gradient/drift state |
| `POST` | `/api/v1/spools/parity` | Execute six-mode execution parity verification on provided or sample records |
| `POST` | `/api/v1/uploads/sessions` | Open a resumable shard-upload session (`cutoff_ts`, `total_shards`, optional `furnace_bell`/`wire_class`) |
| `GET` | `/api/v1/uploads/sessions/{session_id}` | Resume checkpoint: received/missing/empty shard ids |
| `POST` | `/api/v1/uploads/sessions/{session_id}/shards` | Upload one numbered shard `{shard_id, records}`; identical re-uploads replay, mutated shard ids return `409` |
| `POST` | `/api/v1/uploads/sessions/{session_id}/finalize` | Assemble all shards into canonical per-furnace results (empty-only sessions are `accounted=false`) |
| `POST` | `/api/v1/batches/plan` | System planner returns deterministic groups with per-group rationale and deferred uploads |
| `POST` | `/api/v1/batches/commit` | Commit `{plan_id}` or `{"dispatch": true}` (plan + immediately commit all ready furnaces) |
| `POST` | `/api/v1/furnace-batch/verify` | Full interrupted/resumed shard vs direct whole-furnace parity scenario |

Aliases `/api/v1/spools/uploads...`, `/api/v1/spools/batch-plan`, `/api/v1/spools/batch-commit`, and `/api/v1/furnaces/parity` route to the same handlers.

## Resumable Shards & Multi-Furnace Batching

The `furnace_batch` subpackage implements the Phase-1.1 intake/batching contract:

1. **Concurrent resume**: a session numbers shards `0..total_shards-1`. Shards may be uploaded out of order and from multiple threads (the manager holds one RLock and validates through the stateless intake service). After an interruption, `GET .../sessions/{id}` returns `missing_shards`; the client re-sends only those. Re-uploading an identical shard returns `replayed=true`; reusing a shard id with a different digest raises `ShardConflictError` (`409`).
2. **Whole-furnace reproduction**: finalize concatenates shard rows in shard-id order and runs the canonical intake once over the complete set, then fits **per-bell trimmed-midpoint anchors** and the compensated Decimal fold on each furnace's complete cohort. Out-of-order arrival, concurrency, and resume therefore produce byte-identical normalized coordinates, fold digests, and predictions versus a single direct whole-furnace upload (`max_*_diff == 0.0`).
3. **No cross-furnace drift**: the old global-cohort normalization could shift a coarse-wire bell when an ultra-fine bell was added to the same batch. The orchestrator's commit path now normalizes every bell with its own anchors; grouping furnaces only shares the queue/ledger envelope. The `cross_furnace_prediction_isolation` and `resumable_shard_whole_furnace_parity` fault-replay checks pin this.
4. **Empty-shard guard**: a shard with zero accepted rows (empty payload, leader-wire or `is_empty_spool` padding, or only rejected rows) is acknowledged with `accounted=false` and recorded in `empty_shard_ids`; it never creates a ledger commit. A session whose shards are all empty finalizes with `accounted=false` and zero ledger versions.
5. **System decides the grouping**: `FurnaceBatchPlanner` clusters currently-ready loads by wire class (`coarse`/`fine`/`ultra_fine`, inferred from reduction/tension means or supplied explicitly), shared causal watermark/profile, and temperature/dewpoint bands, while respecting `max_group_furnaces`/`max_group_records`. Each group carries stable reason codes and measured values. Uploads still in progress are `deferred` (with `shard_progress=x/y`), never a barrier: `dispatch_ready` plans and commits every completed furnace immediately; late furnaces form later groups. A furnace load is never split across groups.
6. **Bounded cost**: shard validation is row-level and digest-only; the commit reuses the assembly's canonical spools and mergeable per-bell fold states (single numerical pass). `batch-flow` reports tracemalloc peak and P95 against `WireParityBenchService.run_benchmark`; streaming one-furnace waves keep peak at or below the baseline (`peak_ratio_vs_baseline <= 1` in the measured 600–24k record range). Configuration lives under `batch_coordination` in `config/defaults.json`.

## Configuration & Phase-2 Roadmap

Runtime defaults are defined in `config/defaults.json` and can be overridden via CLI flags or environment variables (`ANNEAL_DB_PATH`). Detailed architectural contracts and invariants are documented in `docs/DESIGN.md` and `docs/SPEC.md`.

Planned Phase-2 extensions (cleanly scoped via extension interfaces without affecting current single-node guarantees):

1. Multi-furnace distributed consensus log adapter replacing local SQLite WAL for cross-plant bell clusters.
2. Live PLC/OPC-UA streaming connector feeding `swaging_spool_intake` with windowed watermark advection.
3. Non-linear grain-boundary microstructure feature plugin alongside the linear tensile elongation gradient step.

## Container Deployment

Build and launch the standalone HTTP service container (exposing host port `18584` mapped to container port `8000`):

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18584/healthz
```
