"""Standard-library HTTP API dispatcher and ThreadingHTTPServer for tungsten_wire_anneal."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from typing import Any
from urllib.parse import unquote, urlparse

from tungsten_wire_anneal.anneal_grad_step.contracts import VersionFenceError
from tungsten_wire_anneal.brittle_drift_gate.contracts import ThermalFenceError
from tungsten_wire_anneal.filament_ckpt_db.contracts import (
    BatchNotFoundError,
    BatchPayloadConflictError,
    GenerationConflictError,
    VersionNotFoundError,
)
from tungsten_wire_anneal.furnace_batch.contracts import (
    BatchPlanNotFoundError,
    FurnaceSpec,
    ShardConflictError,
    UploadSessionClosedError,
    UploadSessionIncompleteError,
    UploadSessionNotFoundError,
)
from tungsten_wire_anneal.pipeline import AnnealOrchestrator
from tungsten_wire_anneal.swaging_spool_intake.contracts import RawSpoolTelemetry

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active version"},
    {"method": "GET", "path": "/routes", "description": "Available API routes"},
    {"method": "POST", "path": "/api/v1/spools/commit", "description": "Commit spool micro-batch"},
    {"method": "GET", "path": "/api/v1/spools/ledger", "description": "Inspect checkpoint ledger"},
    {"method": "POST", "path": "/api/v1/spools/rollback", "description": "Rollback active version"},
    {"method": "POST", "path": "/api/v1/spools/parity", "description": "Run six-mode parity audit"},
    {"method": "POST", "path": "/api/v1/uploads/sessions", "description": "Create resumable shard upload session"},
    {"method": "GET", "path": "/api/v1/uploads/sessions/{session_id}", "description": "Resume checkpoint (received/missing shards)"},
    {"method": "POST", "path": "/api/v1/uploads/sessions/{session_id}/shards", "description": "Upload one numbered shard (concurrent/idempotent)"},
    {"method": "POST", "path": "/api/v1/spools/shards", "description": "Upload one shard with session_id in the body"},
    {"method": "POST", "path": "/api/v1/uploads/sessions/{session_id}/finalize", "description": "Assemble shards into canonical per-furnace results"},
    {"method": "POST", "path": "/api/v1/batches/plan", "description": "System decides compatible furnace groups with rationale"},
    {"method": "POST", "path": "/api/v1/batches/commit", "description": "Commit a planned batch or dispatch all ready furnaces"},
    {"method": "POST", "path": "/api/v1/furnace-batch/verify", "description": "Resume/shard vs whole-furnace direct parity scenario"},
)

_UPLOAD_SESSION_RE = re.compile(r"^/api/v1/(?:uploads/sessions|spools/uploads)/([^/]+)$")
_UPLOAD_SHARD_RE = re.compile(r"^/api/v1/(?:uploads/sessions|spools/uploads)/([^/]+)/(?:shards|shard)$")
_UPLOAD_FINALIZE_RE = re.compile(
    r"^/api/v1/(?:uploads/sessions|spools/uploads)/([^/]+)/(?:finalize|complete)$"
)


class AnnealRequestDispatcher:
    """Socket-free HTTP request dispatcher for deterministic unit tests and serving."""

    def __init__(self, orchestrator: AnnealOrchestrator) -> None:
        self._orchestrator = orchestrator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Routes a single HTTP request and returns (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                snap = self._orchestrator.db.get_snapshot(limit=1)
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "package": "tungsten_wire_anneal",
                    "active_version": snap.active_version.version_id,
                    "generation": snap.generation,
                    "journal_mode": snap.journal_mode,
                }

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(API_ROUTES)}

            if verb == "GET" and path == "/api/v1/spools/ledger":
                return int(HTTPStatus.OK), self._orchestrator.get_ledger_state()

            if verb == "POST" and path == "/api/v1/spools/commit":
                payload = self._decode_json(body_bytes)
                return self._handle_commit(payload)

            if verb == "POST" and path == "/api/v1/spools/rollback":
                payload = self._decode_json(body_bytes)
                return self._handle_rollback(payload)

            if verb == "POST" and path == "/api/v1/spools/parity":
                payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
                return self._handle_parity(payload)

            batch_response = self._dispatch_furnace_batch(verb, path, body_bytes)
            if batch_response is not None:
                return batch_response

            return int(HTTPStatus.NOT_FOUND), {
                "error": "route_not_found",
                "method": verb,
                "path": path,
            }
        except (
            GenerationConflictError,
            BatchPayloadConflictError,
            VersionFenceError,
            ThermalFenceError,
            ShardConflictError,
            UploadSessionClosedError,
            UploadSessionIncompleteError,
        ) as exc:
            return int(HTTPStatus.CONFLICT), {"error": type(exc).__name__, "detail": str(exc)}
        except (VersionNotFoundError, BatchNotFoundError, UploadSessionNotFoundError, BatchPlanNotFoundError) as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": type(exc).__name__, "detail": str(exc)}
        except (ValueError, KeyError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_request", "detail": str(exc)}

    def _decode_json(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise ValueError("Request body must not be empty")
        try:
            decoded = json.loads(body_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON request body must be an object")
        return decoded

    def _handle_commit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload["batch_key"])
        cutoff_ts = int(payload["cutoff_ts"])
        raw_items = payload.get("records", [])
        if not isinstance(raw_items, list):
            raise ValueError("'records' must be a list of telemetry objects")
        records = [RawSpoolTelemetry.from_dict(item) for item in raw_items]
        expected_gen = payload.get("expected_generation")
        exp_gen_val = None if expected_gen is None else int(expected_gen)
        thermal_profile = payload.get("thermal_profile")
        result = self._orchestrator.commit_batch(
            batch_key=batch_key,
            raw_records=records,
            cutoff_ts=cutoff_ts,
            expected_generation=exp_gen_val,
            thermal_profile=None if thermal_profile is None else str(thermal_profile),
        )
        return int(HTTPStatus.OK), result

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version = int(payload["target_version"])
        expected_gen = payload.get("expected_generation")
        exp_gen_val = None if expected_gen is None else int(expected_gen)
        result = self._orchestrator.rollback_to_version(
            target_version=target_version,
            expected_generation=exp_gen_val,
        )
        return int(HTTPStatus.OK), result

    def _handle_parity(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_items = payload.get("records")
        cutoff_ts = payload.get("cutoff_ts")
        records = (
            [RawSpoolTelemetry.from_dict(item) for item in raw_items]
            if isinstance(raw_items, list) and len(raw_items) > 0
            else None
        )
        report = self._orchestrator.run_parity_audit(
            raw_records=records,
            cutoff_ts=None if cutoff_ts is None else int(cutoff_ts),
        )
        return int(HTTPStatus.OK), report.to_dict()

    # --------------------------------------------- resumable uploads + batch API
    def _dispatch_furnace_batch(
        self,
        verb: str,
        path: str,
        body_bytes: bytes,
    ) -> tuple[int, dict[str, Any]] | None:
        coord = self._orchestrator.batch_coordinator

        if verb == "POST" and path in ("/api/v1/uploads/sessions", "/api/v1/spools/uploads"):
            payload = self._decode_json(body_bytes)
            return self._handle_create_upload_session(payload)

        if verb == "POST" and path == "/api/v1/spools/shards":
            payload = self._decode_json(body_bytes)
            return self._handle_upload_shard(str(payload["session_id"]), payload)

        if verb == "POST" and path in ("/api/v1/batches/plan", "/api/v1/spools/batch-plan"):
            payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
            return int(HTTPStatus.OK), coord.plan_batches(
                plan_id=payload.get("plan_id")
            ).to_dict()

        if verb == "POST" and path in ("/api/v1/batches/commit", "/api/v1/spools/batch-commit"):
            payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
            return self._handle_commit_batches(payload)

        if verb == "POST" and path in ("/api/v1/furnace-batch/verify", "/api/v1/furnaces/parity"):
            payload = self._decode_json(body_bytes)
            return self._handle_furnace_verify(payload)

        match = _UPLOAD_SESSION_RE.match(path)
        if match is not None:
            session_id = unquote(match.group(1))
            if verb == "GET":
                return int(HTTPStatus.OK), coord.get_upload_session(session_id).to_dict()
            return None

        match = _UPLOAD_SHARD_RE.match(path)
        if match is not None and verb == "POST":
            session_id = unquote(match.group(1))
            payload = self._decode_json(body_bytes)
            return self._handle_upload_shard(session_id, payload)

        match = _UPLOAD_FINALIZE_RE.match(path)
        if match is not None and verb == "POST":
            session_id = unquote(match.group(1))
            payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
            report = coord.finalize_session(session_id, force=bool(payload.get("force", False)))
            return int(HTTPStatus.OK), report.to_dict()

        return None

    def _handle_create_upload_session(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        coord = self._orchestrator.batch_coordinator
        status = coord.create_upload_session(
            cutoff_ts=int(payload["cutoff_ts"]),
            session_id=payload.get("session_id"),
            total_shards=None if payload.get("total_shards") is None else int(payload["total_shards"]),
            expected_shard_ids=payload.get("expected_shard_ids"),
            furnace_bell=payload.get("furnace_bell"),
            furnace_load_id=payload.get("furnace_load_id"),
            wire_class=payload.get("wire_class"),
            metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None,
        )
        return int(HTTPStatus.OK), status.to_dict()

    def _handle_upload_shard(self, session_id: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_items = payload.get("records", [])
        if not isinstance(raw_items, list):
            raise ValueError("'records' must be a list of telemetry objects")
        receipt = self._orchestrator.batch_coordinator.upload_shard(
            session_id=session_id,
            shard_id=int(payload["shard_id"]),
            records=raw_items,
            shard_digest=payload.get("shard_digest"),
        )
        return int(HTTPStatus.OK), receipt.to_dict()

    def _handle_commit_batches(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        coord = self._orchestrator.batch_coordinator
        expected_gen = payload.get("expected_generation")
        exp_gen_val = None if expected_gen is None else int(expected_gen)
        if payload.get("dispatch") or payload.get("plan_id") is None:
            report = coord.dispatch_ready(expected_generation=exp_gen_val)
        else:
            report = coord.commit_plan(str(payload["plan_id"]), expected_generation=exp_gen_val)
        return int(HTTPStatus.OK), report.to_dict()

    def _handle_furnace_verify(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_furnaces = payload.get("furnaces")
        if not isinstance(raw_furnaces, list) or not raw_furnaces:
            raise ValueError("'furnaces' must be a non-empty list of furnace specifications")
        furnaces = [FurnaceSpec.from_dict(item) for item in raw_furnaces]
        cutoff_ts = int(payload["cutoff_ts"])
        report = self._orchestrator.batch_coordinator.verify_furnace_parity(
            furnaces,
            cutoff_ts,
            shard_count=int(payload.get("shard_count", 4)),
            concurrent_uploads=bool(payload.get("concurrent_uploads", True)),
            interrupt=bool(payload.get("interrupt", True)),
            commit=bool(payload.get("commit", True)),
            expected_generation=(
                None if payload.get("expected_generation") is None else int(payload["expected_generation"])
            ),
        )
        return int(HTTPStatus.OK), report.to_dict()


def create_http_server(
    orchestrator: AnnealOrchestrator,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Creates a ThreadingHTTPServer bound to an AnnealRequestDispatcher."""
    dispatcher = AnnealRequestDispatcher(orchestrator)

    class AnnealHTTPHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = dispatcher.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = dispatcher.dispatch("POST", self.path, body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), AnnealHTTPHandler)
