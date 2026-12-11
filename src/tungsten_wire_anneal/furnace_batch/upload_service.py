"""Thread-safe resumable shard upload sessions for the spool intake entry.

A session is the server-side resume checkpoint for one (optionally
bell-scoped) spool submission.  Clients split a furnace load into numbered
shards and may upload them:

* out of order (shard ids are independent),
* concurrently from multiple threads / HTTP requests (a single RLock guards
  all session state; per-shard validation runs through the stateless
  :class:`SpoolIntakeService`),
* repeatedly after a broken transfer (identical ``(shard_id, digest)`` is an
  idempotent replay; the status endpoint reports exactly which shard ids are
  still missing so the client can resume with only those).

A shard whose cleaned/accepted count is zero (empty payload, leader-wire /
empty-spool padding, or only rejected rows) is stored and acknowledged with
``accounted=False``; it never produces a ledger commit on its own.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

from tungsten_wire_anneal.furnace_batch.contracts import (
    BatchCoordConfig,
    ShardConflictError,
    ShardReceipt,
    SESSION_FINALIZED,
    SESSION_OPEN,
    UploadSessionClosedError,
    UploadSessionNotFoundError,
    UploadSessionStatus,
)
from tungsten_wire_anneal.swaging_spool_intake.contracts import RawSpoolTelemetry
from tungsten_wire_anneal.swaging_spool_intake.service import SpoolIntakeService


def raw_payload_digest(records: Sequence[RawSpoolTelemetry]) -> str:
    """Stable SHA-256 digest of raw shard rows, independent of upload order.

    Uses a compact canonical row encoding (no ``dataclasses.asdict`` deep
    copies) so digest cost stays linear and small for large shards.
    """
    rows = [
        [
            r.furnace_bell, r.spool_id, int(r.pass_seq), int(r.cycle_ts),
            repr(float(r.anneal_temp_c)), repr(float(r.h2_dewpoint_c)),
            repr(float(r.draw_reduction_pct)), repr(float(r.spool_tension_n)),
            repr(float(r.elongation_pct)), bool(r.is_leader_wire), repr(float(r.weight)),
            bool(getattr(r, "is_empty_spool", False)),
        ]
        for r in records
    ]
    rows.sort(key=lambda row: (str(row[0]), str(row[1]), int(row[2])))
    return hashlib.sha256(
        json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


@dataclass
class _StoredShard:
    shard_id: int
    digest: str
    records: tuple[RawSpoolTelemetry, ...]
    receipt: ShardReceipt


@dataclass
class _SessionState:
    session_id: str
    furnace_load_id: str
    cutoff_ts: int
    furnace_bell: str | None
    wire_class: str | None
    total_shards: int | None
    expected_shard_ids: tuple[int, ...]
    metadata: dict[str, Any]
    created_ts: int
    updated_ts: int
    state: str = SESSION_OPEN
    shards: dict[int, _StoredShard] = field(default_factory=dict)
    received_sequence: int = 0


class ResumableSpoolUploadService:
    """Collects numbered spool shards with resume, replay, and conflict checks."""

    def __init__(
        self,
        intake: SpoolIntakeService | None = None,
        config: BatchCoordConfig | None = None,
        clock: Any = time.time,
    ) -> None:
        self._config = config or BatchCoordConfig()
        self._intake = intake or SpoolIntakeService()
        self._clock = clock
        self._lock = threading.RLock()
        self._sessions: dict[str, _SessionState] = {}

    @property
    def config(self) -> BatchCoordConfig:
        return self._config

    @property
    def intake(self) -> SpoolIntakeService:
        return self._intake

    # ------------------------------------------------------------------ sessions
    def create_session(
        self,
        *,
        cutoff_ts: int,
        session_id: str | None = None,
        total_shards: int | None = None,
        expected_shard_ids: Sequence[int] | None = None,
        furnace_bell: str | None = None,
        furnace_load_id: str | None = None,
        wire_class: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> UploadSessionStatus:
        """Opens a new upload session (or returns an existing explicit id)."""
        sid = str(session_id) if session_id else f"up-{uuid.uuid4().hex[:16]}"
        if total_shards is not None and int(total_shards) < 1:
            raise ValueError("total_shards must be >= 1")
        expected = tuple(sorted({int(i) for i in (expected_shard_ids or ())}))
        if total_shards is not None and not expected:
            expected = tuple(range(int(total_shards)))
        now = int(self._clock())
        with self._lock:
            if sid in self._sessions:
                raise ShardConflictError(f"Upload session '{sid}' already exists")
            state = _SessionState(
                session_id=sid,
                furnace_load_id=str(furnace_load_id or sid),
                cutoff_ts=int(cutoff_ts),
                furnace_bell=None if furnace_bell is None else str(furnace_bell),
                wire_class=None if wire_class is None else str(wire_class),
                total_shards=None if total_shards is None else int(total_shards),
                expected_shard_ids=expected,
                metadata=dict(metadata or {}),
                created_ts=now,
                updated_ts=now,
            )
            self._sessions[sid] = state
            return self._status_locked(state)

    def get_session(self, session_id: str) -> UploadSessionStatus:
        """Returns the resume checkpoint for a session."""
        with self._lock:
            return self._status_locked(self._require_locked(session_id))

    #: Readable alias used by orchestrator/HTTP facades.
    status = get_session

    def list_sessions(self) -> tuple[UploadSessionStatus, ...]:
        """Returns status snapshots for every session (deterministic order)."""
        with self._lock:
            return tuple(self._status_locked(s) for s in (self._sessions[k] for k in sorted(self._sessions)))

    def _require_locked(self, session_id: str) -> _SessionState:
        state = self._sessions.get(str(session_id))
        if state is None:
            raise UploadSessionNotFoundError(f"Upload session '{session_id}' was not found")
        return state

    def _missing_ids_locked(self, state: _SessionState) -> tuple[int, ...]:
        if state.total_shards is not None:
            return tuple(i for i in range(int(state.total_shards)) if i not in state.shards)
        if state.expected_shard_ids:
            return tuple(i for i in state.expected_shard_ids if i not in state.shards)
        return ()

    def _status_locked(self, state: _SessionState) -> UploadSessionStatus:
        receipts = tuple(state.shards[sid].receipt for sid in sorted(state.shards))
        record_count = sum(len(s.records) for s in state.shards.values())
        accepted_count = sum(r.accepted_count for r in receipts)
        empty_ids = tuple(r.shard_id for r in receipts if r.empty)
        missing = self._missing_ids_locked(state)
        return UploadSessionStatus(
            session_id=state.session_id,
            furnace_load_id=state.furnace_load_id,
            cutoff_ts=state.cutoff_ts,
            furnace_bell=state.furnace_bell,
            wire_class=state.wire_class,
            total_shards=state.total_shards,
            expected_shard_ids=state.expected_shard_ids,
            state=state.state,
            received_shards=tuple(sorted(state.shards)),
            missing_shards=missing,
            shard_count=len(state.shards),
            record_count=record_count,
            accepted_count=accepted_count,
            empty_shard_ids=empty_ids,
            accounted=accepted_count > 0,
            created_ts=state.created_ts,
            updated_ts=state.updated_ts,
            shards=receipts,
            metadata=dict(state.metadata),
        )

    # ------------------------------------------------------------------- shards
    def upload_shard(
        self,
        session_id: str,
        shard_id: int,
        records: Sequence[RawSpoolTelemetry | dict[str, Any]],
        shard_digest: str | None = None,
    ) -> ShardReceipt:
        """Stores one shard; identical re-uploads replay, mutated ones conflict."""
        sid = str(session_id)
        shard = int(shard_id)
        if shard < 0:
            raise ValueError("shard_id must be >= 0")
        parsed = self._parse_records(records)
        digest = raw_payload_digest(parsed)
        if shard_digest is not None and str(shard_digest) != digest:
            raise ShardConflictError(
                f"Client-supplied digest for shard {shard} of session '{sid}' does not match payload"
            )

        # Per-shard validation is deliberately lightweight: row-level guards
        # plus a canonical digest of the accepted rows.  Ordering, cross-shard
        # and within-shard duplicate deduplication are settled once at
        # session finalize, where the complete furnace set is ingested exactly
        # like a direct whole-furnace upload.
        cutoff_ts = self._cutoff_for(sid)
        accepted_cleaned: list[Any] = []
        rejected_count = 0
        for raw in parsed:
            cleaned, _reason = self._intake.validate_record(raw, cutoff_ts=cutoff_ts)
            if cleaned is None:
                rejected_count += 1
            else:
                accepted_cleaned.append(cleaned)
        accepted_n = len(accepted_cleaned)
        canonical_digest = self._intake.compute_canonical_digest(accepted_cleaned)
        is_empty = accepted_n == 0

        with self._lock:
            state = self._require_locked(sid)
            if state.state == SESSION_FINALIZED:
                raise UploadSessionClosedError(
                    f"Session '{sid}' is finalized; open a new session for additional shards"
                )
            if state.total_shards is not None and shard >= int(state.total_shards):
                raise ValueError(
                    f"shard_id {shard} outside total_shards={state.total_shards} for session '{sid}'"
                )
            existing = state.shards.get(shard)
            if existing is not None:
                if existing.digest != digest:
                    raise ShardConflictError(
                        f"Shard {shard} of session '{sid}' already uploaded with a different payload"
                    )
                replayed = ShardReceipt(
                    session_id=sid,
                    shard_id=shard,
                    shard_digest=existing.digest,
                    replayed=True,
                    record_count=existing.receipt.record_count,
                    accepted_count=existing.receipt.accepted_count,
                    rejected_count=existing.receipt.rejected_count,
                    empty=existing.receipt.empty,
                    accounted=existing.receipt.accounted,
                    canonical_digest=existing.receipt.canonical_digest,
                    received_sequence=existing.receipt.received_sequence,
                )
                return replayed

            state.received_sequence += 1
            receipt = ShardReceipt(
                session_id=sid,
                shard_id=shard,
                shard_digest=digest,
                replayed=False,
                record_count=len(parsed),
                accepted_count=accepted_n,
                rejected_count=rejected_count,
                empty=is_empty,
                accounted=not is_empty,
                canonical_digest=canonical_digest,
                received_sequence=state.received_sequence,
            )
            state.shards[shard] = _StoredShard(
                shard_id=shard, digest=digest, records=tuple(parsed), receipt=receipt
            )
            state.updated_ts = int(self._clock())
            return receipt

    def _cutoff_for(self, session_id: str) -> int:
        # Look up under the lock only when needed; ingest validation needs the
        # session cutoff before the write lock is taken.
        with self._lock:
            state = self._sessions.get(str(session_id))
            if state is None:
                raise UploadSessionNotFoundError(f"Upload session '{session_id}' was not found")
            return state.cutoff_ts

    @staticmethod
    def _parse_records(records: Sequence[RawSpoolTelemetry | dict[str, Any]]) -> list[RawSpoolTelemetry]:
        if records is None or not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise ValueError("records must be a list of telemetry objects")
        parsed: list[RawSpoolTelemetry] = []
        for item in records:
            if isinstance(item, RawSpoolTelemetry):
                parsed.append(item)
            elif isinstance(item, dict):
                parsed.append(RawSpoolTelemetry.from_dict(item))
            else:
                raise ValueError("each shard record must be a telemetry object or JSON dict")
        return parsed

    # --------------------------------------------------------------- assembly
    def concat_records(self, session_id: str) -> tuple[RawSpoolTelemetry, ...]:
        """Concatenates stored shard rows in deterministic shard-id order."""
        with self._lock:
            state = self._require_locked(session_id)
            rows: list[RawSpoolTelemetry] = []
            for shard_id in sorted(state.shards):
                rows.extend(state.shards[shard_id].records)
            return tuple(rows)

    def shard_receipts(self, session_id: str) -> tuple[ShardReceipt, ...]:
        with self._lock:
            state = self._require_locked(session_id)
            return tuple(state.shards[sid].receipt for sid in sorted(state.shards))

    def mark_finalized(self, session_id: str) -> UploadSessionStatus:
        """Transitions an open session to finalized (assembly hand-off)."""
        with self._lock:
            state = self._require_locked(session_id)
            state.state = SESSION_FINALIZED
            state.updated_ts = int(self._clock())
            return self._status_locked(state)

    def reopen(self, session_id: str) -> UploadSessionStatus:
        """Reopens a finalized session (e.g. a late shard after reconciliation)."""
        with self._lock:
            state = self._require_locked(session_id)
            state.state = SESSION_OPEN
            state.updated_ts = int(self._clock())
            return self._status_locked(state)

    def release_payloads(self, session_id: str) -> None:
        """Drops stored raw rows after accounting to keep peak memory linear."""
        with self._lock:
            state = self._sessions.get(str(session_id))
            if state is None:
                return
            for stored in state.shards.values():
                stored.records = ()
            state.updated_ts = int(self._clock())

    def discard_session(self, session_id: str) -> None:
        """Removes a session and all staged shard state."""
        with self._lock:
            self._sessions.pop(str(session_id), None)
