"""Persistence behind one interface (spec §8/§9).

Storage is an API concern, so it lives here rather than in an installable package: the API
is the only consumer and ``apps/api`` is copied into the image directly. SQLAlchemy 2.x is
declared on ``discovery-engine`` because the API image installs that package.

One SQLAlchemy implementation serves SQLite (default) and PostgreSQL (via ``DATABASE_URL``).
There are no migrations: ``create_all`` runs once at startup. The generic ``records`` table
carries the JSON entities; ``jobs`` has explicit state/checkpoint/timestamp columns so a
restarted API reports the persisted state of a job, not an in-process guess.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from sqlalchemy import JSON, Index, String, create_engine, func
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

#: Kinds of entity held in the generic record table.
LIBRARY = "library"
SCREENING = "screening"
COMPOUND = "compound"
PREDICTION = "prediction"
DECISION = "decision"
DOSSIER = "dossier"
REVIEW_QUEUE = "review_queue"
BENCHMARK = "benchmark"

TERMINAL_STATES = frozenset({"COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED", "CANCELLED"})


def default_database_url() -> str:
    """Local SQLite file in the process temp directory, writable as root or appuser."""
    path = Path(tempfile.gettempdir()) / "ai-discovery-platform.sqlite3"
    return f"sqlite:///{path.as_posix()}"


class Repository(Protocol):
    """Typed view over every entity the API screens and reports on."""

    def create_library(
        self,
        name: str,
        compound_count: int,
        smiles: Sequence[str],
        origin: str,
    ) -> dict[str, Any]: ...
    def get_library(self, library_id: str) -> dict[str, Any] | None: ...
    def save_screening(self, record: dict[str, Any]) -> None: ...
    def get_screening(self, screening_id: str) -> dict[str, Any] | None: ...
    def find_screening_by_fingerprint(self, fingerprint: str) -> dict[str, Any] | None: ...

    def save_job(self, job: dict[str, Any]) -> None: ...
    def get_job(self, job_id: str) -> dict[str, Any] | None: ...
    def list_active_jobs(self) -> list[dict[str, Any]]: ...

    def save_compound(self, record: dict[str, Any]) -> None: ...
    def save_compounds(self, records: Sequence[dict[str, Any]]) -> None: ...
    def get_compound(self, compound_id: str) -> dict[str, Any] | None: ...
    def compounds_for_screening(self, screening_id: str) -> list[dict[str, Any]]: ...
    def rejected_compounds_for_screening(self, screening_id: str) -> list[dict[str, Any]]: ...

    def save_prediction(self, record: dict[str, Any]) -> None: ...
    def save_predictions(self, records: Sequence[dict[str, Any]]) -> None: ...
    def get_prediction(self, compound_id: str, endpoint: str) -> dict[str, Any] | None: ...
    def predictions_for_screening(self, screening_id: str) -> list[dict[str, Any]]: ...

    def save_decision(self, record: dict[str, Any]) -> None: ...
    def save_decisions(self, records: Sequence[dict[str, Any]]) -> None: ...
    def get_decision(self, compound_id: str) -> dict[str, Any] | None: ...

    def save_dossier(self, record: dict[str, Any]) -> None: ...
    def save_dossiers(self, records: Sequence[dict[str, Any]]) -> None: ...
    def get_dossier(self, compound_id: str) -> dict[str, Any] | None: ...
    def dossiers_for_screening(self, screening_id: str) -> list[dict[str, Any]]: ...

    def save_review_entry(self, record: dict[str, Any]) -> None: ...
    def save_review_entries(self, records: Sequence[dict[str, Any]]) -> None: ...
    def review_queue_for_screening(self, screening_id: str) -> list[dict[str, Any]]: ...

    def save_benchmark(self, record: dict[str, Any]) -> None: ...
    def get_benchmark(self, benchmark_id: str) -> dict[str, Any] | None: ...
    def counts(self) -> dict[str, int]: ...


class InMemoryRepository:
    """Test repository. Same interface, no filesystem and no SQLAlchemy engine."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, dict[str, Any]]] = {}
        self._jobs: dict[str, dict[str, Any]] = {}

    def _put(self, kind: str, record: dict[str, Any], id_field: str) -> None:
        bucket = self._records.setdefault(kind, {})
        bucket[str(record[id_field])] = copy.deepcopy(record)

    def _put_many(self, kind: str, records: Sequence[dict[str, Any]], id_field: str) -> None:
        bucket = self._records.setdefault(kind, {})
        for record in records:
            bucket[str(record[id_field])] = copy.deepcopy(record)

    def _get(self, kind: str, key: str) -> dict[str, Any] | None:
        record = self._records.get(kind, {}).get(key)
        return copy.deepcopy(record) if record is not None else None

    def _list(self, kind: str, screening_id: str | None = None) -> list[dict[str, Any]]:
        rows = [copy.deepcopy(r) for r in self._records.get(kind, {}).values()]
        if screening_id is not None:
            rows = [r for r in rows if r.get("screening_id") == screening_id]
        return rows

    def create_library(
        self,
        name: str,
        compound_count: int,
        smiles: Sequence[str],
        origin: str,
    ) -> dict[str, Any]:
        library_id = str(uuid4())
        record = {
            "id": library_id,
            "name": name,
            "compound_count": compound_count,
            "smiles": list(smiles),
            "origin": origin,
        }
        self._put(LIBRARY, record, "id")
        return copy.deepcopy(record)

    def get_library(self, library_id: str) -> dict[str, Any] | None:
        return self._get(LIBRARY, library_id)

    def save_screening(self, record: dict[str, Any]) -> None:
        self._put(SCREENING, record, "screening_id")

    def get_screening(self, screening_id: str) -> dict[str, Any] | None:
        return self._get(SCREENING, screening_id)

    def find_screening_by_fingerprint(self, fingerprint: str) -> dict[str, Any] | None:
        for record in self._records.get(SCREENING, {}).values():
            if record.get("request_fingerprint") == fingerprint:
                return copy.deepcopy(record)
        return None

    def save_job(self, job: dict[str, Any]) -> None:
        self._jobs[job["job_id"]] = copy.deepcopy(job)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(job_id)
        return copy.deepcopy(job) if job is not None else None

    def list_active_jobs(self) -> list[dict[str, Any]]:
        return [
            copy.deepcopy(job)
            for job in self._jobs.values()
            if job.get("state") not in TERMINAL_STATES
        ]

    def save_compound(self, record: dict[str, Any]) -> None:
        self._put(COMPOUND, record, "compound_id")

    def save_compounds(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(COMPOUND, records, "compound_id")

    def get_compound(self, compound_id: str) -> dict[str, Any] | None:
        return self._get(COMPOUND, compound_id)

    def compounds_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return sorted(
            (row for row in self._list(COMPOUND, screening_id) if row.get("valid")),
            key=lambda row: row.get("position", 0),
        )

    def rejected_compounds_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return sorted(
            (row for row in self._list(COMPOUND, screening_id) if row.get("valid") is False),
            key=lambda row: row.get("position", 0),
        )

    def save_prediction(self, record: dict[str, Any]) -> None:
        self._put(PREDICTION, record, "record_id")

    def save_predictions(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(PREDICTION, records, "record_id")

    def get_prediction(self, compound_id: str, endpoint: str) -> dict[str, Any] | None:
        for record in self._records.get(PREDICTION, {}).values():
            if record.get("compound_id") == compound_id and record.get("endpoint") == endpoint:
                return copy.deepcopy(record)
        return None

    def predictions_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return self._list(PREDICTION, screening_id)

    def save_decision(self, record: dict[str, Any]) -> None:
        self._put(DECISION, record, "compound_id")

    def save_decisions(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(DECISION, records, "compound_id")

    def get_decision(self, compound_id: str) -> dict[str, Any] | None:
        return self._get(DECISION, compound_id)

    def save_dossier(self, record: dict[str, Any]) -> None:
        self._put(DOSSIER, record, "compound_id")

    def save_dossiers(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(DOSSIER, records, "compound_id")

    def get_dossier(self, compound_id: str) -> dict[str, Any] | None:
        return self._get(DOSSIER, compound_id)

    def dossiers_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return self._list(DOSSIER, screening_id)

    def save_review_entry(self, record: dict[str, Any]) -> None:
        self._put(REVIEW_QUEUE, record, "record_id")

    def save_review_entries(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(REVIEW_QUEUE, records, "record_id")

    def review_queue_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return sorted(
            self._list(REVIEW_QUEUE, screening_id),
            key=lambda record: record.get("position", 0),
        )

    def save_benchmark(self, record: dict[str, Any]) -> None:
        self._put(BENCHMARK, record, "benchmark_id")

    def get_benchmark(self, benchmark_id: str) -> dict[str, Any] | None:
        return self._get(BENCHMARK, benchmark_id)

    def counts(self) -> dict[str, int]:
        return {
            "libraries": len(self._records.get(LIBRARY, {})),
            "jobs": len(self._jobs),
            "screenings": len(self._records.get(SCREENING, {})),
            "benchmarks": len(self._records.get(BENCHMARK, {})),
        }


class Base(DeclarativeBase):
    pass


class RecordRow(Base):
    __tablename__ = "storage_records"
    kind: Mapped[str] = mapped_column(String(32), primary_key=True)
    entity_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    screening_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    fingerprint: Mapped[str | None] = mapped_column(String(128), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


class JobRow(Base):
    __tablename__ = "storage_jobs"
    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    screening_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    state: Mapped[str] = mapped_column(String(64))
    checkpoint: Mapped[dict[str, Any]] = mapped_column(JSON)
    warnings: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    created_at: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[str] = mapped_column(String(64))
    started_at: Mapped[str | None] = mapped_column(String(64), nullable=True)
    finished_at: Mapped[str | None] = mapped_column(String(64), nullable=True)


Index("ix_records_kind_screening", RecordRow.kind, RecordRow.screening_id)
Index("ix_records_kind_fingerprint", RecordRow.kind, RecordRow.fingerprint)
Index("ix_jobs_state", JobRow.state)


class SqlAlchemyRepository:
    """SQLAlchemy 2.x repository; URL selects SQLite or PostgreSQL."""

    def __init__(self, url: str) -> None:
        kwargs: dict[str, Any] = {}
        if url.startswith("sqlite:"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.engine = create_engine(url, **kwargs)
        Base.metadata.create_all(self.engine)

    def _put(self, kind: str, record: dict[str, Any], id_field: str) -> None:
        row = RecordRow(
            kind=kind,
            entity_id=str(record[id_field]),
            screening_id=record.get("screening_id"),
            fingerprint=record.get("request_fingerprint"),
            payload=copy.deepcopy(record),
        )
        with Session(self.engine) as session:
            session.merge(row)
            session.commit()

    def _put_many(self, kind: str, records: Sequence[dict[str, Any]], id_field: str) -> None:
        rows = [
            RecordRow(
                kind=kind,
                entity_id=str(record[id_field]),
                screening_id=record.get("screening_id"),
                fingerprint=record.get("request_fingerprint"),
                payload=copy.deepcopy(record),
            )
            for record in records
        ]
        if not rows:
            return
        with Session(self.engine) as session:
            for row in rows:
                session.merge(row)
            session.commit()

    def _get(self, kind: str, key: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(RecordRow, (kind, key))
            return copy.deepcopy(row.payload) if row is not None else None

    def _list(self, kind: str, screening_id: str | None = None) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            query = session.query(RecordRow).filter(RecordRow.kind == kind)
            if screening_id is not None:
                query = query.filter(RecordRow.screening_id == screening_id)
            return [copy.deepcopy(row.payload) for row in query.all()]

    def create_library(
        self,
        name: str,
        compound_count: int,
        smiles: Sequence[str],
        origin: str,
    ) -> dict[str, Any]:
        record = {
            "id": str(uuid4()),
            "name": name,
            "compound_count": compound_count,
            "smiles": list(smiles),
            "origin": origin,
        }
        self._put(LIBRARY, record, "id")
        return record

    def get_library(self, library_id: str) -> dict[str, Any] | None:
        return self._get(LIBRARY, library_id)

    def save_screening(self, record: dict[str, Any]) -> None:
        self._put(SCREENING, record, "screening_id")

    def get_screening(self, screening_id: str) -> dict[str, Any] | None:
        return self._get(SCREENING, screening_id)

    def find_screening_by_fingerprint(self, fingerprint: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = (
                session.query(RecordRow)
                .filter(RecordRow.kind == SCREENING, RecordRow.fingerprint == fingerprint)
                .first()
            )
            return copy.deepcopy(row.payload) if row is not None else None

    def save_job(self, job: dict[str, Any]) -> None:
        row = JobRow(**{column.name: job.get(column.name) for column in JobRow.__table__.columns})
        with Session(self.engine) as session:
            session.merge(row)
            session.commit()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(JobRow, job_id)
            return _job_to_dict(row) if row is not None else None

    def list_active_jobs(self) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            rows = session.query(JobRow).filter(JobRow.state.notin_(TERMINAL_STATES)).all()
            return [_job_to_dict(row) for row in rows]

    def save_compound(self, record: dict[str, Any]) -> None:
        self._put(COMPOUND, record, "compound_id")

    def save_compounds(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(COMPOUND, records, "compound_id")

    def get_compound(self, compound_id: str) -> dict[str, Any] | None:
        return self._get(COMPOUND, compound_id)

    def compounds_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return sorted(
            (row for row in self._list(COMPOUND, screening_id) if row.get("valid")),
            key=lambda row: row.get("position", 0),
        )

    def rejected_compounds_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return sorted(
            (row for row in self._list(COMPOUND, screening_id) if row.get("valid") is False),
            key=lambda row: row.get("position", 0),
        )

    def save_prediction(self, record: dict[str, Any]) -> None:
        self._put(PREDICTION, record, "record_id")

    def save_predictions(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(PREDICTION, records, "record_id")

    def get_prediction(self, compound_id: str, endpoint: str) -> dict[str, Any] | None:
        for record in self._list(PREDICTION):
            if record.get("compound_id") == compound_id and record.get("endpoint") == endpoint:
                return record
        return None

    def predictions_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return self._list(PREDICTION, screening_id)

    def save_decision(self, record: dict[str, Any]) -> None:
        self._put(DECISION, record, "compound_id")

    def save_decisions(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(DECISION, records, "compound_id")

    def get_decision(self, compound_id: str) -> dict[str, Any] | None:
        return self._get(DECISION, compound_id)

    def save_dossier(self, record: dict[str, Any]) -> None:
        self._put(DOSSIER, record, "compound_id")

    def save_dossiers(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(DOSSIER, records, "compound_id")

    def get_dossier(self, compound_id: str) -> dict[str, Any] | None:
        return self._get(DOSSIER, compound_id)

    def dossiers_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return self._list(DOSSIER, screening_id)

    def save_review_entry(self, record: dict[str, Any]) -> None:
        self._put(REVIEW_QUEUE, record, "record_id")

    def save_review_entries(self, records: Sequence[dict[str, Any]]) -> None:
        self._put_many(REVIEW_QUEUE, records, "record_id")

    def review_queue_for_screening(self, screening_id: str) -> list[dict[str, Any]]:
        return sorted(
            self._list(REVIEW_QUEUE, screening_id),
            key=lambda record: record.get("position", 0),
        )

    def save_benchmark(self, record: dict[str, Any]) -> None:
        self._put(BENCHMARK, record, "benchmark_id")

    def get_benchmark(self, benchmark_id: str) -> dict[str, Any] | None:
        return self._get(BENCHMARK, benchmark_id)

    def counts(self) -> dict[str, int]:
        with Session(self.engine) as session:
            rows = session.query(RecordRow.kind, func.count()).group_by(RecordRow.kind).all()
            by_kind = dict(rows)
            jobs = session.query(JobRow).count()
        return {
            "libraries": int(by_kind.get(LIBRARY, 0)),
            "jobs": int(jobs),
            "screenings": int(by_kind.get(SCREENING, 0)),
            "benchmarks": int(by_kind.get(BENCHMARK, 0)),
        }


def _job_to_dict(row: JobRow) -> dict[str, Any]:
    return {
        "job_id": row.job_id,
        "screening_id": row.screening_id,
        "state": row.state,
        "checkpoint": row.checkpoint,
        "warnings": row.warnings,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "started_at": row.started_at,
        "finished_at": row.finished_at,
    }


def build_repository(url: str | None = None) -> Repository:
    """Build the repository from ``DATABASE_URL``; SQLite is the local default."""
    chosen = url if url is not None else os.environ.get("DATABASE_URL") or default_database_url()
    return SqlAlchemyRepository(chosen)


def fingerprint_request(payload: dict[str, Any]) -> str:
    """Stable idempotency key for a screening submission."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
