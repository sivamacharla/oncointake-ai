"""Optional on-disk state, so uploads, corrections and job records survive a restart.

Off by default (tests and the evaluation never touch it). Set ONCO_STATE_DB_PATH to a file path to
turn it on; Docker Compose mounts a volume for it.

What is stored, in one SQLite file (stdlib sqlite3, WAL mode):
- uploads: the original bytes of every successfully ingested upload, replayed through the normal
  ingestion pipeline at startup (same validation, chunking and embedding), in upload order, so doc
  ids and citations come back the same. The vector index is rebuilt rather than trusted.
- corrections: the current user-confirmed value per patient and field.
- jobs: the last state of each background job. A job that was queued or running when the process
  stopped is marked failed ("interrupted") on the next start.

Synthetic demo data only: the file is not encrypted and has no access control beyond the file system.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

from .models import Correction, Job, utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS uploads (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    data BLOB NOT NULL,
    doc_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS corrections (
    patient_id TEXT NOT NULL,
    field TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (patient_id, field)
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    body TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


@dataclass
class StoredUpload:
    seq: int
    patient_id: str
    filename: str
    data: bytes
    doc_id: str


class StateStore:
    """No-op unless a path is given, so call sites do not need to check."""

    def __init__(self, path: Path | None, max_jobs: int = 500):
        self.path = path
        self.max_jobs = max_jobs
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(SCHEMA)

    @property
    def enabled(self) -> bool:
        return self._db is not None

    @property
    def mode(self) -> str:
        return "sqlite" if self.enabled else "memory"

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def _run(self, sql: str, params: tuple = ()) -> list[tuple]:
        if self._db is None:
            return []
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    # ------------------------------------------------------------ uploads
    def save_upload(self, patient_id: str, filename: str, data: bytes, doc_id: str) -> None:
        self._run(
            "INSERT INTO uploads (patient_id, filename, data, doc_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (patient_id, filename, data, doc_id, utcnow().isoformat()),
        )

    def uploads(self) -> list[StoredUpload]:
        rows = self._run("SELECT seq, patient_id, filename, data, doc_id FROM uploads ORDER BY seq")
        return [StoredUpload(*r) for r in rows]

    def drop_upload(self, seq: int) -> None:
        self._run("DELETE FROM uploads WHERE seq = ?", (seq,))

    # ------------------------------------------------------------ corrections
    def save_correction(self, patient_id: str, correction: Correction) -> None:
        self._run(
            "INSERT INTO corrections (patient_id, field, body) VALUES (?, ?, ?) "
            "ON CONFLICT(patient_id, field) DO UPDATE SET body = excluded.body",
            (patient_id, correction.field, correction.model_dump_json()),
        )

    def delete_correction(self, patient_id: str, field: str) -> None:
        self._run("DELETE FROM corrections WHERE patient_id = ? AND field = ?", (patient_id, field))

    def corrections(self) -> list[tuple[str, Correction]]:
        rows = self._run("SELECT patient_id, body FROM corrections ORDER BY patient_id, field")
        return [(pid, Correction.model_validate_json(body)) for pid, body in rows]

    # ------------------------------------------------------------ jobs
    def save_job(self, job: Job) -> None:
        if self._db is None:
            return
        self._run(
            "INSERT INTO jobs (job_id, body, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(job_id) DO UPDATE SET body = excluded.body, updated_at = excluded.updated_at",
            (job.job_id, job.model_dump_json(), job.updated_at.isoformat()),
        )
        self._run(
            "DELETE FROM jobs WHERE job_id NOT IN (SELECT job_id FROM jobs ORDER BY updated_at DESC LIMIT ?)",
            (self.max_jobs,),
        )

    def jobs(self) -> list[Job]:
        rows = self._run("SELECT body FROM jobs ORDER BY updated_at")
        out = []
        for (body,) in rows:
            try:
                out.append(Job.model_validate(json.loads(body)))
            except ValueError:
                continue  # a record from an older schema; not worth failing startup over
        return out

    def stats(self) -> dict[str, int | str | None]:
        if self._db is None:
            return {"mode": "memory"}
        counts = {t: self._run(f"SELECT COUNT(*) FROM {t}")[0][0] for t in ("uploads", "corrections", "jobs")}  # noqa: S608 (fixed names)
        return {"mode": "sqlite", "path": str(self.path), **counts}
