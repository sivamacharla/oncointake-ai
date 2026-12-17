"""Background-job tracking, so the UI can show real processing stages.

Jobs live in memory; when a StateStore is enabled each state change is also written to disk, and
jobs that were still queued or running when the process stopped come back as failed ("interrupted").
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from typing import Any

from .errors import job_not_found
from .models import Job, JobStage, utcnow
from .persistence import StateStore


class JobStore:
    def __init__(self, max_jobs: int = 500, state: StateStore | None = None):
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._stage_started: dict[str, float] = {}
        self._lock = threading.Lock()
        self.max_jobs = max_jobs
        self.state = state or StateStore(None)

    def restore(self) -> int:
        """Load stored jobs. Returns how many were interrupted by the last shutdown."""
        interrupted = 0
        for job in self.state.jobs():
            if job.status in ("queued", "running"):
                interrupted += 1
                job.status, job.stage, job.updated_at = "failed", "failed", utcnow()
                job.error = {"code": "interrupted", "message": "The service restarted before this job finished. Please retry."}
                self.state.save_job(job)
            with self._lock:
                self._jobs[job.job_id] = job
                while len(self._jobs) > self.max_jobs:
                    self._jobs.popitem(last=False)
        return interrupted

    def _persist(self, job: Job) -> None:
        self.state.save_job(job)

    def create(self, kind: str, patient_id: str | None = None, filename: str | None = None) -> Job:
        job = Job(job_id=uuid.uuid4().hex[:16], kind=kind, patient_id=patient_id, filename=filename)  # type: ignore[arg-type]
        with self._lock:
            self._jobs[job.job_id] = job
            self._stage_started[job.job_id] = time.perf_counter()
            while len(self._jobs) > self.max_jobs:
                old, _ = self._jobs.popitem(last=False)
                self._stage_started.pop(old, None)
            self._persist(job)
        return job.model_copy(deep=True)

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise job_not_found(job_id)
            return job.model_copy(deep=True)

    def _close_stage(self, job: Job) -> None:
        started = self._stage_started.get(job.job_id)
        if started is not None and job.stage not in ("queued",):
            job.stages.append(JobStage(stage=job.stage, ms=round((time.perf_counter() - started) * 1000, 2)))
        self._stage_started[job.job_id] = time.perf_counter()

    def stage(self, job_id: str, name: str, progress: int) -> None:
        with self._lock:
            job = self._jobs[job_id]
            self._close_stage(job)
            job.status = "running"
            job.stage = name
            job.progress = progress
            job.updated_at = utcnow()
            self._persist(job)

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            self._close_stage(job)
            job.status, job.stage, job.progress, job.result, job.updated_at = "completed", "completed", 100, result, utcnow()
            self._persist(job)

    def fail(self, job_id: str, error: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            self._close_stage(job)
            job.status, job.stage, job.error, job.updated_at = "failed", "failed", error, utcnow()
            self._persist(job)

    def running(self, kind: str) -> bool:
        with self._lock:
            return any(j.kind == kind and j.status in ("queued", "running") for j in self._jobs.values())
