"""Application errors. Every error reaches the client as
{"error": {"code", "message", "details", "request_id"}}."""
from __future__ import annotations

from typing import Any


class AppError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}


class IngestionError(AppError):
    """A document could not be ingested. The code says why."""


def patient_not_found(patient_id: str) -> AppError:
    return AppError(404, "patient_not_found", f"Unknown synthetic patient '{patient_id}'.")


def job_not_found(job_id: str) -> AppError:
    return AppError(404, "job_not_found", f"Unknown job '{job_id}'.")
