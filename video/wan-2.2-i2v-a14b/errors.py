"""Structured errors, matching packages/generation-contracts error.v1.schema.json."""

from __future__ import annotations

import json


class WorkerError(Exception):
    """An error whose code and message are safe to return to clients."""

    def __init__(self, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field

    def to_result(self) -> dict[str, str]:
        error = {"code": self.code, "message": self.message}
        if self.field:
            error["field"] = self.field
        # RunPod marks a job FAILED when "error" is set and expects a string, so
        # the structured error is JSON-encoded (as the RunPod SDK does itself).
        return {"error": json.dumps(error, ensure_ascii=False)}


class ValidationError(WorkerError):
    def __init__(self, message: str, field: str | None = None, code: str = "INVALID_INPUT"):
        super().__init__(code, message, field)
