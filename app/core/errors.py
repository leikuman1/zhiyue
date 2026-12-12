"""Domain errors and safe, provider-independent external model errors.

Model error messages never contain credentials, request bodies or remote response bodies.
"""


class AppError(Exception):
    """Domain error mapped to structured HTTP error responses."""

    def __init__(self, code: str, status: int = 400):
        self.code = code
        self.status = status
        super().__init__(code)

    def detail(self) -> dict[str, str]:
        message = self.code
        if self.code == "previous_attempt_failed":
            message = "Previous attempt failed; use POST /tasks/{task_id}/retry with the existing task ID."
        return {"code": self.code, "message": message}


class ModelError(Exception):
    """Base error suitable for reporting without exposing provider payloads."""

    def __init__(self, message: str = "Model request failed", *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class ModelTimeout(ModelError):
    """A model request timed out."""


class ModelRateLimited(ModelError):
    """The provider returned HTTP 429."""


class ModelBadRequest(ModelError):
    """The provider rejected the request (HTTP 4xx except 429)."""


class ModelUnavailable(ModelError):
    """Connection failure, server error, or invalid provider response."""
