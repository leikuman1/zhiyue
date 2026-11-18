"""Safe, provider-independent external model errors.

Messages never contain credentials, request bodies or remote response bodies.
"""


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
