"""Domain exception hierarchy mapped cleanly to HTTP responses."""


class AppError(Exception):
    """Base application error carrying a safe client-facing message and status code."""

    status_code: int = 500
    detail: str = "Internal server error."

    def __init__(self, detail: str | None = None, status_code: int | None = None) -> None:
        if detail is not None:
            self.detail = detail
        if status_code is not None:
            self.status_code = status_code
        super().__init__(self.detail)


class AuthenticationError(AppError):
    """Raised when a bearer token is missing, malformed, expired, or invalid."""

    status_code = 401
    detail = "Authentication required."


class AuthorizationError(AppError):
    """Raised when an authenticated user lacks permission for an action."""

    status_code = 403
    detail = "You do not have permission to perform this action."


class NotFoundError(AppError):
    """Raised when a requested resource does not exist."""

    status_code = 404
    detail = "Requested resource was not found."


class ConflictError(AppError):
    """Raised when an operation conflicts with existing state or uniqueness rules."""

    status_code = 409
    detail = "Operation conflicts with current resource state."


class ValidationError(AppError):
    """Raised when request inputs or uploaded file contents fail validation."""

    status_code = 400
    detail = "Invalid request."


class InvalidStateTransitionError(AppError):
    """Raised when a document or job status transition violates lifecycle rules."""

    status_code = 409
    detail = "Invalid state transition."


class ExtractionError(AppError):
    """Raised when PDF or DOCX text extraction fails or produces no usable text."""

    status_code = 422
    detail = "Document text extraction failed."


class ServiceConfigurationError(AppError):
    """Raised when required backend Supabase/storage configuration is missing."""

    status_code = 503
    detail = "Backend service is not configured."


class EmbeddingError(AppError):
    """Raised when hosted embedding generation or vector validation fails."""

    status_code = 502
    detail = "Embedding generation failed."


class LLMProviderError(AppError):
    """Raised when hosted LLM completion fails or returns invalid output."""

    status_code = 502
    detail = "LLM response generation failed."
