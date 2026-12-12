"""Hosted embedding client and vector validation for Voyage AI (`voyage-4-large`).

Security & reliability guarantees:
- API key (`VOYAGE_API_KEY`) stays server-side and is never logged or included
  in exception messages.
- Document/chunk texts and query strings are never logged.
- Enforces `input_type='document'` for document chunks and `input_type='query'`
  for user queries.
- Validates returned vectors are finite floats of exact configured dimension
  (default 1024 for `voyage-4-large`).
- Implements bounded timeouts and retries on transient transport/429/5xx errors.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import math
import time
from typing import Any, Literal, Protocol

import httpx

from app.core.config import Settings
from app.core.exceptions import EmbeddingError, ServiceConfigurationError

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
EmbeddingInputType = Literal["document", "query"]


class EmbeddingServiceProtocol(Protocol):
    """Contract for hosted text embedding generation."""

    @property
    def model_name(self) -> str:
        """Identifier of the configured embedding model."""

    @property
    def dimension(self) -> int:
        """Expected vector dimension."""

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Generate document embeddings (`input_type='document'`)."""

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Generate a query embedding (`input_type='query'`)."""


def validate_embedding_vector(
    values: Sequence[Any], expected_dimension: int = 1024
) -> tuple[float, ...]:
    """Validate vector length, finiteness, and non-zero norm, returning a tuple."""
    if not isinstance(values, (list, tuple)) or isinstance(values, (str, bytes)):
        raise EmbeddingError("Embedding provider returned a non-vector payload.")
    if len(values) != expected_dimension:
        raise EmbeddingError(
            f"Embedding dimension mismatch: expected {expected_dimension}, got {len(values)}."
        )
    cleaned: list[float] = []
    has_non_zero = False
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise EmbeddingError("Embedding vector contains non-numeric coordinates.")
        coord = float(item)
        if not math.isfinite(coord):
            raise EmbeddingError("Embedding vector contains non-finite coordinates.")
        if coord != 0.0:
            has_non_zero = True
        cleaned.append(coord)
    if not has_non_zero:
        raise EmbeddingError("Embedding vector must not be the zero vector.")
    return tuple(cleaned)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError("Vectors must have equal dimensions for cosine similarity.")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VoyageEmbeddingService:
    """Voyage AI HTTP embeddings client with batching, retries, and dimension checks."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._http_client = http_client
        self._sleep = sleep_fn

    @property
    def model_name(self) -> str:
        return self._settings.VOYAGE_EMBEDDING_MODEL

    @property
    def dimension(self) -> int:
        return self._settings.VOYAGE_EMBEDDING_DIMENSION

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Embed extracted document chunks using `input_type='document'`."""
        if not texts:
            return []
        normalized = [self._require_non_empty_text(t, "document chunk") for t in texts]
        batch_size = self._settings.VOYAGE_EMBEDDING_BATCH_SIZE
        vectors: list[tuple[float, ...]] = []
        for offset in range(0, len(normalized), batch_size):
            batch = normalized[offset : offset + batch_size]
            vectors.extend(self._request_embeddings(batch, input_type="document"))
        return vectors

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Embed a user search/chat query using `input_type='query'`."""
        cleaned = self._require_non_empty_text(query, "query")
        result = self._request_embeddings([cleaned], input_type="query")
        return result[0]

    @staticmethod
    def _require_non_empty_text(text: str, label: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError(f"Cannot embed empty {label} text.")
        return text.strip()

    def _require_api_key(self) -> str:
        if self._settings.VOYAGE_API_KEY is None:
            raise ServiceConfigurationError(
                "VOYAGE_API_KEY is required for Voyage AI embedding generation."
            )
        return self._settings.VOYAGE_API_KEY.get_secret_value()

    def _request_embeddings(
        self, texts: list[str], *, input_type: EmbeddingInputType
    ) -> list[tuple[float, ...]]:
        api_key = self._require_api_key()
        endpoint = f"{self._settings.VOYAGE_API_BASE_URL.rstrip('/')}/embeddings"
        payload: dict[str, Any] = {
            "input": texts,
            "model": self.model_name,
            "input_type": input_type,
            "output_dimension": self.dimension,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        max_attempts = self._settings.VOYAGE_MAX_RETRIES + 1
        last_error: EmbeddingError | None = None

        for attempt in range(max_attempts):
            try:
                response = self._post_json(endpoint, headers=headers, payload=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                logger.warning(
                    "Voyage AI request error (%s) attempt %s/%s.",
                    type(exc).__name__,
                    attempt + 1,
                    max_attempts,
                )
                last_error = EmbeddingError("Embedding provider request failed.")
                if attempt + 1 < max_attempts:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                raise last_error from exc

            if response.status_code in _RETRYABLE_STATUS_CODES:
                logger.warning(
                    "Voyage AI transient HTTP %s on attempt %s/%s.",
                    response.status_code,
                    attempt + 1,
                    max_attempts,
                )
                last_error = EmbeddingError(
                    f"Embedding provider temporarily unavailable (HTTP {response.status_code})."
                )
                if attempt + 1 < max_attempts:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                raise last_error

            if response.status_code in {401, 403}:
                raise EmbeddingError("Embedding provider authentication failed.")

            if response.status_code >= 400:
                raise EmbeddingError(
                    f"Embedding provider rejected request (HTTP {response.status_code})."
                )

            return self._parse_response(response, expected_count=len(texts))

        raise last_error or EmbeddingError("Embedding generation failed.")

    def _post_json(
        self, url: str, *, headers: dict[str, str], payload: dict[str, Any]
    ) -> httpx.Response:
        if self._http_client is not None:
            return self._http_client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self._settings.VOYAGE_TIMEOUT_SECONDS,
            )
        with httpx.Client(timeout=self._settings.VOYAGE_TIMEOUT_SECONDS) as client:
            return client.post(url, headers=headers, json=payload)

    def _backoff_seconds(self, attempt: int) -> float:
        return min(self._settings.VOYAGE_RETRY_BASE_SECONDS * (2**attempt), 30.0)

    def _parse_response(
        self, response: httpx.Response, *, expected_count: int
    ) -> list[tuple[float, ...]]:
        try:
            body = response.json()
        except ValueError as exc:
            raise EmbeddingError("Embedding provider returned invalid JSON.") from exc

        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list) or len(items) != expected_count:
            raise EmbeddingError(
                f"Embedding count mismatch: expected {expected_count}, received "
                f"{len(items) if isinstance(items, list) else 'invalid'}."
            )

        if all(isinstance(item, dict) and "index" in item for item in items):
            items = sorted(items, key=lambda item: int(item["index"]))

        vectors: list[tuple[float, ...]] = []
        for item in items:
            if not isinstance(item, dict) or "embedding" not in item:
                raise EmbeddingError("Embedding response entry missing vector data.")
            vectors.append(validate_embedding_vector(item["embedding"], self.dimension))
        return vectors
