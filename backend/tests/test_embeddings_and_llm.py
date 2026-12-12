"""Unit tests for VoyageEmbeddingService and hosted LLM provider abstractions."""

from __future__ import annotations

import json
import logging

import httpx
from pydantic import SecretStr
import pytest

from app.core.config import Settings
from app.core.exceptions import EmbeddingError, LLMProviderError, ServiceConfigurationError
from app.repositories.chunks import _format_vector_literal
from app.services.embeddings import VoyageEmbeddingService, validate_embedding_vector
from app.services.llm import (
    OpenAICompatibleLLMProvider,
    UnconfiguredLLMProvider,
    build_llm_provider,
)
from tests.conftest import make_test_settings, unit_vector_1024


def test_voyage_embed_documents_and_query_with_batching_and_retries(caplog) -> None:
    """VoyageEmbeddingService sends document/query input_types, batches, and retries 429/503."""
    requests_seen: list[dict] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.headers["Authorization"] == "Bearer test_voyage_secret_xyz"
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)

        if call_count == 1:
            return httpx.Response(429, json={"detail": "rate limited"})

        if body["input_type"] == "document":
            items = [
                {"index": idx, "embedding": list(unit_vector_1024(idx + 1))}
                for idx, _ in enumerate(body["input"])
            ]
            # Reverse order to verify index-based ordering restoration.
            items.reverse()
            return httpx.Response(200, json={"data": items})

        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": list(unit_vector_1024(99))}]},
        )

    settings = make_test_settings().model_copy(
        update={
            "VOYAGE_API_KEY": SecretStr("test_voyage_secret_xyz"),
            "VOYAGE_EMBEDDING_BATCH_SIZE": 2,
            "VOYAGE_MAX_RETRIES": 2,
            "VOYAGE_RETRY_BASE_SECONDS": 0.1,
        }
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    sleep_calls: list[float] = []
    svc = VoyageEmbeddingService(settings, http_client=client, sleep_fn=sleep_calls.append)

    with caplog.at_level(logging.DEBUG):
        doc_vecs = svc.embed_documents(["Batch SOP secret phrase 1", "Chunk 2", "Chunk 3"])
        query_vec = svc.embed_query("What is the particulate limit?")

    assert len(doc_vecs) == 3
    assert all(len(v) == 1024 for v in doc_vecs)
    assert doc_vecs[0] == unit_vector_1024(1)
    assert doc_vecs[1] == unit_vector_1024(2)
    assert doc_vecs[2] == unit_vector_1024(1)
    assert query_vec == unit_vector_1024(99)

    assert len(sleep_calls) == 1
    assert requests_seen[0]["input_type"] == "document"
    assert requests_seen[0]["model"] == "voyage-4-large"
    assert requests_seen[0]["output_dimension"] == 1024
    assert requests_seen[-1]["input_type"] == "query"

    # Never log API keys or document contents.
    assert "test_voyage_secret_xyz" not in caplog.text
    assert "Batch SOP secret phrase 1" not in caplog.text


def test_voyage_rejects_missing_key_wrong_dimension_and_auth_errors() -> None:
    """Missing key -> 503 config error; wrong dimension or 401 -> EmbeddingError without leaks."""
    no_key_settings = Settings(_env_file=None, VOYAGE_API_KEY=None)
    svc_no_key = VoyageEmbeddingService(no_key_settings)
    with pytest.raises(ServiceConfigurationError):
        svc_no_key.embed_query("USP 788")

    # Wrong vector dimension (512 instead of 1024)
    def bad_dim_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * 512}]})

    settings = make_test_settings().model_copy(
        update={
            "VOYAGE_API_KEY": SecretStr("voyage_secret_do_not_leak"),
            "VOYAGE_MAX_RETRIES": 1,
        }
    )
    svc_bad_dim = VoyageEmbeddingService(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(bad_dim_handler)),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        svc_bad_dim.embed_query("test query")

    # 401 should fail immediately without retries or exposing key.
    attempts = 0

    def auth_fail_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, json={"error": "unauthorized"})

    svc_auth_fail = VoyageEmbeddingService(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(auth_fail_handler)),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(EmbeddingError) as exc_info:
        svc_auth_fail.embed_query("test query")
    assert attempts == 1
    assert "voyage_secret_do_not_leak" not in str(exc_info.value)

    # Non-finite and zero vectors rejected cleanly in both validator and RPC formatter.
    with pytest.raises(EmbeddingError):
        validate_embedding_vector([float("nan")] + [0.0] * 1023, 1024)
    with pytest.raises(EmbeddingError):
        validate_embedding_vector([float("inf")] + [0.0] * 1023, 1024)
    with pytest.raises(EmbeddingError, match="zero vector"):
        validate_embedding_vector([0.0] * 1024, 1024)
    with pytest.raises(EmbeddingError):
        _format_vector_literal([0.1] * 512)
    with pytest.raises(EmbeddingError):
        _format_vector_literal([0.0] * 1024)
    with pytest.raises(EmbeddingError):
        _format_vector_literal([float("nan")] + [0.0] * 1023)
    with pytest.raises(EmbeddingError):
        _format_vector_literal([float("-inf")] + [0.0] * 1023)


def test_voyage_retries_transport_timeout_and_fails_cleanly() -> None:
    """TimeoutException triggers bounded retries before raising EmbeddingError."""
    attempts = 0

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out")

    settings = make_test_settings().model_copy(
        update={"VOYAGE_API_KEY": SecretStr("secret_key"), "VOYAGE_MAX_RETRIES": 2}
    )
    sleep_calls: list[float] = []
    svc = VoyageEmbeddingService(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
        sleep_fn=sleep_calls.append,
    )
    with pytest.raises(EmbeddingError):
        svc.embed_query("USP <788>")
    assert attempts == 3
    assert len(sleep_calls) == 2


def test_llm_provider_abstraction_unconfigured_and_openai_compatible() -> None:
    """Unconfigured LLM fails closed (503); OpenAICompatibleLLMProvider retries and validates."""
    default_settings = make_test_settings()
    provider = build_llm_provider(default_settings)
    assert isinstance(provider, UnconfiguredLLMProvider)
    with pytest.raises(ServiceConfigurationError):
        provider.generate(
            system_prompt="sys",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=100,
            temperature=0.0,
        )

    calls = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers["Authorization"] == "Bearer test_llm_secret_999"
        if calls == 1:
            return httpx.Response(503, json={"error": "overloaded"})
        return httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "choices": [{"message": {"content": "Storage is 2-8 C [1]."}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            },
        )

    llm_settings = default_settings.model_copy(
        update={
            "LLM_PROVIDER": "openai_compatible",
            "LLM_API_KEY": SecretStr("test_llm_secret_999"),
            "LLM_MODEL": "gpt-test",
            "LLM_MAX_RETRIES": 1,
            "LLM_RETRY_BASE_SECONDS": 0.1,
        }
    )
    llm = OpenAICompatibleLLMProvider(
        llm_settings,
        http_client=httpx.Client(transport=httpx.MockTransport(llm_handler)),
        sleep_fn=lambda _: None,
    )
    result = llm.generate(
        system_prompt="Answer strictly from context.",
        messages=[{"role": "user", "content": "What is storage temp?"}],
        max_tokens=200,
        temperature=0.0,
    )
    assert result.answer == "Storage is 2-8 C [1]."
    assert result.model == "gpt-test"
    assert calls == 2

    # Empty completion rejected cleanly without exposing credentials.
    def empty_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]})

    llm_empty = OpenAICompatibleLLMProvider(
        llm_settings,
        http_client=httpx.Client(transport=httpx.MockTransport(empty_handler)),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(LLMProviderError) as exc_info:
        llm_empty.generate(
            system_prompt="sys",
            messages=[{"role": "user", "content": "q"}],
            max_tokens=100,
            temperature=0.0,
        )
    assert "test_llm_secret_999" not in str(exc_info.value)
