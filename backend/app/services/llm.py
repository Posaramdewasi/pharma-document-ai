"""Hosted LLM provider abstraction for grounded RAG question answering.

No LLM vendor credentials are invented or hardcoded. When `LLM_PROVIDER` is
`unconfigured` (default), `UnconfiguredLLMProvider` fails closed with HTTP 503
(`ServiceConfigurationError`) once retrieved evidence requires synthesis.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import time
from typing import Any, Protocol

import httpx

from app.core.config import Settings
from app.core.exceptions import LLMProviderError, ServiceConfigurationError

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class LLMGenerationResult:
    """Structured answer returned by a hosted LLM provider."""

    answer: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMProviderProtocol(Protocol):
    """Provider-agnostic interface for grounded chat completion."""

    @property
    def provider_name(self) -> str:
        """Configured provider identifier."""

    @property
    def model_name(self) -> str:
        """Configured model identifier."""

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> LLMGenerationResult:
        """Generate a grounded completion from system prompt and message turns."""


class UnconfiguredLLMProvider:
    """Fail-closed placeholder used until a hosted LLM provider is selected and configured."""

    @property
    def provider_name(self) -> str:
        return "unconfigured"

    @property
    def model_name(self) -> str:
        return "unconfigured"

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> LLMGenerationResult:
        _ = (system_prompt, messages, max_tokens, temperature)
        raise ServiceConfigurationError(
            "Hosted LLM provider is not configured. Select LLM_PROVIDER, LLM_MODEL, "
            "and LLM_API_KEY in backend environment configuration."
        )


class OpenAICompatibleLLMProvider:
    """OpenAI-compatible `/chat/completions` client with timeout and transient retries."""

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
    def provider_name(self) -> str:
        return self._settings.LLM_PROVIDER

    @property
    def model_name(self) -> str:
        return self._settings.LLM_MODEL or "unconfigured"

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> LLMGenerationResult:
        if self._settings.LLM_API_KEY is None:
            raise ServiceConfigurationError(
                "LLM_API_KEY is required when LLM_PROVIDER is enabled."
            )
        if not self._settings.LLM_MODEL:
            raise ServiceConfigurationError(
                "LLM_MODEL is required when LLM_PROVIDER is enabled."
            )

        endpoint = f"{self._settings.LLM_BASE_URL.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.LLM_API_KEY.get_secret_value()}",
            "Content-Type": "application/json",
        }
        chat_messages = [{"role": "system", "content": system_prompt}, *messages]
        payload: dict[str, Any] = {
            "model": self._settings.LLM_MODEL,
            "messages": chat_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self._settings.LLM_REASONING_EFFORT is not None:
            payload["reasoning_effort"] = self._settings.LLM_REASONING_EFFORT

        max_attempts = self._settings.LLM_MAX_RETRIES + 1
        last_error: LLMProviderError | None = None

        for attempt in range(max_attempts):
            try:
                response = self._post_json(endpoint, headers=headers, payload=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                logger.warning(
                    "LLM request error (%s) attempt %s/%s.",
                    type(exc).__name__,
                    attempt + 1,
                    max_attempts,
                )
                last_error = LLMProviderError("Hosted LLM request failed.")
                if attempt + 1 < max_attempts:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                raise last_error from exc

            if response.status_code in _RETRYABLE_STATUS_CODES:
                logger.warning(
                    "LLM transient HTTP %s attempt %s/%s.",
                    response.status_code,
                    attempt + 1,
                    max_attempts,
                )
                last_error = LLMProviderError(
                    f"Hosted LLM temporarily unavailable (HTTP {response.status_code})."
                )
                if attempt + 1 < max_attempts:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                raise last_error

            if response.status_code in {401, 403}:
                raise LLMProviderError("Hosted LLM authentication failed.")

            if response.status_code >= 400:
                raise LLMProviderError(
                    f"Hosted LLM rejected request (HTTP {response.status_code})."
                )

            return self._parse_response(response)

        raise last_error or LLMProviderError("Hosted LLM generation failed.")

    def _post_json(
        self, url: str, *, headers: dict[str, str], payload: dict[str, Any]
    ) -> httpx.Response:
        if self._http_client is not None:
            return self._http_client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self._settings.LLM_TIMEOUT_SECONDS,
            )
        with httpx.Client(timeout=self._settings.LLM_TIMEOUT_SECONDS) as client:
            return client.post(url, headers=headers, json=payload)

    def _backoff_seconds(self, attempt: int) -> float:
        return min(self._settings.LLM_RETRY_BASE_SECONDS * (2**attempt), 30.0)

    @staticmethod
    def _parse_optional_int(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    def _parse_response(self, response: httpx.Response) -> LLMGenerationResult:
        try:
            body = response.json()
        except ValueError as exc:
            raise LLMProviderError("Hosted LLM returned invalid JSON.") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise LLMProviderError("Hosted LLM returned no completion choices.")

        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        finish_reason_raw = first_choice.get("finish_reason")
        finish_reason = (
            finish_reason_raw.strip()[:64]
            if isinstance(finish_reason_raw, str) and finish_reason_raw.strip()
            else None
        )

        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        prompt_tokens = self._parse_optional_int(usage.get("prompt_tokens"))
        completion_tokens = self._parse_optional_int(usage.get("completion_tokens"))
        completion_details = (
            usage.get("completion_tokens_details")
            if isinstance(usage.get("completion_tokens_details"), dict)
            else {}
        )
        reasoning_tokens = self._parse_optional_int(
            completion_details.get("reasoning_tokens")
        )

        raw_model = body.get("model") if isinstance(body, dict) else None
        model_label = (
            raw_model.strip()[:120]
            if isinstance(raw_model, str) and raw_model.strip()
            else self.model_name
        )

        message = (
            first_choice.get("message")
            if isinstance(first_choice.get("message"), dict)
            else {}
        )
        content = message.get("content")
        reasoning_present = isinstance(message.get("reasoning"), str) and bool(
            message.get("reasoning", "").strip()
        )
        if not isinstance(content, str) or not content.strip():
            logger.warning(
                "Hosted LLM returned empty content (provider=%s, model=%s, "
                "finish_reason=%s, prompt_tokens=%s, completion_tokens=%s, "
                "reasoning_tokens=%s, reasoning_present=%s).",
                self.provider_name,
                model_label,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                reasoning_present,
            )
            if finish_reason == "length":
                raise LLMProviderError(
                    "Hosted LLM reached its output token limit before generating an answer."
                )
            raise LLMProviderError("Hosted LLM returned an empty response.")

        logger.debug(
            "Hosted LLM completion metadata (provider=%s, model=%s, finish_reason=%s, "
            "prompt_tokens=%s, completion_tokens=%s, reasoning_tokens=%s).",
            self.provider_name,
            model_label,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
        )

        return LLMGenerationResult(
            answer=content.strip(),
            provider=self.provider_name,
            model=model_label,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def build_llm_provider(settings: Settings) -> LLMProviderProtocol:
    """Construct the configured LLM provider adapter (fail-closed if unconfigured)."""
    if settings.LLM_PROVIDER == "unconfigured":
        return UnconfiguredLLMProvider()
    if settings.LLM_PROVIDER == "openai_compatible":
        return OpenAICompatibleLLMProvider(settings)
    raise ServiceConfigurationError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}")
