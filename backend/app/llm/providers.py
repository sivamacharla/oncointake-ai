"""LLM providers. Any OpenAI-compatible /chat/completions endpoint works (OpenAI, vLLM, Ollama, LM Studio).

Retries: timeouts, connection errors, HTTP 429 (honouring Retry-After) and 5xx are retried with
exponential backoff. Other 4xx errors (bad key, bad model) fail fast. Every failure raises LLMError,
which the generator turns into a labelled deterministic fallback.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from ..logging_setup import get_logger, log_event

log = get_logger("llm")


class LLMError(Exception):
    def __init__(self, kind: str, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retry_after = retry_after


class LLMProvider(Protocol):
    name: str
    model: str | None

    def generate_json(self, system: str, user: str) -> dict[str, Any]: ...


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.I)


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 20.0,
        max_retries: int = 2,
        backoff: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.model = model
        self.max_retries = max_retries
        self.backoff = backoff
        self._sleep = sleep
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=httpx.Timeout(timeout), headers=headers, transport=transport)
        self.calls = 0

    def generate_json(self, system: str, user: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        attempt = 0
        while True:
            attempt += 1
            self.calls += 1
            started = time.perf_counter()
            try:
                response = self._client.post("/chat/completions", json=payload)
            except httpx.TimeoutException as exc:
                error = LLMError("timeout", f"LLM request timed out ({type(exc).__name__}).")
            except httpx.HTTPError as exc:
                error = LLMError("connection_error", f"Could not reach the LLM endpoint ({type(exc).__name__}).")
            else:
                if response.status_code == 200:
                    log_event(log, "llm_call", attempt=attempt, ms=round((time.perf_counter() - started) * 1000, 1), model=self.model)
                    return self._parse(response)
                if response.status_code == 429:
                    error = LLMError("rate_limited", "LLM endpoint rate-limited the request.", 429, _retry_after(response))
                elif response.status_code >= 500:
                    error = LLMError("server_error", f"LLM endpoint returned HTTP {response.status_code}.", response.status_code)
                else:
                    raise LLMError("http_error", f"LLM endpoint returned HTTP {response.status_code}.", response.status_code)
            log_event(log, "llm_call_failed", attempt=attempt, kind=error.kind, status=error.status)
            if attempt > self.max_retries:
                raise error
            delay = error.retry_after if error.retry_after is not None else self.backoff * (2 ** (attempt - 1))
            self._sleep(min(delay, 30.0))

    @staticmethod
    def _parse(response: httpx.Response) -> dict[str, Any]:
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("invalid_response", "LLM response did not have the expected shape.") from exc
        if not isinstance(content, str):
            raise LLMError("invalid_response", "LLM response content was not text.")
        try:
            parsed = json.loads(_FENCE.sub("", content))
        except json.JSONDecodeError as exc:
            raise LLMError("invalid_json", "LLM response was not valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise LLMError("invalid_json", "LLM response JSON was not an object.")
        return parsed

    def close(self) -> None:
        self._client.close()


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None
