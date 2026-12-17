"""OpenAI-compatible model wrapper for free-tier providers (currently Cohere).

Configured through environment variables / .env:

  FREE_API_KEY        API key (falls back to COHERE_API_KEY, then GROQ_API_KEY)
  FREE_BASE_URL       default: https://api.cohere.ai/compatibility/v1
  FREE_MODEL          default: command-a-plus-05-2026  (Command A+ 218B)
  FREE_MIN_INTERVAL_SECONDS  pacing between requests (default 3.2s = ~19/min)
  FREE_REQUEST_TIMEOUT_SECONDS  per-HTTP-request timeout (default 120s)
  FREE_CALL_DEADLINE_SECONDS    total time budget for one call incl. retries (default 420s)

Why a wrapper:
  - DeepEval's JSON-mode path calls `client.beta.chat.completions.parse`, which
    adds tens of seconds on Cohere's compatibility endpoint and triggers
    APITimeoutError. Keeping JSON mode off uses regular `chat.completions.create`
    while DeepEval still extracts and validates the JSON response.
  - It bypasses DeepEval's tenacity retry wrapper and applies our own pacing +
    retry-after handling, so free-tier per-minute limits are waited out cleanly.
  - It retries transient transport failures (APITimeoutError / APIConnectionError)
    too, not just HTTP 429/5xx responses.
"""

import asyncio
import os
import re
import threading
import time

from deepeval.models import OpenAIModel
from openai import (
    APIConnectionError,
    APIStatusError,
    RateLimitError,
)

DEFAULT_BASE_URL = "https://api.cohere.ai/compatibility/v1"
DEFAULT_MODEL = "command-a-plus-05-2026"

_RETRY_RE = re.compile(r"try again in ((?:\d+(?:\.\d+)?(?:ms|s|m|h))+)")
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def get_api_key():
    return (
        os.getenv("FREE_API_KEY")
        or os.getenv("COHERE_API_KEY")
        or os.getenv("GROQ_API_KEY")
    )


def get_base_url():
    return os.getenv("FREE_BASE_URL", DEFAULT_BASE_URL)


def get_model_name():
    return os.getenv("FREE_MODEL", DEFAULT_MODEL)


def _unwrap_all(func):
    while hasattr(func, "__wrapped__"):
        func = func.__wrapped__
    return func


def _parse_retry_seconds(message, default=20.0):
    match = _RETRY_RE.search(message)
    if not match:
        return default
    total = 0.0
    for value, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", match.group(1)):
        total += float(value) * _UNIT_SECONDS[unit]
    return total


class FreeChatModel(OpenAIModel):
    """OpenAIModel with request pacing, timeout retries and retry-after handling."""

    def __init__(self, model=None, **kwargs):
        self._min_interval = float(
            os.getenv("FREE_MIN_INTERVAL_SECONDS", "3.2")
        )
        self._call_deadline = float(
            os.getenv("FREE_CALL_DEADLINE_SECONDS", "420")
        )
        self._last_call = 0.0
        # Sync pacing lock plus a lazily-created per-event-loop async lock.
        self._pace_lock = threading.Lock()
        self._async_pace_lock = None
        self._async_pace_lock_loop = None

        # Each HTTP attempt gets its own (generous) timeout. This overrides
        # DeepEval's default per-attempt timeout, which is derived from
        # DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS and can be too short for slow
        # free-tier providers answering long judge prompts.
        kwargs.setdefault(
            "timeout", float(os.getenv("FREE_REQUEST_TIMEOUT_SECONDS", "120"))
        )

        super().__init__(
            model=model or get_model_name(),
            api_key=get_api_key(),
            base_url=get_base_url(),
            temperature=0,
            **kwargs,
        )

    def supports_structured_outputs(self):
        return False

    def supports_json_mode(self):
        return False

    def _retry_delay(self, exc):
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers is not None:
            retry_after = headers.get("retry-after")
            if retry_after:
                try:
                    return max(float(retry_after), 1.0)
                except ValueError:
                    pass
        return max(_parse_retry_seconds(str(exc)), 1.0)

    def _transient_delay(self, exc, connection_failures=0):
        """Seconds to wait before retrying `exc`, or None if it is permanent."""
        if isinstance(exc, RateLimitError):
            return self._retry_delay(exc)
        if isinstance(exc, APIStatusError):
            if getattr(exc, "status_code", None) not in _RETRYABLE_STATUS_CODES:
                return None
            return self._retry_delay(exc)
        if isinstance(exc, APIConnectionError):  # includes APITimeoutError
            # Brief exponential backoff: 2, 4, 8, 16, 30, 30 ... seconds.
            return min(2.0 * (2 ** min(connection_failures, 4)), 30.0)
        return None

    def _get_async_pace_lock(self):
        loop = asyncio.get_running_loop()
        if self._async_pace_lock is None or self._async_pace_lock_loop is not loop:
            self._async_pace_lock = asyncio.Lock()
            self._async_pace_lock_loop = loop
        return self._async_pace_lock

    def _wait_for_slot(self):
        with self._pace_lock:
            wait = self._min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    async def _async_wait_for_slot(self):
        # The lock is essential: with DeepEval running many metric tasks
        # concurrently, without it every coroutine sleeps for the same slice
        # and then all wake up together, bursting requests at the provider and
        # causing 429s / hanging connections that time out.
        async with self._get_async_pace_lock():
            wait = self._min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    def generate(self, prompt, schema=None, audio=None):
        raw = _unwrap_all(OpenAIModel.generate)
        deadline = time.monotonic() + self._call_deadline
        connection_failures = 0
        while True:
            self._wait_for_slot()
            try:
                return raw(self, prompt, schema=schema, audio=audio)
            except (RateLimitError, APIStatusError, APIConnectionError) as exc:
                delay = self._transient_delay(exc, connection_failures)
                if delay is None:
                    raise
                if isinstance(exc, APIConnectionError):
                    connection_failures += 1
                if time.monotonic() + delay > deadline:
                    raise
                time.sleep(delay)

    async def a_generate(self, prompt, schema=None, audio=None):
        raw = _unwrap_all(OpenAIModel.a_generate)
        deadline = time.monotonic() + self._call_deadline
        connection_failures = 0
        while True:
            await self._async_wait_for_slot()
            try:
                return await raw(self, prompt, schema=schema, audio=audio)
            except (RateLimitError, APIStatusError, APIConnectionError) as exc:
                delay = self._transient_delay(exc, connection_failures)
                if delay is None:
                    raise
                if isinstance(exc, APIConnectionError):
                    connection_failures += 1
                if time.monotonic() + delay > deadline:
                    raise
                await asyncio.sleep(delay)
