from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
_LOGGER = logging.getLogger("draco.groq")
_DURATION_PART = re.compile(r"(?P<value>\d+(?:\.\d+)?)(?P<unit>ms|s|m|h)")


class ProviderConfigurationError(RuntimeError):
    code = "PROVIDER_CONFIGURATION"


class RateLimitConfigurationError(RuntimeError):
    code = "RATE_LIMIT_CONFIGURATION"


class RateLimitExhausted(RuntimeError):
    code = "RATE_LIMIT_EXHAUSTED"

    def __init__(self, message: str, reset_at: Optional[str] = None) -> None:
        super().__init__(message)
        self.reset_at = reset_at


class ProviderRequestError(RuntimeError):
    code = "PROVIDER_REQUEST_FAILED"


@dataclass(frozen=True)
class GroqSettings:
    api_key: str
    base_url: str
    standard_model: str
    fast_model: str
    request_timeout: float
    max_concurrency: int
    max_retries: int
    retry_after_threshold_seconds: float
    retry_jitter_seconds: float
    session_ttl_seconds: int
    limits_path: Path
    pricing_path: Path


@dataclass
class Completion:
    text: str
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    rate_limit_wait_ms: float
    model: str
    finish_reason: Optional[str] = None
    queue_wait_ms: float = 0.0


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
    except OSError as exc:
        raise ProviderConfigurationError(f"Unable to read configuration file: {path.name}") from exc
    if not isinstance(data, dict):
        raise ProviderConfigurationError(f"Configuration file must contain a YAML mapping: {path.name}")
    return data


def load_settings() -> GroqSettings:
    load_dotenv(ROOT / ".env", override=False)
    limits_path = Path(os.getenv("GROQ_LIMITS_FILE", str(ROOT / "config" / "groq_limits.yaml")))
    pricing_path = Path(os.getenv("GROQ_PRICING_FILE", str(ROOT / "config" / "groq_pricing.yaml")))
    limits = _read_yaml(limits_path)
    defaults = limits.get("defaults") or {}
    models = limits.get("models") or {}
    configured_models = list(models) if isinstance(models, dict) else []
    standard_default = defaults.get("standard_model") or (configured_models[0] if configured_models else "")
    fast_default = defaults.get("fast_model") or standard_default
    return GroqSettings(
        api_key=os.getenv("GROQ_API_KEY", "").strip(),
        base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        standard_model=os.getenv("GROQ_STANDARD_MODEL", standard_default).strip(),
        fast_model=os.getenv("GROQ_FAST_MODEL", fast_default).strip(),
        request_timeout=float(os.getenv("GROQ_REQUEST_TIMEOUT", defaults.get("request_timeout_seconds", 60))),
        max_concurrency=max(1, int(os.getenv("GROQ_MAX_CONCURRENCY", defaults.get("max_concurrency", 3)))),
        max_retries=max(0, int(os.getenv("GROQ_MAX_RETRIES", defaults.get("max_retries", 8)))),
        retry_after_threshold_seconds=float(
            os.getenv(
                "GROQ_RETRY_AFTER_THRESHOLD_SECONDS",
                defaults.get("retry_after_threshold_seconds", 60),
            )
        ),
        retry_jitter_seconds=max(
            0.0,
            float(os.getenv("GROQ_RETRY_JITTER_SECONDS", defaults.get("retry_jitter_seconds", 0.25))),
        ),
        session_ttl_seconds=max(60, int(os.getenv("DRACO_SESSION_TTL_SECONDS", 3600))),
        limits_path=limits_path,
        pricing_path=pricing_path,
    )


def estimate_tokens_for_limiter(text: str, max_tokens: int) -> int:
    # This conservative byte-based estimate is only for rate-capacity reservation.
    return max(1, math.ceil(len(text.encode("utf-8")) / 3)) + max_tokens


def _parse_duration(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    matches = list(_DURATION_PART.finditer(value.strip().lower()))
    if not matches:
        return None
    multipliers = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(match.group("value")) * multipliers[match.group("unit")] for match in matches)


def _retry_after_seconds(value: Optional[str]) -> Optional[float]:
    seconds = _parse_duration(value)
    if seconds is not None:
        return seconds
    if not value:
        return None
    try:
        reset = parsedate_to_datetime(value)
        if reset.tzinfo is None:
            reset = reset.replace(tzinfo=timezone.utc)
        return max(0.0, (reset - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _response_message(body: bytes) -> str:
    try:
        parsed = json.loads(body)
        error = parsed.get("error", parsed) if isinstance(parsed, dict) else parsed
        if isinstance(error, dict):
            message = error.get("message") or error.get("detail") or "Groq request failed"
        else:
            message = str(error)
    except (ValueError, UnicodeDecodeError):
        message = body.decode("utf-8", errors="replace")
    return " ".join(str(message).split())[:400]


def _is_daily_limit(message: str) -> bool:
    lowered = message.lower()
    return any(term in lowered for term in ("daily", "per day", "rpd", "tpd", "daily quota"))


def _reset_at(headers: httpx.Headers, retry_after: Optional[float]) -> Optional[str]:
    reset_header = headers.get("x-ratelimit-reset-requests") or headers.get("x-ratelimit-reset-tokens")
    delay = _parse_duration(reset_header) if reset_header else retry_after
    if delay is None:
        return None
    reset = datetime.fromtimestamp(time.time() + delay, tz=timezone.utc)
    return reset.isoformat(timespec="seconds")


class _TokenBucket:
    def __init__(self, rpm: int, tpm: int) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self.requests = float(rpm)
        self.tokens = float(tpm)
        self.updated_at = time.monotonic()
        self.lock = asyncio.Lock()

    async def reserve(self, token_estimate: int) -> float:
        if token_estimate > self.tpm:
            raise RateLimitConfigurationError(
                f"Estimated request size ({token_estimate} tokens) exceeds configured TPM for this model ({self.tpm})."
            )
        waited = 0.0
        while True:
            async with self.lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self.updated_at)
                self.requests = min(float(self.rpm), self.requests + elapsed * self.rpm / 60.0)
                self.tokens = min(float(self.tpm), self.tokens + elapsed * self.tpm / 60.0)
                self.updated_at = now
                request_wait = max(0.0, 1.0 - self.requests) * 60.0 / self.rpm
                token_wait = max(0.0, token_estimate - self.tokens) * 60.0 / self.tpm
                delay = max(request_wait, token_wait)
                if delay <= 0.0:
                    self.requests -= 1.0
                    self.tokens -= token_estimate
                    return waited
            await asyncio.sleep(delay)
            waited += delay

    async def update_from_headers(self, headers: httpx.Headers) -> None:
        async with self.lock:
            request_limit = headers.get("x-ratelimit-limit-rpm") or headers.get("x-ratelimit-limit-requests-minute")
            token_limit = headers.get("x-ratelimit-limit-tokens")
            request_remaining = headers.get("x-ratelimit-remaining-rpm") or headers.get(
                "x-ratelimit-remaining-requests-minute"
            )
            token_remaining = headers.get("x-ratelimit-remaining-tokens")
            if request_limit and request_limit.isdigit() and int(request_limit) > 0:
                self.rpm = int(request_limit)
                self.requests = min(self.requests, float(self.rpm))
            if token_limit and token_limit.isdigit() and int(token_limit) > 0:
                self.tpm = int(token_limit)
                self.tokens = min(self.tokens, float(self.tpm))
            if request_remaining and request_remaining.isdigit():
                self.requests = min(float(self.rpm), float(request_remaining))
            if token_remaining and token_remaining.isdigit():
                self.tokens = min(float(self.tpm), float(token_remaining))
            self.updated_at = time.monotonic()

    async def peek_wait_seconds(self, token_estimate: int, calls: int = 1) -> float:
        async with self.lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self.updated_at)
            requests = min(float(self.rpm), self.requests + elapsed * self.rpm / 60.0)
            tokens = min(float(self.tpm), self.tokens + elapsed * self.tpm / 60.0)
            request_wait = max(0.0, float(calls) - requests) * 60.0 / self.rpm
            token_wait = max(0.0, float(token_estimate) - tokens) * 60.0 / self.tpm
            return max(request_wait, token_wait)

    async def reconcile(self, estimated_tokens: int, actual_total_tokens: Optional[int]) -> None:
        if actual_total_tokens is None or actual_total_tokens < 0:
            return
        refund = estimated_tokens - actual_total_tokens
        if refund <= 0:
            return
        async with self.lock:
            self.tokens = min(float(self.tpm), self.tokens + float(refund))
            self.updated_at = time.monotonic()


class GroqClient:
    def __init__(self, settings: GroqSettings) -> None:
        self.settings = settings
        self.limits_config = _read_yaml(settings.limits_path)
        self.pricing_config = _read_yaml(settings.pricing_path)
        self.model_limits = self.limits_config.get("models") or {}
        self.model_prices = self.pricing_config.get("models") or {}
        self.client: Optional[httpx.AsyncClient] = None
        self.available_models: set[str] = set()
        self.catalog_error: Optional[str] = None
        self._semaphore = asyncio.Semaphore(settings.max_concurrency)
        self._buckets: dict[str, _TokenBucket] = {}

    async def startup(self) -> None:
        headers = {"Authorization": f"Bearer {self.settings.api_key}"} if self.settings.api_key else {}
        self.client = httpx.AsyncClient(
            base_url=f"{self.settings.base_url}/",
            headers=headers,
            timeout=httpx.Timeout(self.settings.request_timeout),
            limits=httpx.Limits(
                max_connections=self.settings.max_concurrency,
                max_keepalive_connections=self.settings.max_concurrency,
            ),
        )
        if not self.settings.api_key:
            self.catalog_error = "GROQ_API_KEY is missing. Add it to .env to use Groq."
            return
        models_to_check = {self.settings.standard_model, self.settings.fast_model}
        try:
            response = await self.client.get("models")
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise ValueError("GET /models returned an unexpected response shape")
            self.available_models = {
                item["id"]
                for item in payload.get("data", [])
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            }
            missing = sorted(models_to_check - self.available_models)
            if missing:
                self.catalog_error = "Configured Groq model(s) not found in GET /models: " + ", ".join(missing)
        except (httpx.HTTPError, ValueError) as exc:
            self.catalog_error = f"Unable to verify configured Groq models at startup: {type(exc).__name__}."
        if self.catalog_error:
            _LOGGER.error("%s", self.catalog_error)

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()
            self.client = None

    def require_ready(self, model: str) -> httpx.AsyncClient:
        if not self.settings.api_key:
            raise ProviderConfigurationError("GROQ_API_KEY is missing. Add it to .env to use Groq.")
        if self.catalog_error:
            raise ProviderConfigurationError(self.catalog_error)
        if model not in self.available_models:
            raise ProviderConfigurationError(f"Model '{model}' was not verified against GET /models at startup.")
        if self.client is None:
            raise ProviderConfigurationError("Groq client is not initialized.")
        return self.client

    def _bucket_for(self, model: str) -> _TokenBucket:
        model_config = self.model_limits.get(model)
        if not isinstance(model_config, dict):
            raise RateLimitConfigurationError(
                f"Set per-minute limits for '{model}' in config/groq_limits.yaml before real inference "
                "(missing: rpm, tpm)."
            )
        invalid = [
            key
            for key in ("rpm", "tpm")
            if isinstance(model_config.get(key), bool)
            or not isinstance(model_config.get(key), int)
            or model_config[key] <= 0
        ]
        if invalid:
            raise RateLimitConfigurationError(
                f"Set positive per-minute limits for '{model}' in config/groq_limits.yaml "
                f"(invalid or missing: {', '.join(invalid)})."
            )
        bucket = self._buckets.get(model)
        if bucket is None:
            bucket = _TokenBucket(model_config["rpm"], model_config["tpm"])
            self._buckets[model] = bucket
        return bucket

    def price_for(self, model: str) -> Optional[dict[str, Any]]:
        price = self.model_prices.get(model)
        return price if isinstance(price, dict) else None

    async def estimate_wait_ms(self, model: str, token_estimate: int, calls: int = 1) -> float:
        if model not in self.model_limits:
            return 0.0
        bucket = self._bucket_for(model)
        return (await bucket.peek_wait_seconds(token_estimate, calls=calls)) * 1000.0

    async def complete(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        on_delta: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> Completion:
        client = self.require_ready(model)
        bucket = self._bucket_for(model)
        estimated_tokens = estimate_tokens_for_limiter(prompt, max_tokens)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        model_config = self.model_limits.get(model)
        if isinstance(model_config, dict) and model_config.get("reasoning_effort"):
            payload["reasoning_effort"] = model_config["reasoning_effort"]

        rate_limit_wait_ms = 0.0
        queue_wait_ms = 0.0
        output: list[str] = []
        input_tokens: Optional[int] = None
        output_tokens: Optional[int] = None
        finish_reason: Optional[str] = None
        emitted_chars = 0

        for attempt in range(self.settings.max_retries + 1):
            rate_limit_wait_ms += await bucket.reserve(estimated_tokens) * 1000
            retry_delay: Optional[float] = None
            queue_started = time.monotonic()
            async with self._semaphore:
                queue_wait_ms += (time.monotonic() - queue_started) * 1000
                try:
                    async with client.stream("POST", "chat/completions", json=payload) as response:
                        await bucket.update_from_headers(response.headers)
                        if response.status_code == 429:
                            body = await response.aread()
                            message = _response_message(body)
                            retry_after = _retry_after_seconds(response.headers.get("retry-after"))
                            reset = _reset_at(response.headers, retry_after)
                            daily_headers = (
                                response.headers.get("x-ratelimit-remaining-requests") == "0"
                                and response.headers.get("x-ratelimit-limit-requests") is not None
                            )
                            if _is_daily_limit(message) or daily_headers:
                                raise RateLimitExhausted(f"Groq daily quota exhausted: {message}", reset)
                            if retry_after is not None and retry_after > self.settings.retry_after_threshold_seconds:
                                raise RateLimitExhausted(
                                    f"Groq rate limit requires waiting {retry_after:g} seconds, above the configured "
                                    f"{self.settings.retry_after_threshold_seconds:g}-second retry threshold.",
                                    reset,
                                )
                            if attempt >= self.settings.max_retries:
                                raise RateLimitExhausted(
                                    f"Groq rate limit remained after {self.settings.max_retries} retries: {message}",
                                    reset,
                                )
                            backoff = retry_after if retry_after is not None else min(2.0**attempt, 16.0)
                            retry_delay = backoff + random.uniform(0.0, self.settings.retry_jitter_seconds)
                        elif response.status_code >= 500:
                            body = await response.aread()
                            if attempt >= self.settings.max_retries or emitted_chars:
                                raise ProviderRequestError(
                                    f"Groq returned HTTP {response.status_code}: {_response_message(body)}"
                                )
                            retry_delay = min(2.0**attempt, 16.0) + random.uniform(
                                0.0, self.settings.retry_jitter_seconds
                            )
                        elif response.is_error:
                            body = await response.aread()
                            raise ProviderRequestError(
                                f"Groq returned HTTP {response.status_code}: {_response_message(body)}"
                            )
                        else:
                            async for line in response.aiter_lines():
                                if not line.startswith("data:"):
                                    continue
                                raw = line[5:].strip()
                                if raw == "[DONE]":
                                    continue
                                try:
                                    event = json.loads(raw)
                                except ValueError as exc:
                                    raise ProviderRequestError("Groq returned malformed streaming JSON.") from exc
                                usage = event.get("usage")
                                if isinstance(usage, dict):
                                    prompt_tokens = usage.get("prompt_tokens")
                                    completion_tokens = usage.get("completion_tokens")
                                    if isinstance(prompt_tokens, int):
                                        input_tokens = prompt_tokens
                                    if isinstance(completion_tokens, int):
                                        output_tokens = completion_tokens
                                for choice in event.get("choices") or []:
                                    if not isinstance(choice, dict):
                                        continue
                                    if choice.get("finish_reason"):
                                        finish_reason = str(choice["finish_reason"])
                                    delta = choice.get("delta") or {}
                                    content = delta.get("content")
                                    if isinstance(content, str) and content:
                                        output.append(content)
                                        emitted_chars += len(content)
                                        if on_delta is not None:
                                            await on_delta(content)
                            actual_total = (
                                (input_tokens + output_tokens)
                                if (input_tokens is not None and output_tokens is not None)
                                else None
                            )
                            await bucket.reconcile(estimated_tokens, actual_total)
                            return Completion(
                                text="".join(output),
                                input_tokens=input_tokens,
                                output_tokens=output_tokens,
                                rate_limit_wait_ms=rate_limit_wait_ms,
                                model=model,
                                finish_reason=finish_reason,
                                queue_wait_ms=queue_wait_ms,
                            )
                except (RateLimitExhausted, ProviderConfigurationError, RateLimitConfigurationError):
                    raise
                except httpx.HTTPError as exc:
                    if attempt >= self.settings.max_retries or emitted_chars:
                        raise ProviderRequestError(f"Groq network request failed: {type(exc).__name__}.") from exc
                    retry_delay = min(2.0**attempt, 16.0) + random.uniform(
                        0.0, self.settings.retry_jitter_seconds
                    )

            if retry_delay is not None:
                await asyncio.sleep(retry_delay)
                rate_limit_wait_ms += retry_delay * 1000

        raise ProviderRequestError("Groq request stopped without a response.")
