from __future__ import annotations

import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import DEFAULT_GEMINI_MODEL, DEFAULT_GROQ_MODEL
from .utils import estimate_tokens, json_loads


class ProviderError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def is_rate_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        marker in message
        for marker in ("429", "quota", "rate limit", "rpd", "requests per day", "requests per minute")
    )


def retry_delay(message: str, attempt: int) -> float:
    lowered = message.lower()
    match = re.search(r"retry(?:delay)?[^\d]{0,20}(\d+(?:\.\d+)?)\s*(ms|s)", lowered)
    if not match:
        match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", lowered)
    if match:
        value = float(match.group(1))
        seconds = value / 1000.0 if match.group(2) == "ms" else value
        return min(60.0, seconds + 1.0)
    return 1.5 * (attempt + 1) + random.random() * 0.4


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    estimated_tokens: int
    latency_seconds: float


@dataclass
class BudgetTracker:
    max_tokens: int
    max_latency_seconds: int
    started_at: float = 0.0
    tokens_estimated: int = 0
    calls: int = 0
    latency_seconds: float = 0.0
    stopped_early: bool = False
    stop_reason: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.started_at:
            self.started_at = time.monotonic()

    def check(self, projected_tokens: int = 0) -> None:
        with self._lock:
            elapsed = time.monotonic() - self.started_at
            if self.tokens_estimated + projected_tokens > self.max_tokens:
                self.stopped_early = True
                self.stop_reason = "token budget exhausted"
                raise BudgetExceeded(self.stop_reason)
            if elapsed > self.max_latency_seconds:
                self.stopped_early = True
                self.stop_reason = "latency budget exhausted"
                raise BudgetExceeded(self.stop_reason)

    def record(self, completion: Completion) -> None:
        with self._lock:
            self.tokens_estimated += completion.estimated_tokens
            self.calls += 1
            self.latency_seconds += completion.latency_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens_estimated": self.tokens_estimated,
            "calls": self.calls,
            "latency_seconds": round(self.latency_seconds, 2),
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
        }


class LLMProvider:
    name = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @property
    def available(self) -> bool:
        return True

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Completion:
        raise NotImplementedError


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str | None, model: str = DEFAULT_GEMINI_MODEL) -> None:
        super().__init__(model)
        self.api_key = api_key
        self._client: Any | None = None
        if api_key:
            from google.genai import Client

            self._client = Client(api_key=api_key)

    @property
    def available(self) -> bool:
        return self._client is not None

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Completion:
        if self._client is None:
            raise ProviderError("Gemini API key is missing. Add it in the sidebar or set GEMINI_API_KEY.")
        config: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system:
            config["system_instruction"] = system
        if json_mode:
            config["response_mime_type"] = "application/json"
        started = time.monotonic()
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                text = getattr(response, "text", None)
                if not text:
                    candidates = getattr(response, "candidates", None) or []
                    if candidates:
                        parts = candidates[0].content.parts or []
                        text = "".join(getattr(part, "text", "") or "" for part in parts)
                if not text:
                    raise ProviderError("Gemini returned an empty response")
                return Completion(
                    text=text,
                    provider=self.name,
                    model=self.model,
                    estimated_tokens=estimate_tokens(prompt + text),
                    latency_seconds=time.monotonic() - started,
                )
            except Exception as exc:
                last_error = exc
                message = str(exc)
                if "requests per day" in message.lower() or "rpd" in message.lower():
                    break
                otpm_match = re.search(r"output tokens per minute.*?Limit\s+(\d+)", message, re.I)
                if otpm_match:
                    limit = int(otpm_match.group(1))
                    config["max_output_tokens"] = max(
                        256, min(int(config["max_output_tokens"]) - 100, limit - 50)
                    )
                elif "reduce max_tokens" in message.lower() and config["max_output_tokens"] > 512:
                    config["max_output_tokens"] = max(256, int(config["max_output_tokens"]) // 2)
                elif "json_validate_failed" in message.lower() or "failed to validate json" in message.lower():
                    config.pop("response_mime_type", None)
                    config["max_output_tokens"] = max(int(config.get("max_output_tokens", 2048)), 4096)
                elif "empty response" in message.lower():
                    config.pop("response_mime_type", None)
                    config["max_output_tokens"] = min(
                        6000, max(int(config.get("max_output_tokens", 2048)) * 2, 4096)
                    )
                if attempt < 2:
                    time.sleep(retry_delay(message, attempt))
        raise ProviderError(f"Gemini request failed: {last_error}")


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, api_key: str | None, model: str = DEFAULT_GROQ_MODEL) -> None:
        super().__init__(model)
        self.api_key = api_key
        self._client: Any | None = None
        if api_key:
            from groq import Groq

            self._client = Groq(api_key=api_key)

    @property
    def available(self) -> bool:
        return self._client is not None

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Completion:
        if self._client is None:
            raise ProviderError("Groq API key is missing. Add it in the sidebar or set GROQ_API_KEY.")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "gpt-oss" in self.model.lower():
            kwargs["reasoning_effort"] = "low"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = self._client.chat.completions.create(**kwargs)
                text = response.choices[0].message.content or ""
                if not text:
                    raise ProviderError("Groq returned an empty response")
                return Completion(
                    text=text,
                    provider=self.name,
                    model=self.model,
                    estimated_tokens=estimate_tokens(prompt + text),
                    latency_seconds=time.monotonic() - started,
                )
            except Exception as exc:
                last_error = exc
                message = str(exc)
                if "requests per day" in message.lower() or "rpd" in message.lower():
                    break
                otpm_match = re.search(r"output tokens per minute.*?Limit\s+(\d+)", message, re.I)
                if otpm_match:
                    limit = int(otpm_match.group(1))
                    kwargs["max_tokens"] = max(256, min(kwargs["max_tokens"] - 100, limit - 50))
                elif "reduce max_tokens" in message.lower() and kwargs["max_tokens"] > 512:
                    kwargs["max_tokens"] = max(256, kwargs["max_tokens"] // 2)
                elif "json_validate_failed" in message.lower() or "failed to validate json" in message.lower():
                    kwargs.pop("response_format", None)
                    kwargs["max_tokens"] = max(int(kwargs.get("max_tokens", 2048)), 4096)
                elif "empty response" in message.lower():
                    kwargs.pop("response_format", None)
                    kwargs["max_tokens"] = min(6000, max(int(kwargs.get("max_tokens", 2048)) * 2, 4096))
                if attempt < 4:
                    time.sleep(retry_delay(message, attempt))
        raise ProviderError(f"Groq request failed: {last_error}")


class MockProvider(LLMProvider):
    def __init__(
        self,
        responder: Callable[[str], str] | str,
        name: str = "mock",
        model: str = "mock-model",
    ) -> None:
        super().__init__(model)
        self.responder = responder
        self.name = name
        self.prompts: list[str] = []

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Completion:
        self.prompts.append(prompt)
        text = self.responder(prompt) if callable(self.responder) else self.responder
        return Completion(
            text=text,
            provider=self.name,
            model=self.model,
            estimated_tokens=estimate_tokens(prompt + text),
            latency_seconds=0.0,
        )


@dataclass
class ProviderBundle:
    primary: LLMProvider
    secondary: LLMProvider
    budget: BudgetTracker

    def info(self) -> dict[str, Any]:
        return {
            "primary": {"provider": self.primary.name, "model": self.primary.model},
            "secondary": {"provider": self.secondary.name, "model": self.secondary.model},
            "roles": {
                "primary": "intake, requirements, generation, eval generation, answers, tool planning",
                "secondary": "independent judging and failure diagnosis",
            },
        }

    def json_completion(
        self,
        prompt: str,
        provider: LLMProvider | None = None,
        system: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 3000,
        label: str = "json",
    ) -> dict[str, Any]:
        target = provider or self.primary
        self.budget.check(estimate_tokens(prompt) + max_tokens)
        try:
            completion = target.complete(
                prompt=prompt,
                system=system,
                json_mode=True,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except ProviderError as exc:
            if target is self.primary and self.secondary.available and is_rate_limit_error(exc):
                target = self.secondary
                completion = target.complete(
                    prompt=prompt,
                    system=system,
                    json_mode=True,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            else:
                raise
        self.budget.record(completion)
        try:
            payload = json_loads(completion.text)
        except Exception:
            repair = (
                "The previous response was not valid JSON. Return only a valid JSON object. "
                "No prose, no code fence.\n\n" + completion.text[:3000]
            )
            self.budget.check(estimate_tokens(repair) + max_tokens)
            retry = target.complete(
                prompt=repair,
                system=system,
                json_mode=True,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            self.budget.record(retry)
            payload = json_loads(retry.text)
        if not isinstance(payload, dict):
            raise ProviderError(f"{label}: expected a JSON object")
        return payload

    def text_completion(
        self,
        prompt: str,
        provider: LLMProvider | None = None,
        system: str | None = None,
        temperature: float = 0.15,
        max_tokens: int = 1200,
    ) -> Completion:
        target = provider or self.primary
        self.budget.check(estimate_tokens(prompt) + max_tokens)
        try:
            completion = target.complete(
                prompt=prompt,
                system=system,
                json_mode=False,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except ProviderError as exc:
            if target is self.primary and self.secondary.available and is_rate_limit_error(exc):
                completion = self.secondary.complete(
                    prompt=prompt,
                    system=system,
                    json_mode=False,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            else:
                raise
        self.budget.record(completion)
        return completion


def build_bundle(
    gemini_key: str | None,
    groq_key: str | None,
    config: Any,
) -> ProviderBundle:
    gemini = GeminiProvider(gemini_key, config.gemini_model)
    # Fallback: with no Groq key, Gemini also acts as the primary (answering) model.
    primary = GroqProvider(groq_key, config.groq_model) if groq_key else gemini
    return ProviderBundle(
        primary=primary,
        secondary=gemini,
        budget=BudgetTracker(
            max_tokens=config.max_tokens,
            max_latency_seconds=config.max_latency_seconds,
        ),
    )
