"""Local-only Ollama structured-generation adapter."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from ai_engine.rag.prompt_templates import response_schema


class GenerationUnavailable(RuntimeError):
    """The configured local provider could not return a response."""


class GenerationOutputError(ValueError):
    """A response was returned but is not parseable structured JSON."""

    def __init__(self, code: str, *, diagnostics: dict | None = None):
        self.code = code
        self.diagnostics = diagnostics or {}
        super().__init__(code)


class _StructuredOutputUnsupported(Exception):
    pass


@dataclass(frozen=True)
class GenerationResult:
    provider: str
    model: str
    response: dict
    duration_ms: float
    model_load_ms: float | None = None
    prompt_eval_ms: float | None = None
    generation_ms: float | None = None
    provider_total_ms: float | None = None


class OllamaGenerator:
    provider = "ollama-local"
    DEFAULT_TIMEOUT_SECONDS = 300.0
    MAX_TIMEOUT_SECONDS = 600.0
    DEFAULT_MAX_OUTPUT_TOKENS = 512

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("ACSS_RAG_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("RAG Ollama endpoint must be local")
        self.model = os.getenv("ACSS_RAG_OLLAMA_MODEL", "") if model is None else model
        self.model_digest = os.getenv("ACSS_RAG_OLLAMA_DIGEST") or None
        if timeout_seconds is None:
            raw_timeout = os.getenv("ACSS_RAG_GENERATION_TIMEOUT_SECONDS", str(self.DEFAULT_TIMEOUT_SECONDS))
            try:
                timeout_seconds = float(raw_timeout)
            except ValueError:
                raise ValueError("RAG generation timeout must be numeric") from None
        if not math.isfinite(timeout_seconds) or not 1.0 <= timeout_seconds <= self.MAX_TIMEOUT_SECONDS:
            raise ValueError("RAG generation timeout is outside the supported range")
        self.timeout_seconds = timeout_seconds
        if max_output_tokens is None:
            raw_tokens = os.getenv("ACSS_RAG_MAX_OUTPUT_TOKENS", str(self.DEFAULT_MAX_OUTPUT_TOKENS))
            try:
                max_output_tokens = int(raw_tokens)
            except ValueError:
                raise ValueError("RAG maximum output tokens must be an integer") from None
        if not 1 <= max_output_tokens <= 1024:
            raise ValueError("RAG maximum output tokens is outside the supported range")
        self.max_output_tokens = max_output_tokens

    def generate(
        self,
        prompt: str,
        *,
        allowed_source_ids: list[str],
        allowed_quotes: dict[str, list[str]] | None = None,
        language: str | None,
        timeout_seconds: float | None = None,
    ) -> GenerationResult:
        if not self.model:
            raise GenerationUnavailable("No local Ollama model is configured")
        request_timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        if not math.isfinite(request_timeout) or not 1.0 <= request_timeout <= self.MAX_TIMEOUT_SECONDS:
            raise GenerationUnavailable("Local generation deadline expired")
        started = time.perf_counter()
        deadline = started + request_timeout
        self._resolve_model_digest(timeout_seconds=request_timeout)
        format_schema = response_schema(allowed_source_ids, language, allowed_quotes)
        try:
            result, timing = self._generate_once(prompt, format_schema, deadline=deadline, json_only=False)
        except _StructuredOutputUnsupported:
            # Ollama versions before JSON Schema support still support format="json".
            # Send the same schema as a prompt contract; server-side validation remains authoritative.
            fallback_prompt = (
                f"{prompt}\n\nReturn only JSON conforming to this exact schema. "
                "Use only source_id and quote values allowed by the schema; do not include markdown fences:\n"
                f"{json.dumps(format_schema, ensure_ascii=False)}"
            )
            try:
                result, timing = self._generate_once(fallback_prompt, format_schema, deadline=deadline, json_only=True)
            except _StructuredOutputUnsupported:
                raise GenerationUnavailable("Local Ollama JSON output mode is unsupported") from None
        except (URLError, TimeoutError, OSError):
            raise GenerationUnavailable("Local Ollama generation is unavailable") from None
        if not isinstance(result, dict):
            raise GenerationOutputError("RESPONSE_NOT_OBJECT")
        elapsed = (time.perf_counter() - started) * 1000.0
        return GenerationResult(self.provider, self.model, result, elapsed, **timing)

    def _generate_once(self, prompt: str, schema: dict, *, deadline: float, json_only: bool) -> tuple[dict, dict[str, float | None]]:
        remaining = deadline - time.perf_counter()
        if remaining < 1.0:
            raise GenerationUnavailable("Local generation deadline expired")
        body = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json" if json_only else schema,
            "options": {"temperature": 0.0, "num_predict": self.max_output_tokens},
        }).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/generate", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urlopen(request, timeout=remaining) as response:
                payload = json.loads(response.read(2_000_000))
        except HTTPError as exc:
            if exc.code in {400, 404, 422} and not json_only:
                raise _StructuredOutputUnsupported from None
            if exc.code in {400, 404, 422}:
                raise _StructuredOutputUnsupported from None
            raise GenerationUnavailable("Local Ollama generation is unavailable") from None
        except (URLError, TimeoutError, OSError):
            raise GenerationUnavailable("Local Ollama generation is unavailable") from None
        except (ValueError, TypeError):
            raise GenerationOutputError("INVALID_PROVIDER_ENVELOPE") from None
        raw = payload.get("response") if isinstance(payload, dict) else None
        try:
            result = raw if isinstance(raw, dict) else json.loads(raw)
        except (ValueError, TypeError):
            done_reason = payload.get("done_reason") if isinstance(payload, dict) else None
            eval_count = payload.get("eval_count") if isinstance(payload, dict) else None
            diagnostics = {
                "done_reason": done_reason if done_reason in {"stop", "length"} else "other",
                "response_chars": len(raw) if isinstance(raw, str) else 0,
                "eval_count": eval_count if isinstance(eval_count, int) and not isinstance(eval_count, bool) else None,
            }
            code = "OUTPUT_TRUNCATED" if done_reason == "length" else "INVALID_JSON"
            raise GenerationOutputError(code, diagnostics=diagnostics) from None
        def milliseconds(key: str) -> float | None:
            value = payload.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                return float(value) / 1_000_000.0
            return None
        timing = {
            "model_load_ms": milliseconds("load_duration"),
            "prompt_eval_ms": milliseconds("prompt_eval_duration"),
            "generation_ms": milliseconds("eval_duration"),
            "provider_total_ms": milliseconds("total_duration"),
        }
        return result, timing

    def _resolve_model_digest(self, *, timeout_seconds: float) -> None:
        if self.model_digest is not None:
            return
        request = Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urlopen(request, timeout=min(timeout_seconds, 5.0)) as response:
                payload = json.loads(response.read(1_000_000))
        except (URLError, TimeoutError, OSError, ValueError):
            raise GenerationUnavailable("Local Ollama model inventory is unavailable") from None
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            raise GenerationUnavailable("Local Ollama model inventory is invalid")
        model = next((item for item in models if isinstance(item, dict) and item.get("name") == self.model), None)
        digest = model.get("digest") if model is not None else None
        if not isinstance(digest, str) or not digest:
            raise GenerationUnavailable("The configured Ollama model is not installed locally")
        self.model_digest = digest
