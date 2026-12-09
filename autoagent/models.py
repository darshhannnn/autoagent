"""Ollama REST client wrapper and role-based model router with fallback chains."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from autoagent.config import AppConfig
from autoagent.schemas import ModelResponse, ToolCall

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class OllamaError(Exception):
    """Base error for Ollama calls."""

    def __init__(self, message: str, *, retryable: bool = True, status_code: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class OllamaConnectionError(OllamaError):
    """Raised when Ollama server is unreachable or times out."""


class ModelAuthError(OllamaError):
    """Raised on cloud model authentication/authorization failure."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message, retryable=False, status_code=status_code)


class MalformedOutputError(OllamaError):
    """Raised when a model returns unparseable JSON or tool calls."""

    def __init__(self, message: str, raw_text: str = ""):
        super().__init__(message, retryable=False)
        self.raw_text = raw_text


class DisallowedModelError(OllamaError):
    """Raised when attempting to use a model in avoid_models."""

    def __init__(self, model: str):
        super().__init__(f"Model '{model}' is disallowed by avoid_models configuration", retryable=False)


class ModelExhaustedError(OllamaError):
    """Raised when every model in a role's fallback chain failed."""

    def __init__(self, role: str, errors: list[tuple[str, str]]):
        detail = "; ".join(f"{m}: {e}" for m, e in errors)
        super().__init__(f"All models exhausted for role '{role}': {detail}", retryable=False)
        self.role = role
        self.errors = errors


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_AUTH_HINTS = (
    "unauthorized",
    "authentication",
    "forbidden",
    "sign in",
    "signin",
    "invalid api key",
    "api key",
    "not authenticated",
    "auth required",
    "login required",
    "usage credits",
    "payment required",
    "subscribe",
)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning tags produced by thinking models like qwen3."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle unclosed <think> tag if truncated
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


def _extract_balanced_json(text: str) -> str | None:
    """Find the first balanced JSON object or array substring in text."""
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        start = text.find(start_ch)
        if start == -1:
            continue
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == start_ch:
                depth += 1
            elif ch == end_ch:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def repair_json(raw: str) -> Any:
    """Best-effort JSON extraction and repair for LLM outputs."""
    if not isinstance(raw, str):
        raise MalformedOutputError("Expected string JSON output")

    text = strip_thinking(raw).strip()
    if not text:
        raise MalformedOutputError("Empty output when JSON was expected", raw_text=raw)

    # Direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try fenced code block
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            candidate_fixed = _TRAILING_COMMA_RE.sub(r"\1", candidate)
            try:
                return json.loads(candidate_fixed)
            except json.JSONDecodeError:
                text = candidate

    # Extract balanced {...} or [...]
    balanced = _extract_balanced_json(text)
    if balanced:
        for candidate in (balanced, _TRAILING_COMMA_RE.sub(r"\1", balanced)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    # Last attempt: remove trailing commas from whole text
    fixed = _TRAILING_COMMA_RE.sub(r"\1", text)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError as exc:
        raise MalformedOutputError(f"Failed to parse JSON: {exc}", raw_text=raw) from exc


def parse_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    """Parse native Ollama tool_calls, repairing JSON-encoded argument strings when needed."""
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise MalformedOutputError("tool_calls field is not a list", raw_text=str(raw_calls))

    parsed: list[ToolCall] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            raise MalformedOutputError(f"Tool call at index {idx} is not an object", raw_text=str(tc))
        func = tc.get("function") or {}
        if not isinstance(func, dict):
            raise MalformedOutputError(f"Tool call function at index {idx} is not an object", raw_text=str(tc))
        name = func.get("name")
        if not name or not isinstance(name, str):
            raise MalformedOutputError(f"Tool call at index {idx} missing function name", raw_text=str(tc))

        raw_args = func.get("arguments", {})
        if raw_args is None:
            args: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            if not raw_args.strip():
                args = {}
            else:
                repaired = repair_json(raw_args)
                if not isinstance(repaired, dict):
                    raise MalformedOutputError(
                        f"Tool call '{name}' arguments did not decode to an object",
                        raw_text=raw_args,
                    )
                args = repaired
        else:
            raise MalformedOutputError(
                f"Tool call '{name}' has unsupported arguments type: {type(raw_args).__name__}",
                raw_text=str(raw_args),
            )

        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        parsed.append(ToolCall(id=call_id, name=name, arguments=args))
    return parsed


def _is_auth_error(status_code: int | None, body_text: str) -> bool:
    if status_code in (401, 402, 403):
        return True
    lower = body_text.lower()
    return any(hint in lower for hint in _AUTH_HINTS)


class OllamaClient:
    """Thin, reliable HTTP client for Ollama's REST API."""

    def __init__(
        self,
        config: AppConfig,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.config = config
        self.base_url = config.ollama.base_url
        self._sleep = sleep_fn
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=config.ollama.connect_timeout_seconds,
                read=config.ollama.request_timeout_seconds,
                write=30.0,
                pool=30.0,
            ),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _check_allowed(self, model: str) -> None:
        if model in self.config.models.avoid_models:
            raise DisallowedModelError(model)

    def list_models(self) -> list[str]:
        try:
            resp = self._client.get("/api/tags", timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", []) if "name" in m]
        except Exception as exc:
            raise OllamaConnectionError(f"Failed to list Ollama models: {exc}") from exc

    def is_healthy(self) -> bool:
        try:
            resp = self._client.get("/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    def get_ps(self) -> list[dict[str, Any]]:
        """Query Ollama /api/ps and return loaded models with size and GPU/CPU processor split."""
        try:
            resp = self._client.get("/api/ps", timeout=3.0)
            if resp.status_code != 200:
                return []
            data = resp.json()
            out: list[dict[str, Any]] = []
            for m in data.get("models") or []:
                if not isinstance(m, dict):
                    continue
                name = str(m.get("name") or m.get("model") or "").strip()
                size = int(m.get("size") or 0)
                size_vram = int(m.get("size_vram") or 0)
                if size > 0:
                    gpu_pct = min(100, max(0, round(100.0 * size_vram / size)))
                    cpu_pct = 100 - gpu_pct
                else:
                    gpu_pct = 100 if size_vram > 0 else 0
                    cpu_pct = 100 - gpu_pct
                if cpu_pct == 0 and gpu_pct == 100:
                    proc_str = "100% GPU"
                elif gpu_pct == 0:
                    proc_str = "100% CPU"
                else:
                    proc_str = f"{cpu_pct}%/{gpu_pct}% CPU/GPU"
                out.append(
                    {
                        "model": name,
                        "size_gb": round(size / (1024**3), 2) if size else 0.0,
                        "size_vram_gb": round(size_vram / (1024**3), 2) if size_vram else 0.0,
                        "gpu_pct": gpu_pct,
                        "cpu_pct": cpu_pct,
                        "processor": proc_str,
                        **({"context_length": m["context_length"]} if m.get("context_length") else {}),
                    }
                )
            return out
        except Exception:
            return []

    def embed(self, text: str, model: str | None = None) -> list[float] | None:
        embed_model = model or self.config.ollama.embedding_model
        if not embed_model:
            return None
        try:
            resp = self._client.post(
                "/api/embeddings",
                json={"model": embed_model, "prompt": text},
                timeout=30.0,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            vec = data.get("embedding")
            if isinstance(vec, list) and vec:
                return [float(x) for x in vec]
            return None
        except Exception:
            return None

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        options: dict[str, Any] | None = None,
    ) -> ModelResponse:
        self._check_allowed(model)

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.config.ollama.keep_alive,
        }
        # Disable extended thinking on local qwen3 models to keep JSON & tool calling fast and deterministic
        if model.lower().startswith("qwen3"):
            payload["think"] = False
        if tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["format"] = response_format

        merged_options: dict[str, Any] = {}
        if options:
            merged_options.update(options)
        if temperature is not None:
            merged_options["temperature"] = temperature
        if merged_options:
            payload["options"] = merged_options

        max_retries = max(1, self.config.ollama.max_retries)
        backoff = self.config.ollama.retry_backoff_seconds
        last_exc: Exception | None = None

        for attempt in range(1, max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.post("/api/chat", json=payload)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                last_exc = OllamaConnectionError(f"Ollama request failed for {model}: {exc}")
                if attempt < max_retries:
                    delay = backoff * (2 ** (attempt - 1))
                    logger.warning(
                        "Ollama connection error on %s (attempt %d/%d): %s. Waiting %.1fs...",
                        model,
                        attempt,
                        max_retries,
                        exc,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise last_exc from exc
            except httpx.HTTPError as exc:
                last_exc = OllamaError(f"HTTP error calling {model}: {exc}")
                if attempt < max_retries:
                    self._sleep(backoff * (2 ** (attempt - 1)))
                    continue
                raise last_exc from exc

            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code != 200:
                body = resp.text[:500]
                if _is_auth_error(resp.status_code, body):
                    raise ModelAuthError(
                        f"Authentication failed for model '{model}' (HTTP {resp.status_code}): {body}",
                        status_code=resp.status_code,
                    )
                if resp.status_code == 404:
                    raise OllamaError(
                        f"Model '{model}' not found (HTTP 404): {body}",
                        retryable=False,
                        status_code=404,
                    )
                # Server error (5xx) or rate limit (429): retry with backoff
                retryable = resp.status_code >= 500 or resp.status_code == 429
                err = OllamaError(
                    f"Ollama returned HTTP {resp.status_code} for '{model}': {body}",
                    retryable=retryable,
                    status_code=resp.status_code,
                )
                if retryable and attempt < max_retries:
                    delay = backoff * (2 ** (attempt - 1))
                    logger.warning("Retryable Ollama error on %s (attempt %d/%d): %s", model, attempt, max_retries, err)
                    self._sleep(delay)
                    last_exc = err
                    continue
                raise err

            try:
                data = resp.json()
            except json.JSONDecodeError as exc:
                raise MalformedOutputError(
                    f"Ollama returned non-JSON HTTP body for '{model}': {exc}",
                    raw_text=resp.text[:500],
                ) from exc

            if "error" in data and data["error"]:
                err_msg = str(data["error"])
                if _is_auth_error(None, err_msg):
                    raise ModelAuthError(f"Auth error for '{model}': {err_msg}")
                raise OllamaError(f"Ollama error for '{model}': {err_msg}", retryable=False)

            message = data.get("message") or {}
            content = str(message.get("content") or "")
            tool_calls = parse_tool_calls(message)

            prompt_tokens = int(data.get("prompt_eval_count") or 0)
            completion_tokens = int(data.get("eval_count") or 0)
            total_tokens = prompt_tokens + completion_tokens
            # Fallback estimate if Ollama omits token counts
            if total_tokens == 0:
                total_tokens = max(1, (len(str(messages)) + len(content)) // 4)
            load_duration_ns = int(data.get("load_duration") or 0)
            load_duration_ms = round(load_duration_ns / 1_000_000.0, 2)

            return ModelResponse(
                model=model,
                content=content,
                tool_calls=tool_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=round(elapsed_ms, 2),
                load_duration_ms=load_duration_ms,
                raw=data,
            )

        assert last_exc is not None
        raise last_exc


def _slim_schema(obj: Any) -> Any:
    """Recursively strip verbose metadata keys (like 'title') from Pydantic JSON schemas."""
    if isinstance(obj, dict):
        return {k: _slim_schema(v) for k, v in obj.items() if k not in ("title", "additionalProperties")}
    if isinstance(obj, list):
        return [_slim_schema(v) for v in obj]
    return obj


def format_compact_schema(schema: type[BaseModel]) -> str:
    """Serialize a Pydantic schema compactly to minimize local-LLM prompt tokens."""
    return json.dumps(_slim_schema(schema.model_json_schema()), separators=(",", ":"))


class ModelRouter:
    """Routes requests by role across ordered fallback chains with repair, retry, circuit breaker, and audit logging."""

    def __init__(
        self,
        config: AppConfig,
        client: OllamaClient,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
        *,
        circuit_breaker_seconds: float = 1800.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.client = client
        self.audit_callback = audit_callback
        self.circuit_breaker_seconds = circuit_breaker_seconds
        self._clock = clock
        self._circuit_open_until: dict[str, float] = {}
        self._last_model: str | None = None

    def _is_circuit_open(self, model: str) -> bool:
        until = self._circuit_open_until.get(model)
        if until is None:
            return False
        if self._clock() < until:
            return True
        del self._circuit_open_until[model]
        return False

    def _trip_circuit(self, model: str, reason: str) -> None:
        if self.circuit_breaker_seconds <= 0:
            return
        if model not in self._circuit_open_until:
            self._circuit_open_until[model] = self._clock() + self.circuit_breaker_seconds
            logger.warning(
                "Circuit breaker opened for '%s' for %.0fs due to auth/billing error: %s",
                model,
                self.circuit_breaker_seconds,
                reason,
            )
            self._emit_audit(
                {
                    "event": "circuit_breaker_opened",
                    "model": model,
                    "ttl_seconds": self.circuit_breaker_seconds,
                    "reason": reason[:300],
                }
            )

    def _record_swap_fields(self, model: str, load_duration_ms: float) -> dict[str, Any]:
        prev = self._last_model
        swapped = bool(prev and prev != model)
        self._last_model = model
        return {
            "load_duration_ms": load_duration_ms,
            "model_swapped": swapped,
            **({"swapped_from": prev} if swapped else {}),
        }

    def get_chain(self, role: str, override_models: list[str] | None = None) -> list[str]:
        raw_chain = override_models if override_models is not None else self.config.models.roles.get(role, [])
        if not raw_chain:
            raise ValueError(f"No models configured for role '{role}'")
        avoid = set(self.config.models.avoid_models)
        filtered = [m for m in raw_chain if m not in avoid]
        if not filtered:
            raise DisallowedModelError(", ".join(raw_chain))
        return filtered

    def _emit_audit(self, event: dict[str, Any]) -> None:
        if self.audit_callback is not None:
            try:
                self.audit_callback(event)
            except Exception as exc:
                logger.debug("Audit callback error ignored: %s", exc)

    def chat(
        self,
        role: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        override_models: list[str] | None = None,
    ) -> ModelResponse:
        chain = self.get_chain(role, override_models=override_models)
        errors: list[tuple[str, str]] = []

        for model in chain:
            if self._is_circuit_open(model):
                errors.append((model, "skipped (circuit breaker open)"))
                continue
            attempt_messages = list(messages)
            for repair_attempt in range(2):  # Initial try + 1 repair retry on malformed tool calls
                try:
                    resp = self.client.chat(
                        model=model,
                        messages=attempt_messages,
                        tools=tools,
                        response_format=response_format,
                        temperature=temperature,
                    )
                    swap_info = self._record_swap_fields(model, resp.load_duration_ms)
                    self._emit_audit(
                        {
                            "event": "model_call",
                            "role": role,
                            "model": model,
                            "success": True,
                            "tokens": resp.total_tokens,
                            "latency_ms": resp.latency_ms,
                            **swap_info,
                            "tool_calls": [tc.model_dump() for tc in resp.tool_calls],
                            "content_preview": resp.content[:500],
                        }
                    )
                    return resp
                except MalformedOutputError as exc:
                    self._emit_audit(
                        {
                            "event": "model_call",
                            "role": role,
                            "model": model,
                            "success": False,
                            "error_type": "malformed_output",
                            "error": str(exc),
                            "attempt": repair_attempt + 1,
                        }
                    )
                    if repair_attempt == 0:
                        logger.warning("Malformed output from %s (%s), retrying once with reminder.", model, exc)
                        attempt_messages = attempt_messages + [
                            {
                                "role": "user",
                                "content": (
                                    f"Your previous tool call or JSON output was malformed ({exc}). "
                                    "Please try again and emit valid JSON arguments matching the schema."
                                ),
                            }
                        ]
                        continue
                    errors.append((model, str(exc)))
                    break
                except ModelAuthError as exc:
                    self._trip_circuit(model, str(exc))
                    self._emit_audit(
                        {
                            "event": "model_call",
                            "role": role,
                            "model": model,
                            "success": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
                    errors.append((model, str(exc)))
                    break
                except (OllamaConnectionError, OllamaError) as exc:
                    logger.warning("Model %s failed for role '%s': %s. Falling back...", model, role, exc)
                    self._emit_audit(
                        {
                            "event": "model_call",
                            "role": role,
                            "model": model,
                            "success": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
                    errors.append((model, str(exc)))
                    break

        raise ModelExhaustedError(role, errors)

    def chat_structured(
        self,
        role: str,
        messages: list[dict[str, Any]],
        schema: type[T],
        *,
        temperature: float = 0.1,
        override_models: list[str] | None = None,
    ) -> tuple[T, ModelResponse]:
        """Call a role and validate its JSON response against a Pydantic schema, with repair/retry/fallback."""
        chain = self.get_chain(role, override_models=override_models)
        errors: list[tuple[str, str]] = []
        schema_json = format_compact_schema(schema)

        base_messages = list(messages)
        if base_messages and base_messages[0].get("role") == "system":
            base_messages[0] = {
                "role": "system",
                "content": (
                    f"{base_messages[0]['content']}\n\n"
                    f"Respond ONLY with valid JSON conforming to this JSON Schema:\n{schema_json}"
                ),
            }
        else:
            base_messages.insert(
                0,
                {
                    "role": "system",
                    "content": f"Respond ONLY with valid JSON conforming to this JSON Schema:\n{schema_json}",
                },
            )

        for model in chain:
            if self._is_circuit_open(model):
                errors.append((model, "skipped (circuit breaker open)"))
                continue
            attempt_messages = list(base_messages)
            for repair_attempt in range(2):
                t0 = time.perf_counter()
                try:
                    resp = self.client.chat(
                        model=model,
                        messages=attempt_messages,
                        response_format="json",
                        temperature=temperature,
                    )
                except ModelAuthError as exc:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._trip_circuit(model, str(exc))
                    self._emit_audit(
                        {
                            "event": "model_call",
                            "role": role,
                            "model": model,
                            "success": False,
                            "schema": schema.__name__,
                            "latency_ms": elapsed_ms,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
                    errors.append((model, str(exc)))
                    break
                except (OllamaConnectionError, OllamaError) as exc:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    logger.warning("Structured call on %s failed for role '%s': %s", model, role, exc)
                    self._emit_audit(
                        {
                            "event": "model_call",
                            "role": role,
                            "model": model,
                            "success": False,
                            "schema": schema.__name__,
                            "latency_ms": elapsed_ms,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
                    errors.append((model, str(exc)))
                    break

                try:
                    parsed = repair_json(resp.content)
                    validated = schema.model_validate(parsed)
                    swap_info = self._record_swap_fields(model, resp.load_duration_ms)
                    self._emit_audit(
                        {
                            "event": "model_call",
                            "role": role,
                            "model": model,
                            "success": True,
                            "schema": schema.__name__,
                            "tokens": resp.total_tokens,
                            "latency_ms": resp.latency_ms,
                            **swap_info,
                        }
                    )
                    return validated, resp
                except (MalformedOutputError, ValidationError) as exc:
                    self._emit_audit(
                        {
                            "event": "model_call",
                            "role": role,
                            "model": model,
                            "success": False,
                            "schema": schema.__name__,
                            "error_type": "validation_error",
                            "error": str(exc),
                            "attempt": repair_attempt + 1,
                        }
                    )
                    if repair_attempt == 0:
                        logger.warning(
                            "Structured output validation failed on %s (%s). Retrying once...",
                            model,
                            exc,
                        )
                        attempt_messages = attempt_messages + [
                            {"role": "assistant", "content": resp.content},
                            {
                                "role": "user",
                                "content": (
                                    f"Your JSON response failed schema validation:\n{exc}\n\n"
                                    "Return ONLY a corrected JSON object matching the schema."
                                ),
                            },
                        ]
                        continue
                    errors.append((model, f"Validation failed: {exc}"))
                    break

        raise ModelExhaustedError(role, errors)
