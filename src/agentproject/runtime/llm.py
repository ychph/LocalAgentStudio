import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
import json
from time import perf_counter
from uuid import uuid4

import httpx

from agentproject.config import Settings
from agentproject.runtime.audit import record, redact


class ModelError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


_attempts: ContextVar[list[dict] | None] = ContextVar("model_attempts", default=None)
_attempt_limit: ContextVar[int | None] = ContextVar("model_attempt_limit", default=None)


@contextmanager
def track_attempts(limit: int | None = None):
    attempts = []
    token = _attempts.set(attempts)
    budget = _attempt_limit.set(limit)
    try:
        yield attempts
    finally:
        _attempts.reset(token)
        _attempt_limit.reset(budget)


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value).astimezone(UTC) - datetime.now(UTC)).total_seconds()
        except (OverflowError, TypeError, ValueError):
            return None
    return max(0, seconds) if isfinite(seconds) else None


async def _retry(messages, settings, format_=None, *, tools=None):
    retries = settings.deepseek_max_retries if settings.provider == "deepseek" else 0
    for attempt in range(retries + 1):
        try:
            if tools is None:
                return await _complete(messages, settings, format_)
            return await _complete(messages, settings, tools=tools)
        except ModelError as exc:
            if not exc.retryable or attempt == retries or (exc.retry_after or 0) > 10:
                raise
            await asyncio.sleep(max(0.5 * 2**attempt, exc.retry_after or 0))


async def complete(messages: list[dict[str, str]], settings: Settings, *,
                   schema: dict | None = None) -> str:
    try:
        return await _formatted(messages, settings, schema)
    except OutputLimit:
        retry = output_retry_settings(settings)
        if retry is None:
            raise
        return await _formatted([*messages, {"role": "user", "content": "上次输出被截断。请简明回答，完整输出所要求的格式。"}],
                                retry, schema)


async def complete_tools(messages: list[dict], settings: Settings, tools: list[dict]) -> dict:
    try:
        return await _retry(messages, settings, tools=tools)
    except OutputLimit:
        retry = output_retry_settings(settings)
        if retry is None:
            raise
        return await _retry(messages, retry, tools=tools)


def output_retry_settings(settings: Settings) -> Settings | None:
    ceiling = {"glm": settings.glm_length_retry_tokens,
               "deepseek": settings.deepseek_length_retry_tokens}.get(settings.provider, 0)
    if settings.provider != "lm_studio" and ceiling <= settings.max_output_tokens:
        return None
    return settings.model_copy(update={
        "max_output_tokens": max(ceiling, settings.max_output_tokens),
        "glm_reasoning_effort": "low", "reasoning_effort": "none",
    })


async def _formatted(messages, settings, schema):
    if settings.provider == "deepseek" and not settings.api_key.strip():
        raise ModelError("未配置 DeepSeek API 密钥。")
    # A server may lack response_format support. The text contract must survive
    # that fallback, including for custom OpenAI-compatible providers.
    schema_messages = messages
    if schema is not None:
        contract = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        schema_messages = [*messages, {"role": "user", "content": (
            "仅返回一个符合以下 JSON Schema 的对象；枚举值大小写必须完全一致：\n" + contract
        )}]
    if schema is not None and settings.structured_output and settings.provider in {"deepseek", "glm"}:
        try:
            return await _retry(schema_messages, settings, {"type": "json_object"})
        except (EmptyModelResponse, SchemaUnsupported):
            # JSON mode can return whitespace. Retry once on the same endpoint.
            return await _retry(schema_messages, settings)
    if schema is not None and settings.provider == "lm_studio" and settings.structured_output:
        format_ = {"type": "json_schema", "json_schema": {
            "name": "agent_decision", "strict": True, "schema": schema,
        }}
        try:
            return await _retry(messages, settings, format_)
        except SchemaUnsupported:
            pass
    return await _retry(schema_messages, settings)


class SchemaUnsupported(ModelError):
    pass


class EmptyModelResponse(ModelError):
    pass


class OutputLimit(ModelError):
    pass


async def _complete(messages: list[dict], settings: Settings,
                    format_: dict | None = None, *, tools: list[dict] | None = None) -> str | dict:
    limit = _attempt_limit.get()
    if limit is not None and len(_attempts.get() or []) >= limit:
        raise ModelError("本轮模型请求预算已用尽。")
    headers = {"Content-Type": "application/json"}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    url = settings.base_url.rstrip("/") + "/chat/completions"
    payload = {"model": settings.model, "messages": messages, "temperature": settings.temperature,
               "max_tokens": settings.max_output_tokens}
    if settings.provider == "lm_studio" and settings.model == "agent-qwen":
        payload["reasoning_effort"] = settings.reasoning_effort
    elif settings.provider == "deepseek":
        effort = settings.deepseek_reasoning_effort
        thinking = effort != "none"
        payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
        payload["max_tokens"] = min(payload["max_tokens"], 393216)
        if thinking:
            payload["reasoning_effort"] = effort
            payload.pop("temperature")
    elif settings.provider == "glm":
        payload["thinking"] = {"type": "enabled" if settings.glm_thinking else "disabled"}
        if settings.glm_thinking:
            payload["reasoning_effort"] = settings.glm_reasoning_effort
    if format_ is not None:
        payload["response_format"] = format_
    if tools is not None:
        payload.update(tools=tools, tool_choice="auto")
    from agentproject.runtime.context_window import active, measure
    from agentproject.runtime.job_budget import reserve
    reserve(payload,settings)
    measure(payload, settings)
    call_id = str(uuid4())
    started = perf_counter()
    metrics = {"call_id": call_id, "status_code": None, "usage": None,
               "max_output_tokens": payload["max_tokens"]}
    record(settings, "model.request", call_id=call_id, provider=settings.provider, payload=redact(payload, ""),
           **({"reasoning_replayed_messages": sum(message.get("reasoning_content") is not None
                                                 for message in messages)}
              if settings.provider == "deepseek" else {}))
    try:
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds,
                                     trust_env=settings.provider != "lm_studio") as client:
            response = await client.post(url, headers=headers, json=payload)
            metrics["status_code"] = response.status_code
            try:
                data = response.json()
            except ValueError:
                data = response.text
            if (usage := data.get("usage") if isinstance(data, dict) else None) and isinstance(usage, dict):
                metrics["usage"] = {key: usage[key] for key in (
                    "prompt_tokens", "completion_tokens", "total_tokens",
                    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
                ) if type(usage.get(key)) is int}
                if active.get() is not None and "prompt_tokens" in metrics["usage"]:
                    active.get()["info"]["reported"] = metrics["usage"]["prompt_tokens"]
                details = usage.get("completion_tokens_details")
                if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
                    metrics["usage"]["reasoning_tokens"] = details["reasoning_tokens"]
            record(settings, "model.response", call_id=call_id, status_code=response.status_code,
                   elapsed_ms=round((perf_counter() - started) * 1000), payload=redact(data, ""))
            if format_ and response.status_code in {400, 422} and any(
                word in response.text.lower() for word in ("response_format", "json_schema", "grammar")
            ):
                raise SchemaUnsupported("模型服务不接受当前结构化输出约束。")
            response.raise_for_status()
            choice = data["choices"][0]
            if not isinstance(choice, dict):
                raise ModelError("模型返回的候选答复格式无效。")
            metrics["finish_reason"] = choice.get("finish_reason")
            if choice.get("finish_reason") == "length" and settings.provider == "deepseek":
                raise OutputLimit("DeepSeek 输出被截断；请检查 Token 上限与推理强度。")
            if choice.get("finish_reason") == "length":
                raise OutputLimit("模型输出达到 Token 上限，未取得完整答复。")
            message = choice.get("message")
            if not isinstance(message, dict):
                raise ModelError("模型返回的 message 缺失或格式无效。")
            content = message.get("content")
            if tools is not None and message.get("tool_calls"):
                keys = ("content", "tool_calls", "reasoning_content")
                return {"role": "assistant", **{key: message[key] for key in keys if key in message}}
            if not isinstance(content, str) or not content.strip():
                raise EmptyModelResponse("模型没有返回正文。")
            return {"role": "assistant", "content": content} if tools is not None else content
    except (ModelError, httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        record(settings, "model.error", call_id=call_id, error_type=type(exc).__name__,
               elapsed_ms=round((perf_counter() - started) * 1000))
        metrics["error_type"] = type(exc).__name__
        if isinstance(exc, ModelError):
            raise
        if isinstance(exc, httpx.HTTPStatusError) and settings.provider in {"deepseek", "glm"}:
            code = exc.response.status_code
            description = {401: "认证失败，请检查 API 密钥", 402: "余额不足", 403: "请求未获授权",
                           429: "触发限流，请稍后重试"}.get(code, "服务暂不可用" if code >= 500 else "请求被拒绝")
            label = "DeepSeek" if settings.provider == "deepseek" else "GLM"
            raise ModelError(f"{label} HTTP {code}：{description}。",
                             retryable=code in {408, 429, 500, 502, 503, 504},
                             retry_after=parse_retry_after(exc.response.headers.get("Retry-After"))) from exc
        if isinstance(exc, httpx.TimeoutException):
            raise ModelError(f"模型请求超时（{settings.provider}）。", retryable=True) from exc
        if isinstance(exc, httpx.ConnectError):
            raise ModelError(f"无法连接模型服务（{settings.provider}）。", retryable=True) from exc
        raise ModelError(f"模型请求失败（{settings.provider}）。") from exc
    finally:
        if (attempts := _attempts.get()) is not None:
            metrics["elapsed_ms"] = round((perf_counter() - started) * 1000)
            attempts.append(metrics)
