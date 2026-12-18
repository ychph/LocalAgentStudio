"""Resolve UI model choices from server settings and probe configured endpoints."""
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr

from agentproject.config import Settings


def default_model(settings: Settings) -> str:
    provider = settings.active_model or settings.provider
    if provider == "lm_studio":
        return "lm_studio"
    if provider == "glm" and settings.active_model == "glm":
        return "glm-5.3-flash"
    if provider == "deepseek" and settings.deepseek_model in {"deepseek-flash", "deepseek-v4-pro"}:
        return settings.deepseek_model
    return "configured"


def resolve(settings: Settings, model_id: str) -> Settings:
    if settings.platform_guest and model_id != "lm_studio":
        raise KeyError(model_id)
    if model_id == "lm_studio":
        return settings.for_model("lm_studio")
    if model_id == "glm-5.3-flash":
        return settings.for_model("glm")
    if model_id in {"deepseek-flash", "deepseek-v4-pro"}:
        if settings.provider == "deepseek" and settings.active_model is None and not settings.deepseek_api_key and settings.api_key:
            settings = settings.model_copy(update={"deepseek_api_key": SecretStr(settings.api_key)})
        return settings.model_copy(update={"deepseek_model": model_id}).for_model("deepseek")
    if model_id == "configured" and default_model(settings) == "configured":
        return settings.for_model()
    raise KeyError(model_id)


def model_list(settings: Settings) -> list[dict]:
    models = [("lm_studio", f"本地 · {settings.model}"), ("deepseek-flash", "DeepSeek Flash"),
              ("deepseek-v4-pro", "DeepSeek Pro"), ("glm-5.3-flash", settings.glm_model)]
    if default_model(settings) == "configured":
        models.append(("configured", f"自定义 · {settings.model}"))
    result = []
    for key, label in models:
        if settings.platform_guest and key != 'lm_studio':
            continue
        try:
            config = resolve(settings, key)
            result.append({"id": key, "label": label, "model": config.model, "provider": config.provider,
                           "configured": True, "vision_enabled": config.model_vision_enabled, "includes_saved_context":
                           config.includes_saved_context(),
                           "thinking": config.deepseek_reasoning_effort if config.provider == "deepseek" else None})
        except ValueError as exc:
            result.append({"id": key, "label": label, "configured": False, "detail": str(exc)})
    return result


async def probe(settings: Settings) -> dict:
    headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
    try:
        async with httpx.AsyncClient(timeout=4, trust_env=settings.provider != "lm_studio") as client:
            response = await client.get(settings.base_url.rstrip("/") + "/models", headers=headers)
            if response.status_code in (401, 403):
                return {"state": "error", "detail": "模型服务拒绝认证，请检查密钥。"}
            response.raise_for_status()
            models = response.json()["data"]
            if not any(isinstance(row, dict) and row.get("id") == settings.model for row in models):
                return {"state": "error", "detail": f"模型列表没有 {settings.model}。请检查配置或加载模型。"}
            if settings.provider == "lm_studio":
                # The compatible listing can include downloaded but unloaded weights.
                endpoint = urlsplit(settings.base_url)
                native = await client.get(f"{endpoint.scheme}://{endpoint.netloc}/api/v1/models", headers=headers)
                if native.is_success:
                    installed = native.json().get("models")
                    if isinstance(installed, list):
                        active = any(isinstance(row, dict) and row.get("type") == "llm" and any(
                            isinstance(instance, dict) and instance.get("id") == settings.model
                            for instance in row.get("loaded_instances", [])
                        ) for row in installed)
                        if not active:
                            return {"state": "error", "detail": f"{settings.model} 尚未加载。请运行 start-qwen.cmd。"}
                        return {"state": "ready", "detail": "本地接口可访问，模型已加载。"}
        return {"state": "ready", "detail": "接口可访问，模型已列出。"}
    except httpx.HTTPStatusError as exc:
        return {"state": "error", "detail": f"模型接口返回 HTTP {exc.response.status_code}。"}
    except httpx.HTTPError:
        return {"state": "error", "detail": "无法连接模型端点或请求超时。"}
    except (TypeError, KeyError, ValueError):
        return {"state": "error", "detail": "模型接口返回格式不正确。"}


def result_view(result: dict) -> dict:
    """Keep execution evidence without exposing model prompts or raw decision JSON."""
    return {**result, "trace": [
        {k: entry[k] for k in ("stage", "model", "provider", "error", "attempts", "check") if k in entry}
        for entry in result.get("trace", []) if entry.get("kind") == "model"
    ]}
