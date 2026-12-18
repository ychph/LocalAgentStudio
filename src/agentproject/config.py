from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LoopVersion = Literal["v1", "v2", "v2.1", "v3", "v4"]
ModelProfile = Literal["lm_studio", "deepseek", "glm"]


class Settings(BaseSettings):
    platform_guest: bool = False
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore",
                                      populate_by_name=True)

    provider: str = "lm_studio"
    base_url: str = "http://localhost:1234/v1"
    model: str = "local-model"
    api_key: str = ""
    active_model: ModelProfile | None = None
    model_vision_enabled: bool = False
    glm_api_key: SecretStr = SecretStr("")
    glm_model: str = Field(default="glm-5.3-flash", min_length=1)
    glm_include_context: bool = False
    glm_thinking: bool = True
    glm_reasoning_effort: Literal["low", "high", "max"] = "low"
    glm_max_output_tokens: int = Field(default=3072, ge=1, le=8192)
    glm_length_retry_tokens: int = Field(default=6144, ge=0, le=8192)
    deepseek_model: str = Field(default="deepseek-flash", min_length=1)
    deepseek_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("AGENT_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"),
    )
    deepseek_include_context: bool = False
    deepseek_reasoning_effort: Literal["none", "low", "high", "max"] = "none"
    deepseek_max_retries: int = Field(default=1, ge=0, le=3)
    deepseek_length_retry_tokens: int = Field(default=8192, ge=0, le=393216)
    lm_studio_model_key: str = "qwen3.5-4b"
    lm_studio_context_length: int = Field(default=4096, ge=512)
    lm_studio_gpu: str = ""
    lm_studio_parallel: int = Field(default=1, ge=1, le=16)
    lm_studio_embedding_key: str = "text-embedding-nomic-embed-text-v1.5"
    database_path: Path = Path(".data/agent.sqlite3")
    skills_dir: Path | None = None
    mcp_enabled: bool = True
    mcp_timeout_seconds: float = Field(default=30, gt=0, le=120)
    mcp_max_tools: int = Field(default=24, ge=1, le=64)
    request_timeout_seconds: float = Field(default=90, gt=0)
    context_windows: dict[str, int] = Field(default_factory=dict)
    history_messages: int = Field(default=20, ge=1)
    memory_results: int = Field(default=5, ge=1)
    archive_after_days: int = Field(default=0, ge=0)
    max_output_tokens: int = Field(default=1536, ge=1)
    structured_output: bool = True
    temperature: float = Field(default=0.2, ge=0, le=1)
    reasoning_effort: Literal["none", "low"] = "none"
    planner_reasoning_effort: Literal["none", "low"] = "none"
    tool_protocol: Literal["auto", "native", "structured"] = "auto"
    loop_max_model_calls: int = Field(default=16, ge=0)
    loop_max_tool_calls: int = Field(default=20, ge=0)
    loop_max_stalled_operations: int = Field(default=8, ge=1)
    loop_progress_hint_after: int = Field(default=3, ge=1)
    loop_version: LoopVersion = "v2"
    classification_profiles_dir: Path | None = None
    loop_context_chars: int = Field(default=12000, ge=2000, le=200000)
    cloud_context_chars: int = Field(default=64000, ge=2000, le=200000)
    prompt_compression_enabled: bool = False
    prompt_compression_model_dir: Path = Path(".data/models/llmlingua-2-mbert")
    prompt_compression_rate: float = Field(default=0.65, gt=0, lt=1)
    loop_timeout_seconds: float = Field(default=240, ge=0, le=1200)
    workspace_roots: list[Path] = Field(default_factory=list)
    permission_max_mode: Literal["restricted", "workspace", "full-access"] = "restricted"
    permission_admin_token: SecretStr = SecretStr("")
    permission_local_web: bool = False
    workspace_docker_executable: Path | None = None
    workspace_container_image: str = ""
    workspace_windows_python: Path | None = None
    log_enabled: bool = False
    log_dir: Path = Path("log")
    web_search_provider: Literal["auto", "tavily", "bing"] = "auto"
    tavily_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("AGENT_TAVILY_API_KEY", "TAVILY_API_KEY"),
    )
    tavily_search_depth: Literal["basic", "advanced"] = "basic"
    tavily_topic: Literal["general", "news", "finance"] = "general"
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_timeout_seconds: float = Field(default=10, gt=0, le=30)
    memory_backend: Literal["sqlite", "mem0"] = "sqlite"
    memory_auto_capture: bool = True
    memory_auto_capture_remote: bool = False
    memory_project_scope: str = "project:v13"
    memory_llm_url: str = "http://127.0.0.1:1234/v1"
    memory_llm_model: str = "agent-qwen"
    memory_llm_key: SecretStr = SecretStr("")
    memory_embedding_url: str = "http://127.0.0.1:1234/v1"
    memory_embedding_model: str = "agent-embed"
    memory_embedding_key: SecretStr = SecretStr("")
    memory_embedding_dimensions: int = Field(default=768, ge=1, le=8192)
    memory_score_threshold: float = Field(default=0.55, ge=0, le=1)
    memory_experience_max_days: int = Field(default=180, ge=0)
    memory_dream_enabled: bool = False
    memory_dream_model_id: str | None = Field(default=None, max_length=80)
    memory_dream_interval_hours: float = Field(default=12.0, ge=0)
    memory_dream_min_new_messages: int = Field(default=6, ge=0)
    memory_dream_min_raw_notes: int = Field(default=4, ge=0)
    memory_dream_digest_chars: int = Field(default=900, ge=200, le=4000)

    def loop_graph_config(self) -> dict[str, int]:
        # Without a model request cap, the agent deadline governs the loop.
        return {"recursion_limit": (2 * self.loop_max_model_calls + 10
                                    if self.loop_max_model_calls else 2**31 - 1)}

    def includes_saved_context(self) -> bool:
        return {"deepseek": self.deepseek_include_context,
                "glm": self.glm_include_context}.get(self.provider, True)

    def effective_context_chars(self) -> int:
        if (self.provider in {"deepseek", "glm"}
                and "loop_context_chars" not in self.model_fields_set):
            return max(self.loop_context_chars, self.cloud_context_chars)
        return self.loop_context_chars

    def for_model(self, profile: ModelProfile | None = None) -> "Settings":
        """Resolve one profile from the application settings; the client consumes the result."""
        selected = profile or self.active_model
        if selected is None:
            return self  # Existing AGENT_PROVIDER / AGENT_BASE_URL configurations still work.
        if selected == "lm_studio":
            endpoint = urlsplit(self.base_url)
            if endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise ValueError("LM Studio 配置要求 AGENT_BASE_URL 指向本机 API。")
            return self.model_copy(update={"provider": "lm_studio"})
        if selected == "glm":
            key = self.glm_api_key.get_secret_value().strip()
            if not key:
                raise ValueError("请设置 AGENT_GLM_API_KEY。")
            return self.model_copy(update={"provider": "glm", "model": self.glm_model,
                                           "base_url": "https://open.bigmodel.cn/api/paas/v4", "api_key": key,
                                           "max_output_tokens": self.glm_max_output_tokens,
                                           "loop_context_chars": max(self.loop_context_chars, self.cloud_context_chars)})
        key = self.deepseek_api_key.get_secret_value().strip()
        if not key:
            raise ValueError("选择 DeepSeek 后，请设置 AGENT_DEEPSEEK_API_KEY 或 DEEPSEEK_API_KEY。")
        return self.model_copy(update={
            "provider": "deepseek", "base_url": "https://api.deepseek.com",
            "model": self.deepseek_model, "api_key": key,
            "loop_context_chars": max(self.loop_context_chars, self.cloud_context_chars),
        })


@lru_cache
def get_settings() -> Settings:
    return Settings()
