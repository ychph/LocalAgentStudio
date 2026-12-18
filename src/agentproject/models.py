from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentproject.config import LoopVersion
from agentproject.memory.classification import TASK_ID
from agentproject.memory.rule_memory import RuleMemoryRequest
from agentproject.permissions import PermissionMode


class AcceptanceCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1, max_length=100)
    program: str = Field(min_length=1, max_length=120)
    args: list[Annotated[str, Field(max_length=300)]] = Field(max_length=12)


class ChatRequest(BaseModel):
    agent_chain: list[str] = Field(default_factory=list, max_length=3)
    max_calls: int = Field(default=500, ge=1, le=10000)
    max_cloud_calls: int = Field(default=0, ge=0, le=10000)
    token_budget: int = Field(default=10000000, ge=1, le=1000000000)
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=12000)
    memory_scope: str = Field(default="user:universal", min_length=1, max_length=80)
    model_id: str | None = Field(default=None, max_length=80)
    retry_message_id: str | None = Field(default=None, max_length=80)
    workdir: str | None = Field(default=None, min_length=1, max_length=1024)
    permission_mode: PermissionMode = "restricted"
    attachment_ids: list[str] = Field(default_factory=list, max_length=10)
    skill_names: list[str] = Field(default_factory=list, max_length=5)
    require_project_verification: bool = False
    loop_version: LoopVersion | None = None
    agent_mode: Literal["general", "paper_review"] | None = None
    paper_action: Literal["auto", "continue", "scope", "restart", "recheck", "incremental"] = "auto"
    compact_context: bool = False
    paper_deep: bool = False
    paper_unit: int | None = Field(default=None, ge=1)
    paper_web_query: str = Field(default="", max_length=300)
    classification_task: str | None = Field(default=None, pattern=TASK_ID)
    rule_memory: RuleMemoryRequest | None = None
    acceptance_checks: list[AcceptanceCheck] = Field(default_factory=list, max_length=8)


class PermissionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: PermissionMode
    workdir: str | None = Field(default=None, min_length=1, max_length=1024)


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=100)
    model_id: str | None = Field(default=None, max_length=80)
    archived: bool | None = None


class PythonAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,47}\.py$")
    source: str = Field(min_length=1, max_length=6000)


class MemoryCreate(BaseModel):
    kind: str = Field(default="fact", max_length=40)
    content: str = Field(min_length=1, max_length=4000)
    source_message_id: str | None = None
    scope: str = Field(default="user:universal", min_length=1, max_length=80)
    aliases: list[str] = Field(default_factory=list, max_length=12)
