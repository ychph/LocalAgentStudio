"""Agent selection and immutable, local request checkpoints."""
import json
from dataclasses import dataclass

from fastapi import HTTPException

from agentproject.models import ChatRequest
from agentproject.runtime.agent_loop import agent
from agentproject.runtime.paper_review import paper_agent


@dataclass(frozen=True)
class AgentSpec:
    graph: object
    shared_context: bool
    tool_group: str


AGENTS = {
    "general": AgentSpec(agent, True, "workbench"),
    "paper_review": AgentSpec(paper_agent, False, "paper"),
}


def restore(db, req: ChatRequest, conversation_id: str) -> tuple[ChatRequest, str | None]:
    if not req.retry_message_id:
        return req, None
    row = db.execute("""SELECT t.* FROM task_snapshots t JOIN messages m ON m.id=t.request_id
        WHERE request_id=? AND m.conversation_id=?""", (req.retry_message_id, conversation_id)).fetchone()
    if not row:
        return req, None
    saved = ChatRequest.model_validate_json(row["payload"])
    if req.agent_mode and req.agent_mode != row["mode"]:
        raise HTTPException(422, "重试必须使用原 Agent 模式。")
    if (saved.permission_mode, saved.workdir) != (req.permission_mode, req.workdir):
        raise HTTPException(409, "请重新授权原任务的目录和权限后重试。")
    for field in ("classification_task", "rule_memory"):
        if getattr(req, field) and getattr(req, field) != getattr(saved, field):
            raise HTTPException(422, "重试不能更换任务。")
    return saved.model_copy(update={"model_id": req.model_id, "retry_message_id": req.retry_message_id,
                                    "conversation_id": conversation_id}), row["parent_run"]


def checkpoint(db, req, request_id, mode, version, model_id, parent):
    payload = req.model_dump(mode="json", exclude={"message"})
    payload.update(agent_mode=mode, loop_version=version, model_id=model_id, message="retry")
    db.execute("INSERT INTO task_snapshots VALUES(?,?,?,?)",
               (request_id, mode, json.dumps(payload, ensure_ascii=False), parent))
