import asyncio
import json
import mimetypes
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agentproject import mcp_bridge, skills
from agentproject.config import get_settings
from agentproject import platform_core
from agentproject.memory.classification import load_index
from agentproject.memory.dream import list_dreams, resolve_dream_model, rollback_dream, run_dream
from agentproject.memory.lifecycle import archive_expired, change_status, now, search_records
from agentproject.memory.long_term import enqueue, worker
from agentproject.memory.rule_memory import (
    ObservationChange, RuleMemoryRequest, StaleObservation, initialize_rule_memory,
)
from agentproject.models import ChatRequest, ConversationUpdate, MemoryCreate, PermissionRequest
from agentproject.permissions import LEVEL, Permission, equal_token, permissions, workspace_commands_configured
from agentproject.runtime.audit import audit_scope, record
from agentproject.runtime.build import build_id
from agentproject.runtime import context_window
from agentproject.runtime.background import Scheduler
from agentproject.runtime.llm import ModelError, complete
from agentproject.runtime.log_schedule import refresh_logs
from agentproject.runtime.dispatch import AGENTS, checkpoint, restore
from time import perf_counter
from agentproject.runtime.workbench import default_model, model_list, probe, resolve, result_view
from agentproject.storage.db import connect, initialize, invalidate_digests
from agentproject.tools import attachments as attachment_store


_active_chats = 0


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    initialize(settings.database_path)
    initialize_rule_memory(settings.database_path)
    app.state.scheduler = Scheduler(settings)
    tasks = [asyncio.create_task(app.state.scheduler.serve())]
    platform_core.boot(app,settings,tasks)
    if settings.memory_backend == "mem0" or settings.memory_dream_enabled:
        tasks.append(asyncio.create_task(worker(settings, active_tasks=lambda: _active_chats)))
    if settings.log_enabled:
        tasks.append(asyncio.create_task(refresh_logs(settings.log_dir)))
    try:
        yield
    finally:
        permissions.revoke_all()
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task
        app.state.scheduler = None


# Windows registry MIME entries may classify SVG as image/svg, which browsers reject.
mimetypes.add_type("image/svg+xml", ".svg")
app = FastAPI(title="Memory-Augmented Agent", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=Path(__file__).with_name("static")), name="assets")
_BOOT_BUILD = build_id()
app.include_router(platform_core.router)


def scoped():
    ctx = platform_core.current.get()
    return ctx[0] if ctx else get_settings()


@app.middleware("http")
async def project_scope(request, call_next):
    return await platform_core.guard(request, call_next, get_settings())


def scheduler():
    return app.state.spaces[scoped().database_path]



@app.get("/api/build")
def running_build():
    return {"version": "V14.2", "build": _BOOT_BUILD}


def selected_model(settings, model_id=None):
    try:
        return resolve(settings, model_id) if model_id else settings.for_model()
    except KeyError:
        raise HTTPException(400, "未知模型，请从模型列表中选择。")
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc


def local_permission_browser(request: Request, *, confirm: bool = False) -> bool:
    loopback = {"127.0.0.1", "::1", "localhost"}
    headers = request.headers
    if (not request.client or request.client.host not in loopback or request.url.hostname not in loopback
            or headers.get("sec-fetch-site") != "same-origin"
            or any(key == "forwarded" or key.startswith("x-forwarded-") for key in headers)):
        return False
    return not confirm or (headers.get("x-agent-permission-local") == "confirm"
                           and headers.get("origin") == f"{request.url.scheme}://{request.url.netloc}")


@app.get("/api/models")
def models(request: Request, response: Response):
    settings = scoped()
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Sec-Fetch-Site"
    local_web = settings.permission_local_web and local_permission_browser(request)
    return {"default": default_model(settings), "models": model_list(settings),
            "memory_backend": settings.memory_backend,
            "permission": {"modes": [mode for mode in LEVEL if mode == "restricted" or (
                (local_web or settings.permission_admin_token.get_secret_value())
                and LEVEL[mode] <= LEVEL[settings.permission_max_mode])],
                "local_confirmation": local_web,
                "local_confirmation_unavailable": settings.permission_local_web and not local_web,
                "workspace_default": str(settings.workspace_roots[0]) if local_web and settings.workspace_roots else None,
                "workspace_commands_configured": workspace_commands_configured(settings)}}


@app.get("/api/models/{model_id}/status")
async def model_status(model_id: str):
    return await probe(selected_model(scoped(), model_id))


@app.get("/api/status")
def status():
    s = selected_model(scoped())
    return {"provider": s.provider, "base_url": s.base_url, "model": s.model,
            "api_key_configured": bool(s.api_key), "memory_backend": s.memory_backend,
            "includes_saved_context": s.includes_saved_context(),
            "deepseek_reasoning_effort": s.deepseek_reasoning_effort if s.provider == "deepseek" else None}


@app.get("/api/conversations")
def conversations(archived: bool = False):
    with connect(scoped().database_path) as db:
        return [dict(r) for r in db.execute(
            """SELECT c.id,c.title,c.created_at,w.model_id FROM conversations c
                LEFT JOIN workbench_conversations w ON w.conversation_id=c.id
                WHERE coalesce(w.archived,0)=? ORDER BY c.created_at DESC""", (archived,))]


@app.patch("/api/conversations/{conversation_id}")
def update_conversation(conversation_id: str, edit: ConversationUpdate):
    settings = scoped()
    if edit.model_id is not None:
        selected_model(settings, edit.model_id)
    with connect(settings.database_path) as db:
        if not db.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone():
            raise HTTPException(404, "会话不存在。")
        if edit.title is not None:
            if not edit.title.strip():
                raise HTTPException(422, "会话名称不能为空。")
            db.execute("UPDATE conversations SET title=? WHERE id=?", (edit.title.strip(), conversation_id))
        db.execute("INSERT OR IGNORE INTO workbench_conversations(conversation_id) VALUES(?)", (conversation_id,))
        if edit.model_id is not None:
            db.execute("UPDATE workbench_conversations SET model_id=? WHERE conversation_id=?",
                       (edit.model_id, conversation_id))
        if edit.archived is not None:
            db.execute("UPDATE workbench_conversations SET archived=? WHERE conversation_id=?",
                       (edit.archived, conversation_id))
    if edit.archived:
        permissions.revoke(conversation_id)
        record(settings, "permission.grant", conversation_id=conversation_id,
               status="revoked", permission_mode="restricted", reason="archived")
    return {"id": conversation_id}


@app.put("/api/conversations/{conversation_id}/permission")
def change_permission(conversation_id: str, req: PermissionRequest, response: Response, request: Request,
                      x_agent_permission_admin: str = Header(default="")):
    settings = scoped()
    with connect(settings.database_path) as db:
        existing = db.execute("""SELECT coalesce(w.archived,0) AS archived
            FROM conversations c LEFT JOIN workbench_conversations w ON w.conversation_id=c.id
            WHERE c.id=?""", (conversation_id,)).fetchone()
    if not existing:
        raise HTTPException(404, "会话不存在。")
    if existing["archived"] and req.mode != "restricted":
        raise HTTPException(409, "请先恢复归档会话。")
    response.headers["Cache-Control"] = "no-store"
    return issue_permission(settings, conversation_id, req, x_agent_permission_admin, request)


def issue_permission(settings, conversation_id, req, admin, request: Request):
    confirmed = local_permission_browser(request, confirm=True)
    try:
        grant = permissions.change(settings, conversation_id, req.mode, req.workdir, admin,
                                   local_web_confirmed=confirmed)
    except (OSError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, PermissionError) else "授权目录不可用。"
        record(settings, "permission.grant", conversation_id=conversation_id, status="denied",
               permission_requested=req.mode, workdir=req.workdir, reason=reason)
        raise HTTPException(403, reason) from exc
    record(settings, "permission.grant", conversation_id=conversation_id, status="ok",
           permission_requested=req.mode, permission_mode=grant.mode,
           authorization_source="local-web" if settings.permission_local_web and confirmed else "admin",
           workdir=str(grant.root) if grant.root else None)
    return {"conversation_id": conversation_id, "requested": req.mode, "effective": grant.mode,
            "permission_token": grant.token or None, "workdir": str(grant.root) if grant.root else None}


@app.post("/api/conversations/permission", status_code=201)
def create_authorized_conversation(req: PermissionRequest, response: Response, request: Request,
                                   x_agent_permission_admin: str = Header(default="")):
    if req.mode == "restricted":
        raise HTTPException(422, "受限模式可直接开始聊天。")
    settings = scoped()
    conversation_id = str(uuid4())
    result = issue_permission(settings, conversation_id, req, x_agent_permission_admin, request)
    try:
        with connect(settings.database_path) as db:
            db.execute("INSERT INTO conversations VALUES(?,?,?)", (conversation_id, "新对话", now()))
    except Exception:
        permissions.revoke(conversation_id)
        raise
    response.headers["Cache-Control"] = "no-store"
    return result


@app.delete("/api/conversations/{conversation_id}/permission")
def revoke_permission(conversation_id: str, x_agent_permission_token: str = Header(default="")):
    settings = scoped()
    try:
        if not x_agent_permission_token:
            raise PermissionError("撤销需要当前会话的权限令牌。")
        permissions.revoke(conversation_id, x_agent_permission_token)
    except PermissionError as exc:
        record(settings, "permission.grant", conversation_id=conversation_id, status="denied", reason=str(exc))
        raise HTTPException(403, str(exc)) from exc
    record(settings, "permission.grant", conversation_id=conversation_id,
           status="revoked", permission_mode="restricted", reason="operator")
    return {"requested": "restricted", "effective": "restricted"}


@app.get("/api/conversations/{conversation_id}/messages")
def messages(conversation_id: str):
    with connect(scoped().database_path) as db:
        rows = db.execute("""SELECT m.id, m.role, m.content, m.created_at, w.details_json
            FROM messages m LEFT JOIN workbench_runs w ON w.assistant_id=m.id
            WHERE m.conversation_id=? ORDER BY m.created_at,m.rowid""", (conversation_id,))
        return [{**{k: r[k] for k in ("id", "role", "content", "created_at")},
                 **({"run": json.loads(r["details_json"])} if r["details_json"] else {})} for r in rows]


@app.post("/api/chat")
async def chat(req: ChatRequest, x_agent_permission_token: str = Header(default="")):
    return await run_chat(req, permission_token=x_agent_permission_token)


async def run_chat(req: ChatRequest, emit=None, *, permission_token="", internal_permission: Permission | None = None):
    global _active_chats
    _active_chats += 1
    try:
        manager = scheduler() if getattr(app.state,"scheduler",None) else None
        if manager and manager.settings.database_path == scoped().database_path:
            model_id = req.model_id
            if not model_id and req.conversation_id:
                with connect(manager.settings.database_path) as db:
                    saved = db.execute("SELECT model_id FROM workbench_conversations WHERE conversation_id=?",
                                       (req.conversation_id,)).fetchone()
                    model_id = saved["model_id"] if saved else None
            async with manager.slot(selected_model(manager.settings, model_id), foreground=True):
                return await _run_chat_inner(req, emit, permission_token=permission_token,
                                             internal_permission=internal_permission)
        return await _run_chat_inner(req, emit, permission_token=permission_token,
                                     internal_permission=internal_permission)
    finally:
        _active_chats = max(0, _active_chats - 1)


async def _run_chat_inner(req: ChatRequest, emit=None, *, permission_token="",
                          internal_permission: Permission | None = None):
    settings = scoped()
    if settings.platform_guest and (req.workdir or req.permission_mode!="restricted" or
            req.skill_names or req.classification_task or req.rule_memory or req.paper_web_query
            or req.require_project_verification or req.acceptance_checks):
        raise HTTPException(403,"Restricted project")
    conversation_id = req.conversation_id or str(uuid4())
    if req.memory_scope.startswith("conversation:") and req.memory_scope != f"conversation:{conversation_id}":
        raise HTTPException(400, "Memory scope does not match the active conversation")
    user_message_id = str(uuid4())
    timestamp = now()
    with connect(settings.database_path) as db:
        exists = db.execute("""SELECT w.model_id,w.archived FROM conversations c
            LEFT JOIN workbench_conversations w ON w.conversation_id=c.id WHERE c.id=?""",
                            (conversation_id,)).fetchone()
        if req.conversation_id and not exists:
            raise HTTPException(404, "会话不存在。")
        if exists and exists["archived"]:
            raise HTTPException(409, "请先恢复归档会话。")
        req, parent_run = restore(db, req, conversation_id)
        model_id = req.model_id or (exists["model_id"] if exists else None)
        s = selected_model(settings, model_id)
        if req.loop_version:
            s = s.model_copy(update={"loop_version": req.loop_version})
        try:
            permission = internal_permission or permissions.start(
                s, conversation_id, req.permission_mode, req.workdir, permission_token)
        except (OSError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, PermissionError) else "授权目录不可用。"
            record(s, "permission.task", conversation_id=conversation_id, status="denied",
                   permission_requested=req.permission_mode, workdir=req.workdir, reason=reason)
            raise HTTPException(403, reason) from exc
        if req.acceptance_checks and permission.root is None:
            raise HTTPException(422, "验收清单需要已授权的项目工作目录。")
        model_id = model_id or default_model(settings)
        query = req.message
        task = req.classification_task
        agent_mode = req.agent_mode or "general"
        paper_previous = {}
        paper_attachments = req.attachment_ids
        paper_web_query = req.paper_web_query
        rule_request = req.rule_memory
        if req.retry_message_id:
            original = db.execute("""SELECT id,content FROM messages
                WHERE conversation_id=? AND role='user' ORDER BY rowid DESC LIMIT 1""",
                                  (conversation_id,)).fetchone()
            if not original or original["id"] != req.retry_message_id:
                raise HTTPException(409, "只能重新运行本会话的最后一个用户请求。")
            user_message_id, query = original["id"], original["content"]
            previous = db.execute("""SELECT w.details_json FROM workbench_runs w
                JOIN messages m ON m.id=w.assistant_id
                WHERE w.request_id=? ORDER BY m.rowid DESC LIMIT 1""", (user_message_id,)).fetchone()
            if previous:
                previous_details = json.loads(previous["details_json"])
                old_mode = previous_details.get("agent_mode", "general")
                if req.agent_mode and req.agent_mode != old_mode:
                    raise HTTPException(422, "重试必须使用原 Agent 模式。")
                agent_mode = old_mode
                old_paper = previous_details.get("paper_review")
                if old_paper:
                    paper_attachments = [row["id"] for row in old_paper["manifest"]]
                    paper_previous = {**old_paper, "next_unit": old_paper["start_unit"],
                                      "pending_visual": old_paper["prior_pending_visual"]}
                if old_rule := previous_details.get("rule_memory"):
                    original_rule = RuleMemoryRequest(task=old_rule["task"], subject=old_rule["subject"])
                    if rule_request and rule_request != original_rule:
                        raise HTTPException(422, "重试必须使用原规则任务和作用对象。")
                    rule_request = original_rule
                    if not req.loop_version:
                        s = s.model_copy(update={"loop_version": previous_details["loop_version"]})
                old_task = previous_details.get("classification", {}).get("task")
                if old_task:
                    if task and task != old_task:
                        raise HTTPException(422, "重试必须使用原分类任务。")
                    task = old_task
                    if not req.loop_version:
                        s = s.model_copy(update={"loop_version": previous_details["loop_version"]})
        spec = AGENTS[agent_mode]
        paper_mode = spec.tool_group == "paper"
        if paper_mode:
            s = s.model_copy(update={"log_enabled": False})
            if parent_run:
                paper_attachments = []
        if paper_mode:
            if (task or rule_request or req.skill_names or req.acceptance_checks
                    or req.require_project_verification or req.permission_mode != "restricted"
                    or req.workdir or permission.mode != "restricted"):
                raise HTTPException(422, "论文审校只使用选定附件和专用工具组。")
            if urlsplit(s.base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise HTTPException(422, "论文审校请选本机模型。")
            if not paper_attachments:
                latest = db.execute("""SELECT w.assistant_id,w.details_json FROM workbench_runs w
                    JOIN messages m ON m.id=w.assistant_id
                    WHERE m.conversation_id=? AND json_type(w.details_json,'$.paper_review')='object'
                    AND (? IS NULL OR w.assistant_id=?)
                    ORDER BY m.rowid DESC LIMIT 1""", (conversation_id, parent_run, parent_run)).fetchone()
                if latest:
                    parent_run = latest["assistant_id"]
                    paper_previous = json.loads(latest["details_json"])["paper_review"]
                    paper_attachments = [row["id"] for row in paper_previous["manifest"]]
            if not paper_attachments:
                raise HTTPException(422, "首次审校请添加 TeX、PDF 或插图附件。")
            action = req.paper_action
            if action == "incremental":
                if not req.attachment_ids or req.retry_message_id:
                    raise HTTPException(422, "增量审校请上传修订后的完整附件集合。")
                latest = db.execute("""SELECT w.assistant_id,w.details_json FROM workbench_runs w
                    JOIN messages m ON m.id=w.assistant_id
                    WHERE m.conversation_id=? AND json_type(w.details_json,'$.paper_review')='object'
                    ORDER BY m.rowid DESC LIMIT 1""", (conversation_id,)).fetchone()
                if not latest:
                    raise HTTPException(422, "同一会话尚无可复用的论文审校记录。")
                prior = json.loads(latest["details_json"])["paper_review"]
                paper_previous = {"reuse_facts": prior.get("fact_index", []),
                                  "reuse_reviews": prior.get("review_cache", {}), "scope": query}
            if paper_previous and action != "incremental":
                if action == "auto" and query.strip() not in {"继续", "继续下一批", "下一批"}:
                    raise HTTPException(422, "请选择修改范围、重新审校或复查指定单元。查看结果请打开汇总。")
                if action == "restart":
                    paper_previous = {}
                elif action in {"scope", "recheck"}:
                    paper_previous = {**paper_previous, "scope": query}
                if action == "recheck":
                    if not req.paper_unit or req.paper_unit > paper_previous["total_units"]:
                        raise HTTPException(422, "请指定有效的审校单元编号。")
                    paper_previous = {**paper_previous, "resume": paper_previous["next_unit"],
                                      "original_scope": json.loads(latest["details_json"])["paper_review"]["scope"],
                                      "next_unit": req.paper_unit - 1, "single": True}
                elif paper_previous and paper_previous["next_unit"] >= paper_previous["total_units"]:
                    raise HTTPException(409, "审校已到末尾，请查看汇总或选择重新审校。")
            elif action not in {"auto", "restart", "incremental"}:
                raise HTTPException(422, "请先开始审校，续跑时无需重新添加附件。")
        elif paper_web_query:
            raise HTTPException(422, "公开查证词只用于论文审校模式。")
        elif req.retry_message_id and req.attachment_ids:
            for key in req.attachment_ids:
                try:
                    attachment_store.get_meta(s, key)
                except ValueError as exc:
                    raise HTTPException(409, "原附件已不可用，请重新上传并新建请求。") from exc
        if rule_request and (task or s.loop_version != "v2.1"):
            raise HTTPException(422, "规则记忆需要 V2.1，且与纯分类模式分开使用。")
        if task:
            if s.loop_version not in {"v2", "v2.1"} or permission.mode != "restricted" or (
                req.permission_mode != "restricted" or req.workdir or req.attachment_ids
                or req.skill_names or req.require_project_verification or req.acceptance_checks
            ):
                raise HTTPException(422, "分类任务仅支持 V2/V2.1 的受限纯文本模式。")
            if not query.strip() or len(query) > 2000:
                raise HTTPException(422, "分类输入须为 1 至 2000 字符的纯文本。")
            if s.classification_profiles_dir is None:
                raise HTTPException(503, "服务未配置分类样例目录。")
            try:
                example_index = await asyncio.to_thread(load_index, s.classification_profiles_dir, task)
            except FileNotFoundError as exc:
                raise HTTPException(404, "分类任务不存在。") from exc
            except (OSError, ValueError) as exc:
                raise HTTPException(503, "无法加载该分类任务的样例。") from exc
        if not exists:
            db.execute("INSERT INTO conversations VALUES(?,?,?)",
                       (conversation_id, query[:60], timestamp))
        db.execute("""INSERT INTO workbench_conversations(conversation_id,model_id) VALUES(?,?)
            ON CONFLICT(conversation_id) DO UPDATE SET model_id=excluded.model_id""", (conversation_id, model_id))
        if not req.retry_message_id:
            db.execute("""UPDATE conversations SET title=? WHERE id=? AND title='新对话'
                AND NOT EXISTS (SELECT 1 FROM messages WHERE conversation_id=?)""",
                       (query[:60], conversation_id, conversation_id))
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?)",
                       (user_message_id, conversation_id, "user", query, timestamp))
            checkpoint(db, req, user_message_id, agent_mode, s.loop_version, model_id, parent_run)
        include_context = not task and spec.shared_context and s.includes_saved_context()
        history = context_window.load_history(db, conversation_id, user_message_id) if include_context else []
        package = context_window.prepare(db, history, req.model_copy(update={"message": query}), s) if include_context else {}
        if req.compact_context and not include_context:
            raise HTTPException(422, "当前模式未启用会话历史，无法压缩。")
        previous_task = {}
        if include_context and permission.root:
            previous_run = db.execute(
                """SELECT m.id, w.details_json FROM workbench_runs w JOIN messages m ON m.id=w.assistant_id
                WHERE m.conversation_id=? AND json_extract(w.details_json,'$.workdir')=?
                ORDER BY m.rowid DESC LIMIT 1""", (conversation_id, str(permission.root)),
            ).fetchone()
            if previous_run:
                details = json.loads(previous_run["details_json"])
                previous_task = {
                    "turn": previous_run["id"],
                    **({"location": details["recovery_location"]} if details.get("recovery_location") else {}),
                    "outcome": details.get("outcome"),
                    "changed_paths": [row["path"] for row in (details.get("changed_files") or [])[:6]],
                    "verification": [{key: row[key] for key in ("id", "status", "exit_code") if key in row}
                                     for row in (details.get("verification") or [])[-3:]],
                    "note": "上轮回执仅供定位；需要时复核当前状态和版本。",
                }
        if req.retry_message_id and include_context:
            interrupted = db.execute("SELECT * FROM interrupted_tasks WHERE request_id=?",
                                     (user_message_id,)).fetchone()
            if interrupted and interrupted["root"] == (str(permission.root) if permission.root else None):
                previous_task = {"note": "任务中断。先核实已执行操作的当前结果，避免重复写入。",
                                 "recent_tools": json.loads(interrupted["progress_json"])}
        candidates = [dict(row) for row in db.execute(
            """SELECT m.id,m.kind,m.content,m.status,m.source_message_id,m.updated_at,mm.scope,mm.aliases_json,
                 coalesce(p.usage_count,0) AS usage_count,
                 CASE WHEN m.kind='experience' AND json_valid(p.detail_json)
                      THEN json_extract(p.detail_json,'$.verification_status') END AS experience_status,
                 CASE WHEN EXISTS(SELECT 1 FROM knowledge k WHERE k.memory_id=m.id)
                      THEN 'confirmed_correction' ELSE coalesce(p.provenance,'manual_note') END AS origin
               FROM current_memories m LEFT JOIN memory_metadata mm ON mm.memory_id=m.id
               LEFT JOIN memory_provenance p ON p.memory_id=m.id
               WHERE m.status='active' ORDER BY m.updated_at DESC,m.id"""
        )] if include_context else []
    if not task and not paper_mode:
        archive_expired(s.database_path, s.archive_after_days)
    permission_view = {"requested": permission.requested, "effective": permission.mode}
    if emit:
        emit("start", {"conversation_id": conversation_id, "turn_id": user_message_id,
                       "model": s.model, "stage": "inventory" if paper_mode else "decide",
                       "permission": permission_view.copy(), "agent_mode": agent_mode})
    with audit_scope(turn_id=user_message_id, conversation_id=conversation_id):
        capture = {"info": {k: package[k] for k in ("original", "total", "manual") if k in package},
                   "archive": [dict(row) for row in reversed(history[1:])]}
        handle = context_window.active.set(None if task or paper_mode else capture)
        record(s, "agent.start")
        record(s, "permission.task", permission_requested=permission.requested, permission_mode=permission.mode,
               status="started", workdir=str(permission.root) if permission.root else None)
        try:
            rule_decision = (await asyncio.to_thread(resolve_rule_memory, s, rule_request, query)
                             if rule_request else None)
            if rule_decision:
                record(s, "agent.rule_memory", **rule_decision)
            inputs = {
                "query": query,
                "history": package.get("recent", []),
                "history_summary": package.get("summary", []),
                "has_archive": bool(package.get("total")),
                "candidates": [
                    {**row, "owner": "local", "scopes": [row["scope"] or "user:universal"],
                     "aliases": json.loads(row["aliases_json"] or "[]")}
                    for row in candidates
                ],
                "memory_scope": req.memory_scope,
                "conversation_id": conversation_id,
                "settings": s,
                "workdir": str(permission.root) if permission.root else req.workdir,
                "permission": permission,
                "attachment_ids": req.attachment_ids,
                "skill_names": req.skill_names,
                "require_project_verification": req.require_project_verification or bool(req.acceptance_checks),
                "acceptance_checks": [check.model_dump() for check in req.acceptance_checks],
                "previous_task": previous_task,
                **({"rule_memory": rule_decision} if rule_decision else {}),
                **({"classification_task": task, "example_index": example_index} if task else {}),
            }
            graph_config = s.loop_graph_config()
            active_graph = spec.graph
            timings = []
            recent_tools = list(previous_task.get("recent_tools", []))
            if paper_mode:
                inputs = {"settings": s.model_copy(update={"log_enabled": False}),
                          "conversation_id": conversation_id, "attachment_ids": paper_attachments,
                          "previous": paper_previous, "scope": paper_previous.get("scope", query),
                          "web_query": paper_web_query, "deep": req.paper_deep}
                graph_config = {}
            if not emit:
                result = await active_graph.ainvoke(inputs, config=graph_config)
            else:
                result = {}
                tick = perf_counter()
                async for update in active_graph.astream(inputs, config=graph_config, stream_mode="updates"):
                    for node, change in update.items():
                        result.update(change)
                        finished = perf_counter()
                        timings.append({"node": node, "ms": round((finished - tick) * 1000)})
                        tick = finished
                        event = {"stage": change.get("next_node", node), "timing": timings[-1]}
                        if "plan" in change:
                            event["plan"] = [step["objective"] for step in change["plan"]]
                            event["completed"] = sum(step["status"] == "completed" for step in change["plan"])
                        if node in {"initialize", "execute"} and "memories" in change:
                            event["memories"] = change["memories"]
                        if change.get("new_receipts") and not paper_mode and not task:
                            recent_tools.extend({key: row[key] for key in ("tool", "status", "path", "exit_code")
                                                 if key in row} for row in change["new_receipts"])
                            with connect(s.database_path) as progress_db:
                                progress_db.execute("INSERT OR REPLACE INTO interrupted_tasks VALUES(?,?,?)",
                                                    (user_message_id, str(permission.root) if permission.root else None,
                                                     json.dumps(recent_tools[-8:], ensure_ascii=False)))
                        for i, receipt in enumerate(change.get("new_receipts", [])):
                            emit("progress", {**event, "receipt": receipt, "timingRepeated": i > 0})
                        if not change.get("new_receipts"):
                            emit("progress", event)
        except Exception as exc:
            record(s, "agent.error", error_type=type(exc).__name__)
            if isinstance(exc, ModelError):
                raise HTTPException(502, str(exc)) from exc
            if paper_mode and isinstance(exc, attachment_store.AttachmentError):
                raise HTTPException(422, str(exc)) from exc
            raise
        finally:
            context_window.active.reset(handle)
            permission_view["effective"] = permission.mode
            record(s, "permission.task", permission_requested=permission.requested,
                   permission_mode=permission.mode, status="revoked" if permission.cancelled else "closed")
            permission.closed.set()
        answer = result["answer"]
        record(s, "agent.response", answer=answer, goal_status=result.get("goal_status", "incomplete"),
               memory_ids=[note.get("id") for note in result["memories"]])
    try:
        write_status = "skipped" if task or paper_mode else enqueue(s, user_message_id, req.memory_scope, query,
                              result.get("memory_receipts", []),
                              result["memories"], outcome=result.get("outcome", ""),
                              model_trace=result.get("trace", []))
    except Exception:
        write_status = "failed"
    assistant_id = str(uuid4())
    context_window.publish(capture, assistant_id)
    response = {"conversation_id": conversation_id, "answer": answer, "assistant_id": assistant_id,
            "used_memories": result["memories"], "python_runs": result.get("python_runs", []),
            "task_plan": result.get("task_plan", []), "tool_runs": result.get("tool_runs", []),
            "trace": result.get("trace", []), "turn_id": user_message_id,
            "goal_status": result.get("goal_status", "incomplete"), "memory_write": write_status,
            "memory_scope": req.memory_scope,
            "model": s.model, "receipts": result.get("memory_receipts", []),
            "outcome": result.get("outcome", result.get("goal_status", "incomplete")),
            "completed": result.get("completed_steps", 0), "reason": result.get("completion_reason", ""),
            "loop_version": s.loop_version, "acceptance": result.get("acceptance", []),
            "agent_mode": agent_mode, "timings": timings,
            **({"context_usage": capture["info"]} if "payload" in capture else {}),
            **({"paper_review": result["paper_review"]} if paper_mode else {}),
            "recovery_location": result.get("recovery_location", {}),
            "changed_files": result.get("changed_files", []), "verification": result.get("verification", []),
            "workdir": str(permission.root) if permission.root else None, "permission": permission_view,
            **({"classification": result["classification"]} if task else {}),
            **({"rule_memory": rule_decision} if rule_decision else {})}
    public = result_view(response)
    with connect(s.database_path) as db:
        db.execute("DELETE FROM interrupted_tasks WHERE request_id=?", (user_message_id,))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?)",
                   (assistant_id, conversation_id, "assistant", answer, now()))
        db.execute("INSERT INTO workbench_runs VALUES(?,?,?)", (assistant_id, user_message_id,
                   json.dumps({k: v for k, v in public.items() if k != "answer"}, ensure_ascii=False)))
    return public if emit else response


@app.get("/api/context/{assistant_id}")
def context_preview(assistant_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store"
    with connect(scoped().database_path) as db:
        if not db.execute("SELECT 1 FROM messages WHERE id=? AND role='assistant'",(assistant_id,)).fetchone():
            raise HTTPException(404)
    value = context_window.preview(assistant_id)
    if value is None:
        raise HTTPException(404, "预览已过期或本轮没有模型请求。")
    return value


@app.post("/api/jobs")
async def create_job(req: ChatRequest):
    return await scheduler().add(req)


@app.get("/api/jobs")
async def list_jobs():
    return scheduler().listing()


@app.get("/api/jobs/{key}")
async def job_result(key: str):
    return json.loads(scheduler().row(key)["result"])


@app.post("/api/jobs/{key}/{action}")
async def job_action(key: str, action: Literal["pause", "resume", "cancel"]):
    return scheduler().change(key, action)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, x_agent_permission_token: str = Header(default="")):
    async def stream():
        queue = asyncio.Queue()

        def emit(event, value):
            queue.put_nowait((event, value))

        async def go():
            try:
                emit("done", await run_chat(req, emit, permission_token=x_agent_permission_token))
            except HTTPException as exc:
                emit("failure", {"detail": exc.detail, "status": exc.status_code})
            except Exception:
                emit("failure", {"detail": "Agent 执行或保存失败。请先打开会话查看记录，再决定是否重试。"})
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(go())
        try:
            while True:
                try:
                    packet = await asyncio.wait_for(queue.get(), timeout=12)
                except TimeoutError:
                    yield ": heartbeat\n\n"
                    continue
                if packet is None:
                    break
                event, value = packet
                yield f"event: {event}\ndata: {json.dumps(value, ensure_ascii=False)}\n\n"
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def rule_profile(settings, task: str):
    if settings.classification_profiles_dir is None:
        raise HTTPException(503, "服务未配置样例目录。")
    try:
        index = load_index(settings.classification_profiles_dir, task)
    except FileNotFoundError as exc:
        raise HTTPException(404, "规则任务不存在。") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "无法加载规则任务。") from exc
    if index.rule_program is None or not index.profile.rule_hints:
        raise HTTPException(422, "任务没有启用规则与诊断提示。")
    return index


def resolve_rule_memory(settings, request: RuleMemoryRequest, query: str) -> dict:
    index = rule_profile(settings, request.task)
    _, label, agreement, reason = index.find(query)
    decision = {"task": request.task, "subject": request.subject, "revision": index.profile.revision,
                "candidate": label, "agreement": round(agreement, 6), "routing_reason": reason}
    hints = index.profile.rule_hints
    if reason != "threshold_met" or label not in hints:
        return {**decision, "status": "no_candidate"}
    result = index.rule_program.describe(settings.database_path, request.task, request.subject, label, hints)
    decision.update(result)
    decision["in_model_context"] = result["status"] == "supported" and settings.includes_saved_context()
    if decision["in_model_context"]:
        decision["hint"] = hints[label]
    return decision


@app.put("/api/rule-memory/observation")
def correct_rule_observation(req: ObservationChange, x_agent_permission_admin: str = Header(default="")):
    settings = scoped()
    if not equal_token(settings.permission_admin_token.get_secret_value(), x_agent_permission_admin):
        raise HTTPException(403, "更正规则证据需要服务端管理员令牌。")
    program = rule_profile(settings, req.task).rule_program
    try:
        result = program.correct(settings.database_path, req)
    except StaleObservation as exc:
        raise HTTPException(409, {"message": str(exc), "current_version": exc.version}) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    record(settings, "rule_memory.observation", task=req.task, subject=req.subject, predicate=req.predicate,
           source=req.source, **result)
    return result


@app.get("/api/memory-jobs/{turn_id}")
def memory_job(turn_id: str):
    with connect(scoped().database_path) as db:
        row = db.execute("SELECT status,attempts,written,error FROM memory_jobs WHERE id=?",
                         (turn_id,)).fetchone()
    if not row:
        raise HTTPException(404, "No memory job for this turn")
    return dict(row)


@app.get("/api/memories")
def list_memories():
    settings = scoped()
    archive_expired(settings.database_path, settings.archive_after_days)
    with connect(scoped().database_path) as db:
        rows = [dict(r) for r in db.execute(
            """SELECT m.id,m.kind,m.content,m.status,m.created_at,m.updated_at,m.source_message_id,
                msg.conversation_id AS source_conversation, p.provenance, md.scope,
                CASE WHEN m.kind='experience' AND p.provenance='tool_receipt' AND json_valid(p.detail_json)
                     THEN p.detail_json END AS experience_detail
                FROM current_memories m LEFT JOIN messages msg ON msg.id=m.source_message_id
                LEFT JOIN memory_provenance p ON p.memory_id=m.id
                LEFT JOIN memory_metadata md ON md.memory_id=m.id ORDER BY m.updated_at DESC""")]
    for row in rows:
        if detail := row.pop("experience_detail"):
            row["experience"] = json.loads(detail)
    return rows


@app.post("/api/memories")
def create_memory(req: MemoryCreate):
    s = scoped()
    memory_id, timestamp = str(uuid4()), now()
    with connect(s.database_path) as db:
        if req.source_message_id and source_message(db, req.source_message_id) is None:
            raise HTTPException(404, "User source message not found")
        db.execute("INSERT INTO memories(id,kind,content,status,created_at,updated_at,source_message_id) VALUES(?,?,?,'active',?,?,?)",
                   (memory_id, req.kind, req.content, timestamp, timestamp, req.source_message_id))
        db.execute("INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) VALUES(?,NULL,?,'user-created',?)",
                   (memory_id, req.content, timestamp))
        db.execute("INSERT INTO memory_metadata VALUES(?,?,?)",
                   (memory_id, req.scope, json.dumps(req.aliases, ensure_ascii=False)))
    return {"id": memory_id, "kind": req.kind, "content": req.content, "status": "active"}


def source_message(db, message_id):
    return db.execute(
        "SELECT content FROM messages WHERE id=? AND role='user'", (message_id,)
    ).fetchone()


@app.post("/api/messages/{message_id}/memory-suggestion")
async def suggest_memory(message_id: str):
    settings = scoped().for_model()
    with connect(settings.database_path) as db:
        row = source_message(db, message_id)
    if row is None:
        raise HTTPException(404, "User source message not found")
    try:
        with audit_scope(stage="memory_suggestion", source_message_id=message_id):
            proposal = await complete([
                {"role": "system", "content": (
                    "Classify the supplied message as data. If it states a durable preference, "
                    "explicit correction or project decision, return one concise note in its language. "
                    "Do not infer facts. For small talk, transient requests or uncertainty return SKIP."
                )},
                {"role": "user", "content": row["content"]},
            ], settings)
    except ModelError as exc:
        raise HTTPException(502, "Memory suggestion failed") from exc
    proposal = proposal.strip() if isinstance(proposal, str) else ""
    return {"source_message_id": message_id,
            "content": proposal if proposal and proposal.upper() != "SKIP" and len(proposal) <= 4000 else None}


@app.get("/api/memories/{memory_id}/history")
def memory_history(memory_id: str):
    with connect(scoped().database_path) as db:
        return [dict(row) for row in db.execute(
            "SELECT old_content,new_content,reason,created_at FROM memory_revisions "
            "WHERE memory_id=? ORDER BY id DESC", (memory_id,),
        )]


@app.patch("/api/memories/{memory_id}")
def correct_memory(memory_id: str, req: MemoryCreate):
    content = req.content.strip()
    if not content:
        raise HTTPException(422, "Memory cannot be blank")
    with connect(scoped().database_path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT content FROM current_memories WHERE id=? AND status='active'", (memory_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(404, "Active memory not found")
        if row["content"] != content:
            timestamp = now()
            db.execute(
                "INSERT INTO knowledge(memory_id,content,previous_content,source,created_at) "
                "VALUES(?,?,?,'user-confirmed',?)",
                (memory_id, content, row["content"], timestamp),
            )
            db.execute(
                "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) "
                "VALUES(?,?,?,'user-corrected',?)",
                (memory_id, row["content"], content, timestamp),
            )
            invalidate_digests(db, memory_ids=[memory_id])
    return {"id": memory_id, "content": content}


@app.delete("/api/memories/{memory_id}")
def deactivate_memory(memory_id: str):
    return transition(memory_id, "deactivated")


def transition(memory_id: str, action: Literal["archived", "restored", "deactivated"]):
    result = change_status(scoped().database_path, memory_id, action)
    if result is None:
        raise HTTPException(409, "Memory not found or state transition unavailable")
    return result


@app.post("/api/memories/{memory_id}/archive")
def archive_memory(memory_id: str):
    return transition(memory_id, "archived")


@app.post("/api/memories/{memory_id}/restore")
def restore_memory(memory_id: str):
    return transition(memory_id, "restored")


@app.get("/api/records/search")
def search(q: str, conversation_id: str | None = None):
    return search_records(scoped().database_path, q, conversation_id)


class DreamRequest(BaseModel):
    scope: str = Field(default="project:v13", min_length=1, max_length=120)
    dry_run: bool = False
    force: bool = True
    model_id: str | None = None


@app.post("/api/memory/dream")
async def trigger_dream(req: DreamRequest):
    settings = scoped()
    try:
        model_settings = selected_model(settings, req.model_id) if req.model_id else resolve_dream_model(settings)
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc
    try:
        return await run_dream(settings, req.scope, dry_run=req.dry_run,
                               force=req.force, model_settings=model_settings)
    except ModelError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/memory/dreams")
def dreams(scope: str | None = None, limit: int = 20):
    return list_dreams(scoped(), scope=scope, limit=max(1, min(100, limit)))


@app.post("/api/memory/dreams/{run_id}/rollback")
def dream_rollback(run_id: str):
    try:
        return rollback_dream(scoped(), run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


# --- 附件、技能与 MCP -------------------------------------------------------

@app.post("/api/files", status_code=201)
async def upload(file: UploadFile = File(...), conversation_id: str | None = Form(default=None)):
    data = await file.read(attachment_store.MAX_UPLOAD_BYTES + 1)
    try:
        row = attachment_store.save_upload(scoped(), file.filename or "upload", data,
                                           file.content_type or "", conversation_id)
    except attachment_store.AttachmentError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {key: row[key] for key in ("id", "name", "size", "content_type", "created_at")}


@app.get("/api/files")
def files(conversation_id: str | None = None):
    return attachment_store.list_uploads(scoped(), conversation_id)


@app.get("/api/files/{attachment_id}/text")
def file_text(attachment_id: str, offset: int = 0, query: str = ""):
    try:
        row = attachment_store.read_page(scoped(), attachment_id, max(0, offset), query)
    except attachment_store.AttachmentError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {key: row.get(key) for key in ("stdout", "next_offset", "chars", "kind", "path")}


@app.delete("/api/files/{attachment_id}")
def delete_file(attachment_id: str):
    try:
        attachment_store.delete(scoped(), attachment_id)
    except attachment_store.AttachmentError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": attachment_id}


@app.get("/api/skills")
def skills_list():
    return [{key: row[key] for key in ("name", "description", "chars")}
            for row in skills.discover(scoped())]


@app.get("/api/skills/{name}")
def skills_read(name: str):
    try:
        row = skills.load(scoped(), name)
    except skills.SkillError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {key: row[key] for key in ("name", "description", "body")}


class SkillCreate(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=300)
    body: str = Field(min_length=1, max_length=24000)


@app.post("/api/skills", status_code=201)
def skills_create(payload: SkillCreate):
    try:
        row = skills.create(scoped(), payload.name, payload.description, payload.body)
    except skills.SkillError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {key: row[key] for key in ("name", "description")}


@app.delete("/api/skills/{name}")
def skills_delete(name: str):
    try:
        skills.delete(scoped(), name)
    except skills.SkillError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": name}


class McpCreate(BaseModel):
    name: str = Field(min_length=1, max_length=48)
    transport: Literal["stdio", "http"] = "stdio"
    command: str = Field(default="", max_length=500)
    args: list[str] = Field(default_factory=list, max_length=24)
    url: str = Field(default="", max_length=1800)
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


@app.get("/api/mcp")
def mcp_list():
    return [{"name": row["name"], "transport": row["transport"], "command": row["command"],
             "args": row["args"], "url": row["url"], "enabled": row["enabled"]}
            for row in mcp_bridge.list_servers(scoped())]


@app.post("/api/mcp", status_code=201)
def mcp_add(payload: McpCreate):
    try:
        row = mcp_bridge.add_server(scoped(), payload.name, payload.transport,
                                    command=payload.command, args=payload.args, url=payload.url,
                                    headers=payload.headers, enabled=payload.enabled)
    except mcp_bridge.McpError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"name": row["name"], "transport": row["transport"], "enabled": row["enabled"]}


@app.delete("/api/mcp/{name}")
def mcp_remove(name: str):
    try:
        mcp_bridge.remove_server(scoped(), name)
    except mcp_bridge.McpError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": name}


@app.post("/api/mcp/{name}/probe")
def mcp_probe(name: str):
    try:
        return mcp_bridge.probe(scoped(), name)
    except mcp_bridge.McpError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def index():
    html = Path(__file__).with_name("static").joinpath("index.html").read_text(encoding="utf-8")
    for asset in ("studio.css", "studio.js"):
        html = html.replace(f'"/assets/{asset}"', f'"/assets/{asset}?v={_BOOT_BUILD}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})
