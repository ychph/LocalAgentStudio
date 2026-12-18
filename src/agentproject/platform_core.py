"""Local accounts, private projects and declarative background roles."""

import asyncio
import hashlib
import secrets
import sys
from contextvars import ContextVar
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from agentproject.runtime.workbench import resolve
from agentproject.storage.db import connect, initialize

current = ContextVar("project", default=None)
router = APIRouter(prefix="/api/platform")


def catalog(s):
    path = s.database_path.with_suffix(".platform.sqlite")
    with connect(path) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users(
          id TEXT PRIMARY KEY,name TEXT UNIQUE, digest TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS projects(
          id TEXT PRIMARY KEY, owner TEXT, name TEXT,
          UNIQUE(owner,name));
        INSERT OR IGNORE INTO projects VALUES('main','owner','默认项目');
        """)
    return path


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def issue(s, name):
    token = secrets.token_urlsafe(32)
    with connect(catalog(s)) as db:
        db.execute("BEGIN IMMEDIATE")
        uid = uuid4().hex if db.execute("SELECT 1 FROM users").fetchone() else "owner"
        db.execute(
            "INSERT INTO users VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET digest=excluded.digest",
            (uid, name, digest(token)),
        )
        uid = db.execute("SELECT id FROM users WHERE name=?", (name,)).fetchone()[0]
        if uid != "owner":
            db.execute("INSERT OR IGNORE INTO projects VALUES(?,?,?)", (uid, uid, "默认项目"))
    return token


def settings_for(s, owner, pid):
    if pid == "main":
        return s
    updates = {
        "database_path": s.database_path.parent
        / (s.database_path.name + ".spaces")
        / owner
        / pid
        / "agent.sqlite",
        "memory_backend": "sqlite",
        "memory_dream_enabled": False,
        "log_enabled": False,
        "mcp_enabled": False,
    }
    if owner != "owner":
        updates.update(
            platform_guest=True,
            provider="lm_studio",
            active_model="lm_studio",
            api_key="",
            glm_api_key=SecretStr(""),
            deepseek_api_key=SecretStr(""),
            permission_admin_token=SecretStr(""),
            tavily_api_key=SecretStr(""),
            memory_llm_key=SecretStr(""),
            memory_embedding_key=SecretStr(""),
            permission_local_web=False,
            permission_max_mode="restricted",
            workspace_roots=[],
        )
    return s.model_copy(update=updates)


def start_space(app, s, tasks):
    from agentproject.runtime.background import Scheduler

    if s.database_path not in app.state.spaces:
        from agentproject.memory.rule_memory import initialize_rule_memory

        initialize(s.database_path)
        initialize_rule_memory(s.database_path)
        manager = Scheduler(s)
        manager.locks = app.state.scheduler.locks
        manager.clients = app.state.scheduler.clients
        app.state.spaces[s.database_path] = manager
        tasks.append(asyncio.create_task(manager.serve()))


def boot(app, s, tasks):
    app.state.spaces = {s.database_path: app.state.scheduler}
    app.state.workers = tasks
    with connect(catalog(s)) as db:
        for row in db.execute("SELECT * FROM projects WHERE id!='main'"):
            start_space(app, settings_for(s, row["owner"], row["id"]), tasks)


async def guard(request: Request, call_next, base):
    path = request.scope["path"].rstrip("/")
    if not path.startswith("/api/"):
        return await call_next(request)
    with connect(catalog(base)) as db:
        name, uid = "本机", "owner"
        if db.execute("SELECT 1 FROM users").fetchone():
            auth = request.headers.get("authorization", "")
            user = db.execute(
                "SELECT * FROM users WHERE digest=?", (digest(auth.removeprefix("Bearer ")),)
            ).fetchone()
            if not user or not auth.startswith("Bearer "):
                return JSONResponse({"detail": "请登录"}, 401)
            name, uid = user["name"], user["id"]
        pid = request.headers.get("x-project-id") or ("main" if uid == "owner" else uid)
        projects = [
            dict(r) for r in db.execute("SELECT id,name FROM projects WHERE owner=?", (uid,))
        ]
        if not any(p["id"] == pid for p in projects):
            return JSONResponse({"detail": "项目不可用"}, 403)
    s = settings_for(base, uid, pid)
    if s.platform_guest:
        if path in ("/api/skills", "/api/mcp") and request.method == "GET":
            return JSONResponse([])
        if path.startswith(
            ("/api/skills", "/api/mcp", "/api/rule-memory", "/api/memory/")
        ) or path.endswith("/permission"):
            return JSONResponse({"detail": "成员无此权限"}, 403)
    app = request.app
    if getattr(app.state, "scheduler", None):
        start_space(app, s, app.state.workers)
    base_token = current_base.set(base)
    handle = current.set(
        (s, uid, {"user": name, "admin": uid == "owner", "project": pid, "projects": projects})
    )
    try:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response
    finally:
        current.reset(handle)
        current_base.reset(base_token)


class Project(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    name: str = Field(min_length=1, max_length=64)


class Role(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    name: str = Field(min_length=1, max_length=48)
    instructions: str = Field(min_length=1, max_length=2000)
    model: str = Field(default="inherit", max_length=80)
    tools: Literal["selected", "text"] = "selected"


def registry(s):
    with connect(s.database_path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS platform_agents(
            id TEXT PRIMARY KEY,name TEXT UNIQUE,instructions TEXT,model TEXT,tools TEXT DEFAULT 'selected')""")
        return [dict(r) for r in db.execute("SELECT * FROM platform_agents")]


@router.get("")
def info():
    s, _, data = current.get()
    return dict(data, agents=registry(s))


@router.post("/projects")
def create(project: Project):
    s, uid, _ = current.get()
    pid = uuid4().hex
    with connect(catalog(current_base.get())) as db:
        if not db.execute(
            "INSERT OR IGNORE INTO projects VALUES(?,?,?)",
            (pid, uid, project.name),
        ).rowcount:
            raise HTTPException(409, "已有同名项目")
    return {"id": pid}


current_base = ContextVar("base")


@router.post("/agents")
def register(role: Role):
    s = current.get()[0]
    if role.model != "inherit":
        try:
            resolve(s, role.model)
        except (KeyError, ValueError):
            raise HTTPException(422, "模型不可用")
    registry(s)
    key = uuid4().hex
    with connect(s.database_path) as db:
        if not db.execute(
            "INSERT OR IGNORE INTO platform_agents VALUES(?,?,?,?,?)",
            (key, role.name, role.instructions, role.model, role.tools),
        ).rowcount:
            raise HTTPException(409, "已有同名 Agent")
    return {"id": key}


@router.delete("/agents/{key}")
def remove(key: str):
    s = current.get()[0]
    registry(s)
    with connect(s.database_path) as db:
        if not db.execute("DELETE FROM platform_agents WHERE id=?", (key,)).rowcount:
            raise HTTPException(404)
    return {"ok": True}


if __name__ == "__main__":
    from agentproject.config import get_settings

    if len(sys.argv) != 2 or not sys.argv[1].strip():
        raise SystemExit("python -m agentproject.platform_core USER")
    print(issue(get_settings(), sys.argv[1].strip()))
