"""Single-process job scheduler. Only serializable graph data crosses a checkpoint."""

import asyncio
import json
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import HTTPException
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from agentproject.models import ChatRequest
from agentproject.platform_core import registry
from agentproject.runtime import agent_loop as loop
from agentproject.runtime import job_budget
from agentproject.runtime import paper_review as paper
from agentproject.runtime.workbench import default_model, resolve
from agentproject.storage.db import connect
from agentproject.tools import attachments


def endpoint(s):
    url = urlsplit(s.base_url)
    return url.scheme, url.hostname, url.port


def identity(s):
    return sha256(f"{s.base_url}|{s.model}".encode()).hexdigest()


class StopJob(Exception):
    pass


class Scheduler:
    def __init__(self, settings):
        self.settings = settings
        path = Path(settings.database_path)
        self.root = path.parent / (path.name + ".jobs")
        self.db = self.root / "queue.sqlite"
        self.locks = {}
        self.clients = {}
        self.runners = {}
        self.wake = asyncio.Event()
        with connect(self.db) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, mode TEXT, model TEXT, fingerprint TEXT, request TEXT,
                status TEXT, stage TEXT DEFAULT '', batch INTEGER DEFAULT 0,
                progress INTEGER DEFAULT 0, total INTEGER DEFAULT 0,
                result TEXT DEFAULT '{}', error TEXT DEFAULT '',
                updated TEXT DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("""CREATE TABLE IF NOT EXISTS plans(
                id TEXT PRIMARY KEY, roles TEXT, calls INTEGER DEFAULT 0,
                cloud INTEGER DEFAULT 0,tokens INTEGER DEFAULT 0)""")
            db.execute("INSERT OR IGNORE INTO plans(id,roles) SELECT id,'[]' FROM jobs")
            db.execute("UPDATE jobs SET status='queued' WHERE status='running'")

    @asynccontextmanager
    async def slot(self, s, foreground=False):
        key = endpoint(s)
        lock = self.locks.setdefault(key, asyncio.Lock())
        if foreground:
            self.clients[key] = self.clients.get(key, 0) + 1
        try:
            if not foreground:
                while self.clients.get(key):
                    await asyncio.sleep(0.1)
            async with lock:
                yield
        finally:
            if foreground:
                self.clients[key] -= 1

    def row(self, key):
        with connect(self.db) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
        if not row:
            raise HTTPException(404, "任务不存在。")
        return dict(row)

    def listing(self, queued=False):
        with connect(self.db) as db:
            return [
                dict(r)
                for r in db.execute(
                    """SELECT id,mode,model,status,stage,batch,
                progress,total,error,updated,calls,cloud,tokens,
                json_extract(request,'$.max_calls') AS max_calls,
                json_extract(request,'$.max_cloud_calls') AS max_cloud_calls,
                json_extract(request,'$.token_budget') AS token_budget
                FROM jobs LEFT JOIN plans USING(id) WHERE (?=0 OR status='queued') ORDER BY jobs.rowid DESC""",
                    (int(queued),),
                )
            ]

    async def add(self, req: ChatRequest):
        if (
            req.permission_mode != "restricted"
            or req.workdir
            or req.retry_message_id
            or req.classification_task
            or req.rule_memory
            or req.acceptance_checks
            or req.require_project_verification
            or req.skill_names
            or req.paper_action != "auto"
        ):
            raise HTTPException(422, "后台只接受新的受限任务，不支持工作目录、技能或特殊任务。")
        mode = req.agent_mode or "general"
        model = req.model_id or default_model(self.settings)
        if (req.agent_chain and mode != "general") or (
            self.settings.platform_guest and req.paper_web_query
        ):
            raise HTTPException(422, "该项目不允许此任务组合")
        roles = []
        if req.agent_chain:
            agents = {r["id"]: r for r in registry(self.settings)}
            for rid in req.agent_chain:
                if rid not in agents:
                    raise HTTPException(422, "当前项目没有这个 Agent")
                role = agents[rid].copy()
                if role["model"] == "inherit":
                    role["model"] = model
                roles.append(role)
            model = roles[0]["model"]
        try:
            for role in roles or [{"model": model}]:
                profile = resolve(self.settings, role["model"])
                role["fingerprint"] = identity(profile)
                if job_budget.remote(profile) and not req.max_cloud_calls:
                    raise HTTPException(422, "请先设置远程调用额度")
            s = resolve(self.settings, model)
            if mode == "paper_review":
                if endpoint(s)[1] not in {"127.0.0.1", "localhost", "::1"}:
                    raise ValueError
                await asyncio.to_thread(
                    paper.selected_inputs, s, req.attachment_ids, req.conversation_id
                )
            else:
                if req.paper_web_query:
                    raise ValueError
                for key in req.attachment_ids:
                    if attachments.get(s, key)["conversation_id"] not in (
                        None,
                        req.conversation_id,
                    ):
                        raise ValueError
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(422, "请核对模型与附件。论文任务需要本地端点和选定附件。") from exc
        key = uuid4().hex
        with connect(self.db) as db:
            db.execute("INSERT INTO plans(id,roles) VALUES(?,?)", (key, json.dumps(roles)))
            db.execute(
                """INSERT INTO jobs(id,mode,model,fingerprint,request,status)
                VALUES(?,?,?,?,?,'queued')""",
                (key, mode, model, identity(s), req.model_dump_json()),
            )
        self.wake.set()
        return {"id": key}

    def change(self, key, action):
        target, allowed = {
            "pause": ("paused", ("queued", "running")),
            "resume": ("queued", ("paused", "failed")),
            "cancel": ("cancelled", ("running", "queued", "paused", "failed")),
        }[action]
        with connect(self.db) as db:
            marks = ",".join("?" for _ in allowed)
            if not db.execute(
                f"""UPDATE jobs SET status=?,error='',updated=CURRENT_TIMESTAMP
                WHERE id=? AND status IN ({marks})""",
                (target, key, *allowed),
            ).rowcount:
                raise HTTPException(409, "任务状态已改变。")
        self.wake.set()
        return {"status": target}

    async def serve(self):
        try:
            while True:
                self.wake.clear()
                waiting = list(reversed(self.listing(True)))
                for row in sorted(waiting, key=lambda r: r["batch"]):
                    if row["status"] != "queued":
                        continue
                    try:
                        s = resolve(self.settings, row["model"])
                        if identity(s) != self.row(row["id"])["fingerprint"]:
                            raise ValueError
                        address = endpoint(s)
                    except (KeyError, ValueError):
                        self.fail(row["id"], "模型配置已变化，请新建任务。", "queued")
                        continue
                    if address in self.runners:
                        continue
                    with connect(self.db) as db:
                        db.execute("UPDATE jobs SET status='running' WHERE id=?", (row["id"],))
                    self.runners[address] = asyncio.create_task(self.run(row["id"], s))
                await self.wake.wait()
        finally:
            pending = list(self.runners.values())
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    def fail(self, key, message, status="running"):
        with connect(self.db) as db:
            db.execute(
                "UPDATE jobs SET status='failed',error=? WHERE id=? AND status=?",
                (message, key, status),
            )

    async def run(self, key, s):
        handle = job_budget.active.set(None)
        try:
            row = self.row(key)
            req = ChatRequest.model_validate_json(row["request"])
            s = s.model_copy(
                update={
                    "log_enabled": False,
                    "mcp_enabled": False,
                    "loop_version": req.loop_version or s.loop_version,
                }
            )
            job_budget.active.set((self.db, key, req))
            with connect(self.db) as db:
                roles = json.loads(
                    db.execute("SELECT roles FROM plans WHERE id=?", (key,)).fetchone()[0]
                )
            index = row["batch"]
            next_model, next_fp = row["model"], row["fingerprint"]
            is_paper = row["mode"] == "paper_review"
            old = json.loads(row["result"])
            if is_paper:
                initial = {
                    "previous": old.get("paper_review", {}),
                    "scope": req.message,
                    "web_query": req.paper_web_query,
                    "deep": req.paper_deep,
                }
                files = await asyncio.to_thread(
                    paper.selected_inputs, s, req.attachment_ids, req.conversation_id
                )
                manifest = [{k: v for k, v in f.items() if k != "data"} for f in files]
                del files
            else:
                initial = {"query": req.message, "history": [], "candidates": [], "isolated": True}
                if roles:
                    previous = old.get("handoffs", [None])[-1]
                    if previous and roles[index].get("tools") == "text":
                        previous = {k: v for k, v in previous.items() if k != "attachments"}
                    initial["query"] = json.dumps(
                        {
                            "task": req.message,
                            "role": roles[index]["name"],
                            "instructions": roles[index]["instructions"],
                            "prior_result_as_data": previous,
                        },
                        ensure_ascii=False,
                    )
                manifest = [attachments.get_meta(s, k) for k in req.attachment_ids]
            initial.update(
                attachment_ids=[]
                if roles and roles[index].get("tools") == "text"
                else req.attachment_ids,
                conversation_id=req.conversation_id,
                input_version=manifest,
            )
            directory = self.root / row["mode"] / key
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "state.sqlite"
            config = {
                **s.loop_graph_config(),
                "configurable": {"thread_id": f"{key}-{row['batch']}"},
            }
            async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
                graph = self.build(key, s, is_paper).compile(checkpointer=saver)
                snapshot = await graph.aget_state(config)
                if snapshot.values and snapshot.values.get("input_version") != manifest:
                    raise ValueError("changed inputs")
                if snapshot.values and not snapshot.next:
                    state = snapshot.values
                else:
                    state = await graph.ainvoke(
                        None if snapshot.values else initial, config, durability="sync"
                    )
                review = state.get("paper_review", {})
                progress, total = review.get("next_unit", 1), review.get("total_units", 1)
                again = is_paper and progress < total
                result = {k: state[k] for k in ("answer", "outcome", "paper_review") if k in state}
                if roles:
                    progress, total = index + 1, len(roles)
                    result["handoffs"] = old.get("handoffs", []) + [
                        {
                            "role": roles[index]["name"],
                            "model": row["model"],
                            "answer": result.get("answer", ""),
                            "outcome": result.get("outcome"),
                            "attachments": initial["attachment_ids"],
                            "evidence_ids": state.get("completion_evidence_ids", []),
                        }
                    ]
                    if progress < total and result.get("outcome") not in {
                        "failed",
                        "partial",
                        "incomplete",
                    }:
                        again = True
                        next_model, next_fp = (
                            roles[progress]["model"],
                            roles[progress]["fingerprint"],
                        )
                status = (
                    "queued"
                    if again
                    else (
                        "partial"
                        if result.get("outcome") in {"failed", "partial", "incomplete"}
                        else "completed"
                    )
                )
                with connect(self.db) as db:
                    saved = db.execute(
                        """UPDATE jobs SET model=?,fingerprint=?,status=?,result=?,progress=?,total=?,
                        batch=batch+1,updated=CURRENT_TIMESTAMP WHERE id=? AND status='running'""",
                        (
                            next_model,
                            next_fp,
                            status,
                            json.dumps(result, ensure_ascii=False),
                            progress,
                            total,
                            key,
                        ),
                    ).rowcount
                if saved:
                    await saver.adelete_thread(config["configurable"]["thread_id"])
            if saved:
                path.unlink(missing_ok=True)
        except job_budget.Exhausted:
            self.fail(key, "Budget exhausted · 预算已耗尽，请调整上限后新建任务")
        except StopJob:
            pass
        except Exception as exc:  # noqa: BLE001 - isolate failures without leaking prompts
            self.fail(key, f"{type(exc).__name__}：请核对模型连接与附件后恢复。")
        finally:
            job_budget.active.reset(handle)
            self.runners.pop(endpoint(s), None)
            self.wake.set()

    def build(self, key, s, is_paper):
        graph = StateGraph(dict)
        nodes = (
            {
                "inventory": paper.inventory,
                "draft": paper.draft,
                "collect_sources": paper.collect_sources,
                "verify": paper.verify,
                "consistency": paper.consistency,
                "report": paper.report,
            }
            if is_paper
            else {
                "initialize": loop.initialize,
                "decide": loop.decide,
                "execute": loop.execute_calls,
                "report": loop.report,
            }
        )

        def wrap(name, fn):
            async def step(data):
                async with self.slot(s):
                    with connect(self.db) as db:
                        if not db.execute(
                            """UPDATE jobs SET stage=?,updated=CURRENT_TIMESTAMP
                            WHERE id=? AND status='running'""",
                            (name, key),
                        ).rowcount:
                            raise StopJob
                    start = monotonic()
                    runtime = dict(data, settings=s)
                    if not is_paper:
                        runtime["calls"] = [
                            loop.NativeCall.model_validate(c) for c in data.get("calls", [])
                        ]
                        runtime["deadline"] = start + data.get(
                            "remaining", s.loop_timeout_seconds or float("inf")
                        )
                    change = fn(runtime)
                    if asyncio.iscoroutine(change):
                        change = await change
                    result = {**data, **change}
                    if not is_paper:
                        result.pop("workspace", None)
                        result.pop("deadline", None)
                        if s.loop_timeout_seconds:
                            result["remaining"] = max(0, runtime["deadline"] - monotonic())
                        result["calls"] = [
                            c.model_dump() if isinstance(c, loop.NativeCall) else c
                            for c in result.get("calls", [])
                        ]
                    return result

            return step

        for name, fn in nodes.items():
            graph.add_node(name, wrap(name, fn))
        if is_paper:
            for a, b in zip((START, *nodes), (*nodes, END), strict=True):
                graph.add_edge(a, b)
        else:
            graph.add_edge(START, "initialize")
            for name in ("initialize", "decide", "execute"):
                graph.add_conditional_edges(
                    name, lambda state: state["next_node"], ["decide", "execute", "report"]
                )
            graph.add_edge("report", END)
        return graph
