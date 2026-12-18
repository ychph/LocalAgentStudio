import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentproject.config import Settings
from agentproject.memory.dream import (
    active_dream_scopes,
    gather_scope_packet,
    list_dreams,
    load_digests,
    rollback_dream,
    run_dream,
    should_dream,
)
from agentproject.memory.lifecycle import change_status, now
from agentproject.memory.long_term import enqueue, worker
from agentproject.runtime.agent_loop import agent
from agentproject.storage.db import connect, initialize


def _seed_note(db, note_id: str, kind: str, content: str, scope: str = "project:v13", *,
               provenance: str = "user_quote", detail: dict | None = None,
               revision_reason: str = "auto-extracted", confirmed: bool = False):
    stamp = now()
    db.execute(
        "INSERT INTO memories(id,kind,content,status,created_at,updated_at,source_message_id) "
        "VALUES(?,?,?,'active',?,?,NULL)",
        (note_id, kind, content, stamp, stamp),
    )
    db.execute("INSERT INTO memory_metadata VALUES(?,?,'[]')", (note_id, scope))
    db.execute(
        "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) VALUES(?,NULL,?,?,?)",
        (note_id, content, revision_reason, stamp),
    )
    if provenance:
        db.execute(
            "INSERT INTO memory_provenance(memory_id,provenance,detail_json) VALUES(?,?,?)",
            (note_id, provenance, json.dumps(detail or {}, ensure_ascii=False)),
        )
    if confirmed:
        db.execute(
            "INSERT INTO knowledge(memory_id,content,previous_content,source,created_at) "
            "VALUES(?,?,?,'user-confirmed',?)",
            (note_id, content, content, stamp),
        )


class DreamConsolidationTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "dream.sqlite3"
        initialize(self.db_path)
        self.settings = Settings(
            _env_file=None,
            provider="deepseek",
            api_key="dummy",
            deepseek_include_context=True,
            database_path=self.db_path,
            log_enabled=False,
            memory_backend="sqlite",
            memory_dream_enabled=True,
            memory_dream_interval_hours=12.0,
            memory_dream_min_new_messages=4,
            memory_dream_min_raw_notes=4,
        )

    def _seed_fifteen_notes(self):
        with connect(self.db_path) as db:
            # 3 duplicate/fragmented experience notes
            _seed_note(db, "exp-1", "experience", "run_command 曾失败：port 8013 already in use",
                       provenance="tool_receipt", detail={"verification_status": "verified_retest"})
            _seed_note(db, "exp-2", "experience", "启动 8013 前需先停止旧 uvicorn 进程",
                       provenance="tool_receipt", detail={"verification_status": "verified_workflow"})
            _seed_note(db, "exp-3", "experience", "Windows 测试需先关闭占用 8013 的进程再复测",
                       provenance="tool_receipt", detail={"verification_status": "verified_retest"})
            # 2 notes to promote / supersede / archive
            _seed_note(db, "raw-time", "project", "本周起默认测试命令使用 python -m unittest")
            _seed_note(db, "old-port", "project", "开发服务端口为 8000")
            _seed_note(db, "noise-1", "fact", "今天天气不错，临时试跑一次")
            # User-protected notes (must never be auto-modified or archived)
            _seed_note(db, "user-prot", "preference", "回答保持简明中文",
                       provenance="", revision_reason="user-created")
            _seed_note(db, "confirmed-prot", "project", "数据库必须保留 append-only 审计",
                       provenance="user_quote", confirmed=True)
            # Additional raw notes to make 15 total
            for i in range(1, 8):
                _seed_note(db, f"extra-{i}", "fact", f"模块观察记录 #{i}")
            # Conversation-scoped note (must not appear in active_dream_scopes)
            _seed_note(db, "conv-only", "fact", "临时会话笔记", scope="conversation:c1")

    async def test_dry_run_apply_guardrails_and_rollback(self):
        self._seed_fifteen_notes()
        self.assertEqual(active_dream_scopes(self.settings), ["project:v13"])

        plan_payload = {
            "operations": [
                {
                    "op": "merge",
                    "source_ids": ["exp-1", "exp-2", "exp-3"],
                    "kind": "experience",
                    "content": "启动 8013 端口服务或测试前，先关闭占用端口的旧 uvicorn 进程。",
                    "reason": "合并重复的端口占用经验",
                },
                {
                    "op": "promote",
                    "memory_id": "raw-time",
                    "content": "自 2026-12-02 起默认测试命令使用 python -m unittest。",
                    "reason": "固化相对时间",
                },
                {
                    "op": "supersede",
                    "old_id": "old-port",
                    "new_content": "V13 默认开发端口已更新为 8013。",
                    "reason": "更新端口",
                },
                {
                    "op": "archive",
                    "memory_id": "noise-1",
                    "reason": "临时闲聊噪音",
                },
                # Illegal attempts: touch user-protected memory + inject secret
                {
                    "op": "archive",
                    "memory_id": "user-prot",
                    "reason": "尝试归档用户手动记忆",
                },
                {
                    "op": "supersede",
                    "old_id": "confirmed-prot",
                    "new_content": "尝试覆盖用户确认记忆",
                    "reason": "覆盖尝试",
                },
                {
                    "op": "promote",
                    "memory_id": "extra-1",
                    "content": "api_key=dummy-test-credential-00000000",
                    "reason": "含密钥应被拦截",
                },
            ],
            "digest": "- [project] 默认端口 8013，测试用 python -m unittest\n- [preference] 简明中文回答",
        }

        with connect(self.db_path) as db:
            before_active = {
                r["id"]: r["content"]
                for r in db.execute(
                    "SELECT m.id, m.content FROM current_memories m "
                    "JOIN memory_metadata md ON md.memory_id=m.id "
                    "WHERE m.status='active' AND md.scope='project:v13'"
                )
            }
        self.assertEqual(len(before_active), 15)

        mock_complete = AsyncMock(return_value=json.dumps(plan_payload, ensure_ascii=False))
        with patch("agentproject.memory.dream.complete", mock_complete):
            preview = await run_dream(self.settings, "project:v13", dry_run=True, force=True)
            self.assertEqual(preview["status"], "dry_run")
            self.assertEqual(len(preview["would_create"]), 3)
            self.assertEqual(len(preview["would_archive"]), 6)
            self.assertEqual(len(preview["conflicts"]), 2)
            self.assertEqual(len(preview["skipped"]), 1)

            # Dry run must not mutate DB
            with connect(self.db_path) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM dream_runs").fetchone()[0], 0)
                self.assertEqual(load_digests(self.settings, ("project:v13",)), "")

            # Now apply
            applied = await run_dream(self.settings, "project:v13", dry_run=False, force=True)
            self.assertEqual(applied["status"], "done")
            run_id = applied["run_id"]
            self.assertEqual(len(applied["created_ids"]), 3)
            self.assertEqual(len(applied["archived_ids"]), 6)
            self.assertEqual(len(applied["conflicts"]), 2)
            self.assertEqual(len(applied["skipped"]), 1)

        with connect(self.db_path) as db:
            after_active = {
                r["id"]: r["content"]
                for r in db.execute(
                    "SELECT m.id, m.content FROM current_memories m "
                    "JOIN memory_metadata md ON md.memory_id=m.id "
                    "WHERE m.status='active' AND md.scope='project:v13'"
                )
            }
            # 15 - 6 archived + 3 created = 12 active
            self.assertEqual(len(after_active), 12)
            self.assertIn("user-prot", after_active)
            self.assertIn("confirmed-prot", after_active)
            self.assertIn("extra-1", after_active)
            self.assertNotIn("exp-1", after_active)
            self.assertNotIn("noise-1", after_active)
            # Append-only memories table still retains all rows (16 seeded + 3 created)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 19)

        digest = load_digests(self.settings, ("user:universal", "project:v13"))
        self.assertIn("默认端口 8013", digest)
        self.assertEqual(len(list_dreams(self.settings, "project:v13")), 1)

        # Rollback restores exact pre-dream active set and clears digest
        rolled = rollback_dream(self.settings, run_id)
        self.assertEqual(rolled["status"], "rolled_back")
        self.assertEqual(len(rolled["deactivated_ids"]), 3)
        self.assertEqual(len(rolled["restored_ids"]), 6)

        with connect(self.db_path) as db:
            restored_active = {
                r["id"]: r["content"]
                for r in db.execute(
                    "SELECT m.id, m.content FROM current_memories m "
                    "JOIN memory_metadata md ON md.memory_id=m.id "
                    "WHERE m.status='active' AND md.scope='project:v13'"
                )
            }
        self.assertEqual(restored_active, before_active)
        self.assertEqual(load_digests(self.settings, ("project:v13",)), "")

    async def test_scheduled_dream_uses_separate_model(self):
        with connect(self.db_path) as db:
            _seed_note(db, "worker-note", "project", "待整理的后台测试笔记")
        settings = self.settings.model_copy(update={
            "memory_dream_model_id": "glm-5.3-flash", "memory_dream_min_raw_notes": 1,
            "glm_api_key": SecretStr("test-glm"), "glm_include_context": True,
            "deepseek_include_context": False,
        })
        planned = asyncio.Event()

        async def plan(_messages, model, **_kwargs):
            self.assertEqual(model.provider, "glm")
            planned.set()
            return '{"operations":[],"digest":"后台整理"}'

        with patch("agentproject.memory.dream.complete", AsyncMock(side_effect=plan)):
            task = asyncio.create_task(worker(settings))
            try:
                await asyncio.wait_for(planned.wait(), timeout=5)
                self.assertEqual(list_dreams(settings, "project:v13")[0]["model"], "glm-5.3-flash")
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    def test_should_dream_four_gates(self):
        # Empty DB -> insufficient material
        ok, reason = should_dream(self.settings, "project:v13")
        self.assertFalse(ok)
        self.assertEqual(reason, "insufficient_new_material")

        with connect(self.db_path) as db:
            for i in range(4):
                _seed_note(db, f"raw-{i}", "fact", f"raw note {i}")

        # Active task blocks dreaming
        ok, reason = should_dream(self.settings, "project:v13", active_tasks=1)
        self.assertFalse(ok)
        self.assertEqual(reason, "active_tasks")

        # Idle + enough raw notes -> ready
        ok, reason = should_dream(self.settings, "project:v13", active_tasks=0)
        self.assertTrue(ok)
        self.assertEqual(reason, "ready")

        # Running lock blocks dreaming
        with connect(self.db_path) as db:
            db.execute(
                "INSERT INTO dream_runs(id,scope,status,watermark_rowid,created_at) VALUES('r1','project:v13','running',0,?)",
                (now(),),
            )
        ok, reason = should_dream(self.settings, "project:v13")
        self.assertFalse(ok)
        self.assertEqual(reason, "already_running")

        # Recent done run blocks within interval
        with connect(self.db_path) as db:
            db.execute("DELETE FROM dream_runs")
            db.execute(
                "INSERT INTO dream_runs(id,scope,status,watermark_rowid,created_at,finished_at) VALUES('r2','project:v13','done',0,?,?)",
                (now(), now()),
            )
        ok, reason = should_dream(self.settings, "project:v13")
        self.assertFalse(ok)
        self.assertEqual(reason, "interval_not_elapsed")

        # Expired interval -> ready again
        old_stamp = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
        with connect(self.db_path) as db:
            db.execute("UPDATE dream_runs SET finished_at=? WHERE id='r2'", (old_stamp,))
        ok, reason = should_dream(self.settings, "project:v13")
        self.assertTrue(ok)

    async def test_agent_loop_injects_memory_digest_when_present(self):
        with connect(self.db_path) as db:
            db.execute(
                "INSERT INTO memory_digests(scope,digest_text,source_ids_json,dream_run_id,updated_at) "
                "VALUES('project:v13','[整理规则] 使用 port 8013','[]','d1',?)",
                (now(),),
            )
        model = AsyncMock(return_value={"role": "assistant", "content": "OK"})
        settings = self.settings.model_copy(update={"deepseek_include_context": True})
        with patch("agentproject.runtime.agent_loop.complete_tools", model):
            await agent.ainvoke({
                "query": "hello",
                "history": [],
                "candidates": [],
                "memory_scope": "project:v13",
                "settings": settings,
            }, config=settings.loop_graph_config())
        prompt_payload = json.loads(model.call_args.args[0][1]["content"])
        self.assertIn("使用 port 8013", prompt_payload["memory_digest"])

        # Without saved context, digest is omitted
        quiet = settings.model_copy(update={"deepseek_include_context": False})
        model.reset_mock()
        with patch("agentproject.runtime.agent_loop.complete_tools", model):
            await agent.ainvoke({
                "query": "hello",
                "history": [],
                "candidates": [],
                "memory_scope": "project:v13",
                "settings": quiet,
            }, config=quiet.loop_graph_config())
        quiet_payload = json.loads(model.call_args.args[0][1]["content"])
        self.assertNotIn("memory_digest", quiet_payload)

    def test_enqueue_runs_in_sqlite_mode_when_dream_enabled(self):
        with connect(self.db_path) as db:
            db.execute("INSERT INTO conversations VALUES('c1','t',?)", (now(),))
            db.execute("INSERT INTO messages VALUES('m1','c1','user','记住用 8013',?)", (now(),))
        disabled = self.settings.model_copy(update={"memory_dream_enabled": False, "memory_backend": "sqlite"})
        self.assertEqual(enqueue(disabled, "m1", "project:v13", "记住用 8013", [], []), "disabled")
        enabled = self.settings.model_copy(update={"memory_dream_enabled": True, "memory_backend": "sqlite"})
        self.assertEqual(enqueue(enabled, "m1", "project:v13", "记住用 8013", [], []), "queued")

    async def test_dream_isolates_project_scopes_filters_no_memory_and_blocks_disabled_cloud(self):
        with connect(self.db_path) as db:
            _seed_note(db, "pa-1", "project", "项目 A 使用端口 8101")
            db.execute("INSERT INTO conversations VALUES('ca','A',?)", (now(),))
            db.execute("INSERT INTO conversations VALUES('cb','B',?)", (now(),))
            db.execute("INSERT INTO conversations VALUES('cu','U',?)", (now(),))
            for idx, (cid, msg_id, resp_id, scope, text) in enumerate([
                ("ca", "ma-1", "ra-1", "project:A", "项目 A 修复启动脚本"),
                ("ca", "ma-priv", "ra-priv", "project:A", "不要记住：内部测试口令说明"),
                ("ca", "ma-sec", "ra-sec", "project:A", "api_key=dummy-test-credential-00000000"),
                ("cb", "mb-1", "rb-1", "project:B", "项目 B 机密需求"),
                ("cu", "mu-1", None, None, "未标注作用域的消息"),
            ], start=1):
                stamp = now()
                db.execute("INSERT INTO messages VALUES(?,?,?,?,?)", (msg_id, cid, "user", text, stamp))
                if resp_id and scope:
                    db.execute("INSERT INTO messages VALUES(?,?,?,?,?)", (resp_id, cid, "assistant", "ok", stamp))
                    db.execute(
                        "INSERT INTO workbench_runs VALUES(?,?,?)",
                        (resp_id, msg_id, json.dumps({"memory_scope": scope, "outcome": "completed"})),
                    )
            # Also add a memory_jobs-tagged message for project:A
            db.execute("INSERT INTO messages VALUES('ma-job','ca','user','项目 A 单元测试已通过',?)", (now(),))
            db.execute(
                "INSERT INTO memory_jobs(id,scope,context_json,status) VALUES('ma-job','project:A','{}','done')"
            )

        # When cloud history sharing is disabled, remote DeepSeek dreaming must be blocked
        blocked_settings = self.settings.model_copy(update={"deepseek_include_context": False})
        ok, gate_reason = should_dream(blocked_settings, "project:A")
        self.assertFalse(ok)
        self.assertEqual(gate_reason, "cloud_context_disabled")
        mock_complete = AsyncMock(return_value='{"operations":[],"digest":""}')
        with patch("agentproject.memory.dream.complete", mock_complete):
            blocked = await run_dream(blocked_settings, "project:A", force=True)
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["reason"], "cloud_context_disabled")
        mock_complete.assert_not_called()

        # When enabled, packet for project:A must contain ONLY non-private project:A messages
        packet_a = gather_scope_packet(self.settings, "project:A")
        queries_a = [item["query"] for item in packet_a["recent_runs"]]
        self.assertEqual(queries_a, ["项目 A 修复启动脚本", "项目 A 单元测试已通过"])

        packet_b = gather_scope_packet(self.settings, "project:B")
        self.assertEqual([item["query"] for item in packet_b["recent_runs"]], ["项目 B 机密需求"])

    async def test_digest_invalidated_on_archive_correction_and_read_time_staleness(self):
        with connect(self.db_path) as db:
            _seed_note(db, "p1", "project", "端口 8013")
            _seed_note(db, "p2", "project", "旧端口 8000")
            _seed_note(db, "p3", "project", "测试用 unittest")

        plan_json = json.dumps({
            "operations": [
                {"op": "archive", "memory_id": "p2", "reason": "过时"},
            ],
            "digest": "- [project] 端口 8013，测试用 unittest",
        }, ensure_ascii=False)
        with patch("agentproject.memory.dream.complete", AsyncMock(return_value=plan_json)):
            res = await run_dream(self.settings, "project:v13", force=True)
        self.assertEqual(res["status"], "done")
        self.assertIn("端口 8013", load_digests(self.settings, ("project:v13",)))

        # 1. Archiving a referenced note invalidates the digest immediately and prevents loop injection
        self.assertIsNotNone(change_status(self.db_path, "p1", "archived"))
        self.assertEqual(load_digests(self.settings, ("project:v13",)), "")
        loop_model = AsyncMock(return_value={"role": "assistant", "content": "OK"})
        with patch("agentproject.runtime.agent_loop.complete_tools", loop_model):
            await agent.ainvoke({
                "query": "端口是多少",
                "history": [],
                "candidates": [],
                "memory_scope": "project:v13",
                "settings": self.settings,
            }, config=self.settings.loop_graph_config())
        payload = json.loads(loop_model.call_args.args[0][1]["content"])
        self.assertNotIn("memory_digest", payload)

        # 2. Re-dream, then revise p3 via API PATCH -> invalidates digest
        empty_plan = json.dumps({"operations": [], "digest": "- [project] 测试用 unittest"}, ensure_ascii=False)
        with patch("agentproject.memory.dream.complete", AsyncMock(return_value=empty_plan)):
            await run_dream(self.settings, "project:v13", force=True)
        self.assertIn("unittest", load_digests(self.settings, ("project:v13",)))

        from agentproject.main import app

        with patch("agentproject.main.get_settings", return_value=self.settings), TestClient(app) as client:
            patched = client.patch("/api/memories/p3", json={"kind": "project", "content": "测试用 pytest", "scope": "project:v13"})
            self.assertEqual(patched.status_code, 200)
        self.assertEqual(load_digests(self.settings, ("project:v13",)), "")

        # 3. Re-dream, then archive out-of-band in SQL -> read-time verification detects staleness & cleans up
        with patch("agentproject.memory.dream.complete", AsyncMock(return_value=empty_plan)):
            await run_dream(self.settings, "project:v13", force=True)
        self.assertIn("unittest", load_digests(self.settings, ("project:v13",)))
        with connect(self.db_path) as db:
            db.execute(
                "INSERT INTO memory_revisions(memory_id,old_content,new_content,reason,created_at) "
                "VALUES('p3','测试用 pytest','测试用 pytest','user-archived',?)",
                (now(),),
            )
        self.assertEqual(load_digests(self.settings, ("project:v13",)), "")
        with connect(self.db_path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memory_digests WHERE scope='project:v13'").fetchone()[0], 0)


class DreamApiTests(TestCase):
    def test_dream_model_default_persisted_setting_and_request_override(self):
        from agentproject.main import app

        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "models.sqlite3"
            initialize(db_path)
            with connect(db_path) as db:
                _seed_note(db, "model-note", "project", "需要整理的测试笔记")
            settings = Settings(
                _env_file=None, database_path=db_path, active_model="glm",
                glm_api_key="test-glm", glm_include_context=True,
                deepseek_api_key="test-deepseek", deepseek_include_context=True,
                model="local-test-model", memory_backend="sqlite", log_enabled=False,
            )
            complete = AsyncMock(return_value='{"operations":[],"digest":""}')
            payload = {"scope": "project:v13", "dry_run": True}
            with (
                patch("agentproject.main.get_settings", return_value=settings) as settings_source,
                patch("agentproject.memory.dream.complete", complete),
                TestClient(app) as client,
            ):
                default = client.post("/api/memory/dream", json=payload).raise_for_status().json()
                self.assertEqual(default["model"], settings.for_model().model)
                self.assertEqual(complete.await_args.args[1].provider, "glm")
                separate = settings.model_copy(update={"memory_dream_model_id": "deepseek-v4-pro"})
                settings_source.return_value = separate
                overridden = client.post("/api/memory/dream", json=payload).raise_for_status().json()
                self.assertEqual(overridden["model"], "deepseek-v4-pro")
                self.assertEqual(separate.for_model().provider, "glm")
                explicit = client.post("/api/memory/dream", json={**payload, "model_id": "lm_studio"})
                self.assertEqual(explicit.raise_for_status().json()["model"], "local-test-model")
                complete.reset_mock()
                settings_source.return_value = settings.model_copy(update={
                    "memory_dream_model_id": "deepseek-flash", "deepseek_include_context": False,
                })
                blocked = client.post("/api/memory/dream", json=payload).raise_for_status().json()
                self.assertEqual((blocked["status"], blocked["reason"]),
                                 ("blocked", "cloud_context_disabled"))
                settings_source.return_value = settings.model_copy(update={"memory_dream_model_id": "missing"})
                missing = client.post("/api/memory/dream", json=payload)
                self.assertEqual(missing.status_code, 503)
                complete.assert_not_awaited()

    def test_dream_api_endpoints(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "api.sqlite3"
            initialize(db_path)
            with connect(db_path) as db:
                _seed_note(db, "a1", "project", "旧记录 1")
                _seed_note(db, "a2", "project", "旧记录 2")

            settings = Settings(
                _env_file=None,
                provider="deepseek",
                api_key="dummy",
                deepseek_include_context=True,
                database_path=db_path,
                log_enabled=False,
                memory_backend="sqlite",
                memory_dream_enabled=True,
            )
            plan_json = json.dumps({
                "operations": [{
                    "op": "merge",
                    "source_ids": ["a1", "a2"],
                    "kind": "project",
                    "content": "合并后的规范记录",
                    "reason": "去重",
                }],
                "digest": "- [project] 合并后的规范记录",
            }, ensure_ascii=False)

            from agentproject.main import app

            with (
                patch("agentproject.main.get_settings", return_value=settings),
                patch("agentproject.memory.dream.complete", AsyncMock(return_value=plan_json)),
                TestClient(app) as client,
            ):
                dry = client.post("/api/memory/dream", json={"scope": "project:v13", "dry_run": True})
                self.assertEqual(dry.status_code, 200)
                self.assertEqual(dry.json()["status"], "dry_run")

                done = client.post("/api/memory/dream", json={"scope": "project:v13", "dry_run": False})
                self.assertEqual(done.status_code, 200)
                run_id = done.json()["run_id"]
                self.assertEqual(len(done.json()["created_ids"]), 1)

                listed = client.get("/api/memory/dreams", params={"scope": "project:v13"})
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(listed.json()[0]["id"], run_id)

                rolled = client.post(f"/api/memory/dreams/{run_id}/rollback")
                self.assertEqual(rolled.status_code, 200)
                self.assertEqual(rolled.json()["status"], "rolled_back")

                again = client.post(f"/api/memory/dreams/{run_id}/rollback")
                self.assertEqual(again.status_code, 409)
