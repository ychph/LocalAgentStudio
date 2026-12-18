import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentproject.config import Settings
from agentproject.memory.engine import sync_index
from agentproject.memory.long_term import enqueue, process_one, recall
from agentproject.runtime.agent import agent
from agentproject.runtime.agent_loop import agent as current_agent
from agentproject.storage.db import connect, initialize


class FakeIndex:
    def __init__(self):
        self.items = {}

    def add(self, row):
        self.items[row["id"]] = dict(row)
        return row["id"]

    def update(self, key, content):
        self.items[key]["content"] = content

    def delete(self, key):
        self.items.pop(key)

    def search(self, query, scopes, limit):
        return [{"id": k, "metadata": {"ledger_id": k}, "score": .93}
                for k, item in self.items.items() if item["scope"] in scopes
                and any(term.lower() in item["content"].lower()
                        for term in ("SQLite", "PostgreSQL", "pytest", "plain text", "markdown", "SyntaxError")
                        if term.lower() in query.lower())]


class LongTermMemoryTests(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = Settings(_env_file=None, memory_backend="mem0", log_enabled=False,
                          database_path=Path(tmp.name) / "agent.sqlite3")
        initialize(self.s.database_path)
        self.index = FakeIndex()
        for name in ("engine", "long_term"):
            p = patch(f"agentproject.memory.{name}.get_index", return_value=self.index)
            p.start()
            self.addCleanup(p.stop)
        with connect(self.s.database_path) as db:
            db.executemany("INSERT INTO conversations VALUES(?,?,'2026-01-01')",
                           [("old", "First"), ("new", "Second")])

    def queue(self, msg_id, query, scope="user:universal", receipts=None):
        with connect(self.s.database_path) as db:
            db.execute("INSERT INTO messages VALUES(?,'old','user',?,'2026-01-01')", (msg_id, query))
        return enqueue(self.s, msg_id, scope, query, receipts or [], [])

    def candidates(self):
        with connect(self.s.database_path) as db:
            rows = db.execute("""SELECT m.*,md.scope FROM current_memories m
                JOIN memory_metadata md ON md.memory_id=m.id WHERE m.status='active'""")
            return [{**dict(r), "owner": "local", "scopes": [r["scope"]],
                     "origin": "confirmed_correction" if r["updated_at"] != r["created_at"] else "manual"}
                    for r in rows]

    async def test_preference_project_correction_and_new_conversation(self):
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock) as model:
            model.side_effect = [
                '{"kind":"preference","replacement":""}', '{"kind":"project","replacement":""}',
            ]
            self.assertEqual(self.queue("p", "Remember that I prefer Markdown reports"), "queued")
            await process_one(self.s)
            self.queue("q", "Remember that project storage is SQLite")
            await process_one(self.s)
            self.assertEqual(model.await_count, 2)
            self.assertEqual(sync_index(self.s), 2)
            self.assertEqual(sync_index(self.s), 0)
            notes = self.candidates()
            self.assertIn("Markdown", recall(self.s, "My preferred markdown format?", "user:universal", "new", notes)[0]["content"])
            self.assertIn("SQLite", recall(self.s, "Previous project SQLite?", "user:universal", "new", notes)[0]["content"])
            self.assertEqual(recall(self.s, "Previous project SQLite?", "project:other", "new", notes), [])
            self.assertEqual(recall(self.s, "你好", "user:universal", "new", notes), [])
            self.assertEqual(recall(self.s, "What is the repository's orbit period?", "user:universal", "new", notes), [])
            preference = next(n for n in notes if n["kind"] == "preference")
            model.side_effect = None
            model.return_value = json.dumps({"kind": "preference", "replacement": preference["id"]})
            self.queue("r", "Correction: I prefer plain text reports instead of Markdown")
            await process_one(self.s)
            self.assertEqual(sync_index(self.s), 1)
            self.assertIn("plain text", recall(self.s, "My preferred plain text format?", "user:universal",
                                              "new", self.candidates())[0]["content"])
            with connect(self.s.database_path) as db:
                revision = db.execute("SELECT previous_content FROM knowledge").fetchone()
                self.assertIn("Markdown", revision[0])

    async def test_failure_receipt_is_learned_and_available_in_graph(self):
        rows = [{"tool": "run_python", "action_id": "a", "status": "failed",
                 "stderr": "SyntaxError: invalid syntax", "evidence": False},
                {"tool": "run_python", "action_id": "b", "status": "ok", "evidence": True}]
        self.assertEqual(self.queue("f", "Calculate a sum", receipts=rows), "queued")
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock) as memory_model:
            await process_one(self.s)
            memory_model.assert_not_awaited()
        sync_index(self.s)
        query = "上次 Python 为什么有 SyntaxError？"
        with patch("agentproject.runtime.agent.complete", new_callable=AsyncMock) as model:
            model.return_value = '{"kind":"ANSWER","answer":"旧回执有语法错误。"}'
            response = await agent.ainvoke({"settings": self.s, "query": query,
                                           "conversation_id": "new", "history": [],
                                           "candidates": self.candidates()})
        self.assertEqual(model.await_count, 1)
        self.assertIn("SyntaxError", response["memories"][0]["content"])
        self.assertIn("saved_notes", str(model.call_args.args[0]))
        self.assertEqual(self.queue("s", "Calculate a sum", receipts=rows[-1:]), "queued")
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock,
                   return_value='{"kind":"skip","conflict":false}'):
            await process_one(self.s)
        self.assertEqual(len(self.candidates()), 1)

    async def test_implicit_user_preference_survives_reopen_and_is_recalled(self):
        text = "我平时给同事的技术报告都用 Markdown。"
        self.assertEqual(self.queue("implicit", text), "queued")
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock,
                   return_value='{"kind":"preference","conflict":false}') as classifier:
            await process_one(self.s)
        classifier.assert_awaited_once()
        notes = self.candidates()
        self.assertEqual([(n["content"], n["source_message_id"]) for n in notes], [(text, "implicit")])
        self.assertEqual(recall(self.s, "技术报告用 Markdown？", "user:universal", "new",
                                notes, mode="preview")[0]["content"], text)
        self.queue("conflict", "我平时的技术报告改用纯文本。")
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock,
                   return_value='{"kind":"preference","conflict":true}'):
            await process_one(self.s)
        with connect(self.s.database_path) as db:
            self.assertEqual(db.execute("SELECT status FROM memory_jobs WHERE id='conflict'").fetchone()[0],
                             "needs_review")
        self.assertEqual(len(self.candidates()), 1)

    async def test_implicit_capture_respects_opt_out_and_remote_configuration(self):
        self.assertEqual(self.queue("private", "不要记录这条：我喜欢纯文本。"), "skipped")
        remote = self.s.model_copy(update={"memory_llm_url": "https://example.com/v1"})
        self.assertEqual(enqueue(remote, "private", "user:universal", "我喜欢纯文本。", [], []), "skipped")

    async def test_output_limit_experience_records_observed_limits_and_response_retry(self):
        text = "Implement a local application"
        with connect(self.s.database_path) as db:
            db.execute("INSERT INTO messages VALUES('limit','old','user',?,'2026-01-01')", (text,))
        attempts = [{"call_id": "first", "finish_reason": "length", "max_output_tokens": 1536},
                    {"call_id": "retry", "finish_reason": "tool_calls", "max_output_tokens": 8192}]
        enqueue(self.s, "limit", "project:v13", text, [], [], outcome="partial",
                model_trace=[{"attempts": attempts}])
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock) as classifier:
            await process_one(self.s)
        classifier.assert_not_awaited()
        with connect(self.s.database_path) as db:
            row = db.execute("SELECT m.content,p.detail_json FROM memories m "
                             "JOIN memory_provenance p ON p.memory_id=m.id").fetchone()
        self.assertIn("1536 Token", row["content"])
        self.assertIn("8192 Token", row["content"])
        detail = json.loads(row["detail_json"])
        self.assertEqual(detail["verification_status"], "verified_response")
        self.assertEqual(detail["model_response"]["retry_call_id"], "retry")

    async def test_implicit_experience_requires_verified_workflow(self):
        text = "修正测试环境的初始化流程并验证结果。"
        self.queue("unsupported", text)
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock,
                   return_value='{"kind":"experience","conflict":false}'):
            await process_one(self.s)
            self.assertEqual(self.candidates(), [])
            with connect(self.s.database_path) as db:
                db.execute("INSERT INTO messages VALUES('verified','old','user',?,'2026-01-01')", (text,))
            steps = [{"tool": "apply_patch", "action_id": "patch", "status": "ok", "evidence": True,
                      "id": 1, "revision": 1, "changes": [{"path": "app/startup.py"}]},
                     {"tool": "run_command", "action_id": "test", "command_key": "test", "status": "ok",
                      "id": 2, "revision": 1, "evidence": True, "exit_code": 0, "verification": "test",
                      "program": "python", "argv": ["-m", "pytest", "tests/test_startup.py"]}]
            with connect(self.s.database_path) as db:
                db.execute("INSERT INTO messages VALUES('stale','old','user',?,'2026-01-01')", (text,))
            stale = [*steps, {**steps[0], "id": 3, "revision": 2}]
            enqueue(self.s, "stale", "project:v13", text, stale, [], outcome="completed")
            await process_one(self.s)
            self.assertEqual(self.candidates(), [])
            self.assertEqual(enqueue(self.s, "verified", "project:v13", text, steps, [],
                                     outcome="completed"), "queued")
            await process_one(self.s)
        self.assertEqual([n["kind"] for n in self.candidates()], ["experience"])
        self.assertIn("python -m pytest tests/test_startup.py", self.candidates()[0]["content"])
        with connect(self.s.database_path) as db:
            detail = json.loads(db.execute("SELECT detail_json FROM memory_provenance").fetchone()[0])
        self.assertEqual([step["action_id"] for step in detail["verified_steps"]], ["patch", "test"])
        self.assertEqual([step["receipt_id"] for step in detail["verified_steps"]], [1, 2])
        self.assertEqual(detail["verification_status"], "verified_workflow")
        self.assertEqual(detail["trigger"], text)

    async def test_failures_isolate_queue_and_fall_back_when_index_is_down(self):
        self.queue("p", "Remember that I prefer Markdown reports")
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock,
                   return_value='{"kind":"preference","replacement":""}'):
            await process_one(self.s)
        sync_index(self.s)
        self.queue("bad", "Remember the project uses pytest")
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock,
                   side_effect=RuntimeError("DO NOT LOG")):
            await process_one(self.s)
        with connect(self.s.database_path) as db:
            job = db.execute("SELECT status,error FROM memory_jobs WHERE id='bad'").fetchone()
            self.assertEqual(tuple(job), ("queued", "RuntimeError"))
        with patch.object(self.index, "search", side_effect=OSError):
            self.assertTrue(recall(self.s, "Previous preference Markdown reports?", "user:universal",
                                   "new", self.candidates()))
        self.assertEqual(self.queue("secret", "Remember token: PRIVATE"), "skipped")

    async def test_two_failures_trigger_one_retry_recall(self):
        query = "Run a Python script that prints a number."
        sources = ["print(0)", "print(1)", "print(2)"]
        replies = [json.dumps({"kind": "ACT", "tool": "run_python", "filename": "run.py", "source": src})
                   for src in sources]
        replies.append('{"kind":"ANSWER","answer":"输出 2。"}')
        failed = {"status": "failed", "stderr": "SyntaxError", "stdout": ""}
        ok = {"status": "ok", "exit_code": 0, "stdout": "2", "path": "run.py"}
        note = {"id": "learned", "content": "Previously, the explicit loop worked."}
        with (patch("agentproject.runtime.agent.complete", new_callable=AsyncMock,
                    side_effect=replies) as model,
              patch("agentproject.runtime.agent.dispatch", new_callable=AsyncMock,
                    side_effect=[(failed, {}), (failed, {}), (ok, {})]),
              patch("agentproject.runtime.agent.recall", side_effect=[[], [note]]) as lookup):
            result = await agent.ainvoke({"settings": self.s, "query": query, "history": [], "candidates": []})
        self.assertEqual(lookup.call_count, 2)
        self.assertEqual(lookup.call_args.kwargs["error"], "SyntaxError")
        self.assertIn("explicit loop worked", str(model.call_args.args[0]))
        self.assertEqual(result["goal_status"], "steps_executed")

    async def test_current_loop_queries_memory_in_scope_without_using_it_as_evidence(self):
        self.queue("project-note", "项目约定：V13 测试使用 pytest", scope="project:v13")
        self.queue("other-note", "项目约定：其他项目使用 pytest", scope="project:other")
        with patch("agentproject.memory.long_term.complete", new_callable=AsyncMock,
                   return_value='{"kind":"project","replacement":""}'):
            await process_one(self.s)
            await process_one(self.s)
        sync_index(self.s)
        inputs = {"settings": self.s, "query": "测试用什么？", "history": [],
                  "conversation_id": "new", "candidates": self.candidates()}
        responses = [
            '{"tool":"search_memory","arguments":{"query":"pytest"}}',
            '{"answer":"V13 使用 pytest。"}',
        ]
        with (patch("agentproject.runtime.agent_loop.complete", new_callable=AsyncMock, side_effect=responses) as model,
              patch.object(self.index, "search", wraps=self.index.search) as vector):
            result = await current_agent.ainvoke(inputs)
        vector.assert_called_once()
        self.assertIn("search_memory", model.await_args_list[0].args[0][0]["content"])
        self.assertNotIn("其他项目", str(model.await_args_list))
        self.assertEqual([note["source_message_id"] for note in result["memories"]], ["project-note"])
        self.assertFalse(result["tool_runs"][0]["evidence"])
        self.assertEqual(result["outcome"], "chat")

    async def test_cloud_memory_opt_out_disables_preview_and_search(self):
        inputs = {"settings": self.s.model_copy(update={"provider": "glm", "tool_protocol": "structured"}),
                  "query": "What was my preference?", "history": [], "candidates": [
                      {"id": "secret-note", "content": "Private preference", "owner": "local"}
                  ]}
        with patch("agentproject.runtime.agent_loop.complete", new_callable=AsyncMock, side_effect=[
            '{"tool":"search_memory","arguments":{"query":"preference"}}', '{"answer":"Unavailable."}',
        ]) as model:
            result = await current_agent.ainvoke(inputs)
        self.assertNotIn("search_memory", model.await_args_list[0].args[0][0]["content"])
        self.assertNotIn("Private preference", str(model.await_args_list))
        self.assertEqual(result["memories"], [])
        self.assertEqual(result["tool_runs"][0]["failure_kind"], "permission")

    async def test_current_loop_recalls_matching_failure_without_a_tool_call(self):
        self.queue("failure", "Calculate a sum", scope="project:v13", receipts=[
            {"tool": "run_python", "action_id": "old", "status": "failed", "stderr": "SyntaxError: invalid syntax"},
        ])
        self.queue("unrelated", "Calculate a sum", scope="project:other", receipts=[
            {"tool": "run_python", "action_id": "other", "status": "failed", "stderr": "SyntaxError: invalid syntax"},
        ])
        await process_one(self.s)
        await process_one(self.s)
        inputs = {"settings": self.s, "query": "Compute seven.", "history": [],
                  "conversation_id": "new", "candidates": self.candidates()}
        failed = {"status": "failed", "stderr": "SyntaxError: invalid syntax"}
        actions = [
            '{"tool":"run_python","arguments":{"filename":"eval.py","source":"print("}}',
            '{"tool":"run_python","arguments":{"filename":"eval.py","source":"print(\\n"}}',
            '{"answer":"Could not compute."}',
            '{"answer":"Could not compute."}',
        ]
        with (patch("agentproject.runtime.agent_loop.complete", new_callable=AsyncMock, side_effect=actions) as model,
              patch("agentproject.runtime.agent_loop.execute", new_callable=AsyncMock, return_value=failed),
              patch("agentproject.runtime.agent_loop.recall", wraps=recall) as lookup):
            result = await current_agent.ainvoke(inputs)
        self.assertNotIn("related_failure_experiences", str(model.await_args_list[0]))
        self.assertIn("related_failure_experiences", str(model.await_args_list[1]))
        self.assertEqual([n["source_message_id"] for n in result["memories"]], ["failure"])
        self.assertEqual([c.kwargs["mode"] for c in lookup.call_args_list], ["preview", "failure"])
        self.assertTrue(all(not row["evidence"] for row in result["tool_runs"]))

    async def test_development_experience_uses_final_result_of_the_same_command(self):
        def receipt(action, key, code, revision=0):
            return {"tool": "run_command", "action_id": action, "command_key": key,
                    "verification": "test", "exit_code": code, "status": "failed" if code else "ok",
                    "stderr": "AssertionError: wrong type\nFAILED (failures=1)" if code else "",
                    "evidence": code == 0, "revision": revision}

        self.queue("unrecovered", "Check totals", receipts=[
            receipt("a", "totals", 1), receipt("b", "other", 0),
            receipt("c", "totals", 0), receipt("d", "totals", 1),
        ])
        self.queue("recovered", "Check totals", receipts=[
            receipt("e", "totals", 1),
            {"tool": "write_file", "action_id": "fix", "id": 2, "status": "ok", "evidence": True,
             "revision": 1, "changes": [{"path": "totals.py"}]},
            receipt("f", "other", 0, 1), receipt("g", "totals", 0, 1),
        ])
        await process_one(self.s)
        await process_one(self.s)
        with connect(self.s.database_path) as db:
            rows = {row["source_message_id"]: (row["content"], json.loads(row["detail_json"])) for row in db.execute(
                "SELECT m.source_message_id,m.content,p.detail_json FROM memories m "
                "JOIN memory_provenance p ON p.memory_id=m.id WHERE m.kind='experience'"
            )}
        self.assertIn("未验证修复", rows["unrecovered"][0])
        self.assertIn("AssertionError: wrong type", rows["recovered"][0])
        self.assertIn("totals.py", rows["recovered"][0])
        self.assertEqual(rows["recovered"][1]["later_action"], "g")
        self.assertEqual(rows["recovered"][1]["verification_status"], "verified_retest")
        self.assertEqual(rows["recovered"][1]["intervening_edits"][0]["receipt_id"], 2)
