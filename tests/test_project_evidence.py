import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from agentproject.config import Settings
from agentproject.memory.long_term import recall
from agentproject.permissions import PermissionManager
from agentproject.runtime.agent_loop import agent, context, project_verification_issue, recovery_context
from agentproject.runtime.project_evidence import acceptance_state, recovery_location, repair_excerpt


class ProjectEvidenceTests(TestCase):
    def setUp(self):
        self.root = str(Path.cwd())
        self.check = {"label": "业务", "program": "python", "args": ["-m", "unittest"]}
        self.state = {"require_project_verification": True, "workdir": self.root,
                      "settings": Settings(_env_file=None), "acceptance_checks": [self.check], "revision": 2}

    def test_only_matching_command_in_current_directory_and_revision_covers_item(self):
        row = {"id": 1, "tool": "run_command", "verification": "test", "status": "ok", "cwd": self.root,
               "program": "python", "argv": self.check["args"], "revision": 2, "evidence": True, "exit_code": 0}
        for change, expected in (({"cwd": "another"}, "pending"), ({"argv": ["--version"]}, "pending"),
                                 ({"status": "failed"}, "failed"), ({"revision": 1}, "needs_retest"), ({}, "passed")):
            with self.subTest(change=change):
                state = {**self.state, "receipts": [row | change]}
                self.assertEqual(acceptance_state(state)[0]["status"], expected)
                self.assertEqual(bool(project_verification_issue(state)), expected != "passed")

    def test_failure_retains_line_until_edit_and_can_continue_next_turn(self):
        rows = [{"id": 1, "tool": "run_command", "status": "failed", "verification": "test",
                 "command_key": "c", "revision": 2, "cwd": self.root, "stderr": 'File "other.py", line 19\nSyntaxError'},
                {"id": 2, "tool": "read_file", "status": "ok", "path": "other.py", "file_read_key": "other.py",
                 "start_line": 16, "stdout": "16\n17\n18\nbad\n20\n21\n22", "file_read_version": 0},
                {"id": 3, "tool": "list_files", "status": "ok"}]
        state = {**self.state, "receipts": rows}
        issues = recovery_context(rows, project=True)
        excerpt = repair_excerpt(state, issues)
        self.assertEqual((excerpt["start_line"], excerpt["source"]), (17, "17\n18\nbad\n20\n21"))
        location = recovery_location(state, issues)
        self.assertEqual(location["line"], 19)
        self.assertFalse(repair_excerpt(state | {"file_revisions": {"other.py": 3}}, issues))
        state.update(previous_task={"location": location}, receipts=rows[1:])
        self.assertEqual(repair_excerpt(state, [])["source"], excerpt["source"])
        self.assertFalse(repair_excerpt(state | {"receipts": rows}, []))

    def test_same_read_then_unrelated_action_against_three_context_builders(self):
        rows = [{"id": 1, "tool": "read_file", "status": "ok", "path": "module.py", "start_line": 31,
                 "stdout": "setup\nunique_broken_line\nend", "file_read_key": "module.py",
                 "file_read_version": 0, "read_span": [500, 528]},
                {"id": 2, "tool": "list_files", "status": "ok", "stdout": "module.py"}]
        for version in ("v1", "v2", "v3"):
            with self.subTest(version=version):
                state = {**self.state, "query": "continue", "history": [], "candidates": [], "receipts": rows,
                         "previous_task": {"location": {"path": "module.py", "line": 32}},
                         "settings": self.state["settings"].model_copy(update={"loop_version": version})}
                messages, _ = context(state, native=False)
                self.assertEqual("unique_broken_line" in messages[1]["content"], version != "v1")

    def test_http_assertion_is_paired_with_observed_implementation_in_worker_packets(self):
        def read(number, path, source):
            return dict(id=number, tool="read_file", status="ok", path=path, file_read_key=path,
                        file_read_version=0, stdout=source, start_line=1)
        rows = [read(1, "api.py", 'from shelf import retire\n@router.delete("/bins/{key}")\n'
                                  'def remove(key):\n    return retire(key)'),
                read(2, "shelf.py", 'def retire(key):\n    return 204'),
                {"id": 3, "tool": "run_command", "verification": "test", "command_key": "t", "revision": 2,
                 "status": "failed", "exit_code": 1, "cwd": self.root,
                 "stderr": '  File "test_web.py", line 12, in test_empty\n    self.assertTrue(ok)\n',
                 "stderr_tail": '  File "test_web.py", line 19, in test_missing\n'
                                '    self.assertEqual(404, client.delete("/bins/7").status_code)\n'
                                'AssertionError: 404 != 204\n\nFAILED (failures=2)\n'},
                {"id": 4, "tool": "list_files", "status": "ok"}]
        for version in ("v2", "v3", "v4"):
            settings = self.state["settings"].model_copy(update={"provider": "deepseek", "loop_version": version})
            state = self.state | dict(settings=settings, receipts=rows, history=[], candidates=[], query="修复")
            messages, _ = context(state, native=True)
            packet = json.loads(messages[-1]["content"].split("。", 2)[-1])
            evidence = packet["repair_sources"][0] if version == "v4" else packet["repair_source"]
            self.assertEqual((evidence["issue"], evidence["receipt"], evidence["path"]), (3, 2, "shelf.py"))
            self.assertEqual((evidence["expected"], evidence["actual"]), ("404", "204"))
            self.assertEqual(evidence["via"]["receipt"], 1)
            issues = recovery_context(rows, project=True)
            self.assertEqual(recovery_location(state, issues)["path"], "shelf.py")
            stale = repair_excerpt(state | {"file_revisions": {"shelf.py": 3}}, issues)
            self.assertEqual((stale["lookup"], stale["path"]), ("retire", "api.py"))
            self.assertNotIn("return 204", stale["source"])
            unrelated = [rows[0], {**rows[1], "path": "unrelated.py", "file_read_key": "unrelated.py"}, *rows[2:]]
            self.assertEqual(repair_excerpt(state | {"receipts": unrelated}, issues)["path"], "api.py")
            unseen = repair_excerpt(state | {"receipts": rows[2:]}, issues)
            self.assertEqual(unseen["lookup"], "DELETE /bins/7")
            self.assertNotIn("source", unseen)
            edited = rows + [{"id": 5, "tool": "apply_patch", "status": "ok", "path": "shelf.py", "revision": 3,
                              "changes": [{"path": "shelf.py", "operation": "modified"}]}]
            self.assertFalse(repair_excerpt(state | {"receipts": edited}, recovery_context(edited, project=True)))

    def test_pytest_failure_and_ambiguous_definition(self):
        failure = {"id": 1, "tool": "run_command", "status": "failed", "verification": "test", "command_key": "t",
                   "revision": 0, "stdout": '>   assert convert(9) == 18\nE   assert 10 == 18\n'}
        rows = [failure]
        issues = recovery_context(rows, project=True)
        for path in ("a.py", "b.py"):
            rows.append(dict(id=len(rows) + 1, tool="read_file", status="ok", path=path, file_read_key=path,
                             file_read_version=0, start_line=20, stdout="def convert(n):\n    return n + 1"))
            evidence = repair_excerpt(self.state | {"receipts": rows}, issues)
            self.assertEqual((evidence["lookup"], evidence["actual"], evidence["expected"]), ("convert", "10", "18"))
            self.assertEqual(evidence.get("path"), "a.py" if path == "a.py" else None)
        passed = rows + [dict(failure, id=4, status="ok", exit_code=0, evidence=True, stdout="1 passed")]
        self.assertFalse(repair_excerpt(self.state | {"receipts": passed}, recovery_context(passed, project=True)))

    def test_unverified_experience_stays_searchable_without_automatic_recall(self):
        note = {"id": "n", "status": "active", "kind": "experience", "owner": "local",
                "scope": "user:universal", "scopes": ["user:universal"],
                "content": "sqlite failed", "experience_status": "unverified"}
        settings = self.state["settings"].model_copy(update={"memory_backend": "sqlite"})
        for mode, expected in (("failure", False), ("preview", False), ("search", True)):
            with self.subTest(mode=mode):
                result = recall(settings, "sqlite failed", "user:universal", None, [note], error="sqlite failed", mode=mode)
                self.assertEqual(bool(result), expected)


class ReviewFlowTests(IsolatedAsyncioTestCase):
    async def exercise(self, response, cap=4):
        with TemporaryDirectory() as folder:
            settings = Settings(_env_file=None, provider="glm", api_key="dummy", loop_version="v3",
                                permission_max_mode="full-access", permission_admin_token="admin",
                                loop_max_model_calls=cap, log_enabled=False)
            permissions = PermissionManager()
            grant = permissions.change(settings, "test", "full-access", None, "admin")
            permission = permissions.start(settings, "test", "full-access", folder, grant.token)
            worker = AsyncMock(return_value={"role": "assistant", "content": "完成。"})
            reviewer = AsyncMock(return_value=json.dumps(response))
            with patch("agentproject.runtime.agent_loop.complete_tools", worker), patch("agentproject.runtime.agent_loop.complete", reviewer):
                result = await agent.ainvoke({"query": "验证项目", "settings": settings, "history": [], "candidates": [],
                    "require_project_verification": True, "permission": permission, "workdir": folder,
                    "acceptance_checks": [{"label": "运行 Python", "program": "python", "args": ["--version"]}]},
                    config=settings.loop_graph_config())
            return result, reviewer.await_count

    async def test_review_selects_declared_check_and_real_tool_produces_receipt(self):
        result, reviews = await self.exercise({"suggestion": "验收缺回执", "check": 1})
        self.assertEqual(reviews, 1)
        self.assertEqual(result["acceptance"][0]["status"], "passed")
        self.assertEqual([r["tool"] for r in result["tool_runs"]], ["run_command"])
        self.assertEqual(sum(e["stage"] == "review" for e in result["trace"]), 1)

    async def test_review_cannot_invent_command_or_exhaust_last_worker_call(self):
        for response, cap, expected in (({"suggestion": "执行另一条", "check": 99}, 4, 1),
                                        ({"suggestion": "检查", "check": 1}, 2, 0)):
            result, reviews = await self.exercise(response, cap)
            self.assertEqual(reviews, expected)
            self.assertEqual(result["acceptance"][0]["status"], "pending")
            self.assertFalse(result["tool_runs"])
