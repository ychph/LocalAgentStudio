import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentproject.config import Settings
from agentproject.runtime.phase1_agent import agent, repair_source
from agentproject.tools.workspace import execute


class PhaseOneTests(IsolatedAsyncioTestCase):
    def test_repair_does_not_modify_escapes_inside_string_literals(self):
        source = r'label = "a\nb"\nprint(label)'
        self.assertEqual(repair_source(source), 'label = "a\\nb"\nprint(label)')
        self.assertEqual(repair_source(r'print("a\nb")'), r'print("a\nb")')

    async def invoke(self, responses, *, query="test", history=None):
        model = AsyncMock(side_effect=responses)
        with patch("agentproject.runtime.phase1_agent.complete", model):
            result = await agent.ainvoke({
                "query": query, "history": history or [], "candidates": [],
                "settings": Settings(log_enabled=False),
            })
        return result, model

    async def test_single_and_four_real_scripts(self):
        for expected, expressions in [
            (["42"], ["6 * 7"]),
            (["91", "76", "228", "4"], ["91", "91 - 15", "76 * 3", "228 % 7"]),
        ]:
            plan = json.dumps({"steps": [f"Print result {i}" for i in range(len(expected))]})
            actions = [json.dumps({"filename": "test.py", "source": f"print({expr})"})
                       for expr in expressions]
            result, calls = await self.invoke(["invalid", '{"route":"PYTHON"}', plan, *actions])
            self.assertEqual(result["goal_status"], "steps_executed")
            self.assertEqual([r["stdout"].strip() for r in result["python_runs"]], expected)
            if len(expected) > 1:
                context = calls.await_args.args[0][-2]["content"]
                self.assertIn('"stdout": "91', context)
                self.assertIn('"stdout": "228', context)

    async def test_no_run_and_unverified_claims(self):
        result, _ = await self.invoke(
            ['{"route":"CHAT"}', "我已经运行了这个脚本。"], query="只展示代码，不要运行。")
        self.assertIn("未调用工具", result["answer"])
        self.assertNotIn("python_runs", result)
        result, _ = await self.invoke([
            '{"route":"PYTHON"}', '{"steps":["Print"]}', '{"answer":"执行完成"}',
        ])
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertIn("0/1", result["answer"])
        self.assertNotIn("执行完成", result["answer"])

    async def test_zero_exit_without_output_does_not_complete_step(self):
        result, _ = await self.invoke([
            "PYTHON", '{"steps":["Print"]}', '{"filename":"test.py","source":"pass"}',
            '{"filename":"test.py","source":"print(7)"}',
        ])
        first = result["python_runs"][0]
        self.assertEqual(first["exit_code"], 0)
        self.assertFalse(first["step_completed"])
        self.assertTrue(result["python_runs"][-1]["step_completed"])

    async def test_environment_error_stops_immediately(self):
        with patch("agentproject.runtime.phase1_agent.run_python", return_value={
            "status": "error", "stderr": "runner unavailable",
        }) as runner:
            result, _ = await self.invoke([
                "PYTHON", '{"steps":["Print"]}', '{"filename":"test.py","source":"print(7)"}',
            ])
        runner.assert_called_once()
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertIn("运行环境错误", result["answer"])

    async def test_followup_keeps_previous_context_and_current_request_once(self):
        query = "不要联网，把刚才的程序运行一次。"
        history = [
            {"role": "user", "content": "程序输出变量 TARGET_734"},
            {"role": "assistant", "content": "x" * 900 + "print(734)"},
            {"role": "user", "content": "程序是什么？"},
            {"role": "assistant", "content": "见之前的代码。"},
            {"role": "user", "content": query},
        ]
        result, model = await self.invoke([
            '{"route":"PYTHON"}', '{"steps":["运行上一步脚本"]}',
            '{"filename":"test.py","source":"print(734)"}',
        ], query=query, history=history)
        self.assertEqual(result["python_runs"][0]["stdout"].strip(), "734")
        for stage in model.await_args_list:
            context = json.loads(stage.args[0][1]["content"])
            self.assertEqual(context["request"], query)
            self.assertNotIn(query, [item["content"] for item in context["recent_context"]])
            self.assertIn("print(734)", json.dumps(context))

    async def test_workspace_read_edit_and_auto_diff(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "README.md"
            target.write_text("old content\n", encoding="utf-8")
            with patch("agentproject.runtime.phase1_agent.execute", side_effect=lambda a, o: execute(a, o, root)):
                result, _ = await self.invoke([
                    '{"route":"WORKSPACE","required_tools":["read_file","apply_patch","git_diff"]}',
                    '{"tool":"read_file","path":"README.md"}',
                    '{"tool":"apply_patch","path":"README.md","old":"old content","new":"new content"}',
                    '{"answer":"Changed."}', '{"answer":"Verified."}',
                ])
            self.assertEqual(target.read_text(encoding="utf-8"), "new content\n")
        self.assertEqual([r["tool"] for r in result["tool_runs"]], ["read_file", "apply_patch", "git_diff"])
        self.assertIn("+new content", result["tool_runs"][-1]["stdout"])
        self.assertEqual(result["goal_status"], "evidence_available")

    async def test_web_search_then_failed_read_falls_back_to_alternate_link(self):
        urls = ["https://example.com/bad", "https://example.com/good"]

        def web(action):
            if action.tool == "search_web":
                return {"tool": action.tool, "status": "ok", "links": urls}
            if action.url == urls[0]:
                return {"tool": action.tool, "status": "failed", "stderr": "HTTP 404"}
            return {"tool": action.tool, "status": "ok", "stdout": "evidence", "url": action.url}

        with patch("agentproject.runtime.phase1_agent.execute_web", side_effect=web):
            result, _ = await self.invoke([
                '{"route":"WEB","required_tools":["search_web","read_web"]}',
                '{"tool":"search_web","query":"public search"}',
                json.dumps({"tool": "read_web", "url": urls[0]}),
                '{"answer":"Ready"}', '{"answer":"Evidence summary"}',
            ])
        self.assertEqual([r["status"] for r in result["tool_runs"]], ["ok", "failed", "ok"])
        self.assertNotIn(urls[0], result["answer"])
        self.assertIn(urls[1], result["answer"])
        self.assertEqual(result["goal_status"], "evidence_available")

    async def test_web_requests_missing_search_before_accepting_final_answer(self):
        url = "https://example.com/"
        with patch("agentproject.runtime.phase1_agent.execute_web", side_effect=[
            {"tool": "read_web", "status": "ok", "url": url, "stdout": "source"},
            {"tool": "search_web", "status": "ok", "links": [url]},
        ]):
            result, _ = await self.invoke([
                '{"route":"WEB","required_tools":["search_web"]}',
                '{"tool":"read_web","url":"https://example.com/"}',
                '{"answer":"Done."}',
                '{"tool":"search_web","query":"example"}', '{"answer":"Verified."}',
            ])
        self.assertEqual([row["tool"] for row in result["tool_runs"]],
                         ["read_web", "verification", "search_web"])
        self.assertEqual(result["goal_status"], "evidence_available")
