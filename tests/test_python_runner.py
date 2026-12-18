import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from agentproject.runtime.phase1_agent import agent
from agentproject.config import Settings
from agentproject.models import PythonAction
from agentproject.runtime.audit import audit_scope
from agentproject.tools.python_runner import run_python


class PythonRunnerTests(unittest.TestCase):
    def test_writes_source_and_executes_in_child(self):
        source = "a, b = 0, 1\nfor i in range(7):\n    a, b = b, a + b\nprint(a)\n"
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            receipt = run_python(PythonAction(filename="fib.py", source=source), project)
            self.assertEqual(receipt["status"], "ok", receipt)
            self.assertEqual(receipt["stdout"], "13\n")
            self.assertEqual(receipt["exit_code"], 0)
            self.assertEqual((project / receipt["path"]).read_text(encoding="utf-8"), source)

    def test_rejects_dangerous_constructs_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            for source in ("import os", "print((1).__class__)", "print(__builtins__)",
                           "print('x' % 1)\nimport sys"):
                receipt = run_python(PythonAction(filename="example.py", source=source), project)
                self.assertEqual(receipt["status"], "rejected", receipt)
                self.assertEqual(receipt["failure_kind"], "unsupported_syntax")
            method = run_python(PythonAction(filename="example.py", source="items = []\nitems.append(1)"), project)
            self.assertIn(".append()", method["stderr"])
            self.assertFalse((project / ".data").exists())

    def test_prints_lists_tuples_and_multiple_values(self):
        source = "print('结果', [1, ('甲',), []], (True, 6))"
        with tempfile.TemporaryDirectory() as tmp:
            receipt = run_python(PythonAction(filename="display.py", source=source), Path(tmp))
        self.assertEqual(receipt["status"], "ok", receipt)
        self.assertEqual(receipt["stdout"], "结果 [1, ('甲',), []] (True, 6)\n")

    def test_runtime_errors_and_limits_are_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            for source, error in [
                ("print(1/0)", "ZeroDivisionError"),
                ("while True:\n    pass", "执行步数超限"),
                ("print('x' * 2000)\nprint('x' * 2000)\nprint('x' * 2000)", "输出超过"),
                ("a = [['x' * 1000] * 2000] * 2000\nprint(a)", "输出超过"),
            ]:
                receipt = run_python(PythonAction(filename="example.py", source=source), Path(tmp))
                self.assertEqual(receipt["status"], "failed", receipt)
                self.assertIn(error, receipt["stderr"])


class ProgramGraphTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        run_id = uuid4().hex
        self.settings = Settings(_env_file=None, log_enabled=True, log_dir=Path(".data/test-logs/python"))
        self.enterContext(audit_scope(environment="test", turn_id=run_id, test_case=self.id()))

    async def test_repairs_invalid_plan_and_accepts_fenced_qwen_reply(self):
        model = AsyncMock(side_effect=[
            "PYTHON", '{"steps":[" "]}',
            '<think>plan</think>\n```JSON\r\n{"steps":["Calculate"]}\r\n```',
            '{"filename":"answer.py","source":"print(42)"}',
        ])
        with (patch("agentproject.runtime.phase1_agent.complete", model),
              patch("agentproject.runtime.phase1_agent.run_python", return_value={
                  "status": "ok", "stdout": "42\n", "path": "answer.py",
              })):
            result = await agent.ainvoke({
                "query": "Calculate 6 times 7", "history": [], "candidates": [],
                "settings": self.settings,
            })
        self.assertEqual(result["task_plan"], ["Calculate"])
        self.assertEqual([entry["stage"] for entry in result["trace"]],
                         ["route", "plan", "plan_retry", "python_step"])
        self.assertIn("42", result["answer"])

    async def test_retries_and_uses_real_output_in_next_step(self):
        def action(source):
            return json.dumps({"filename": "answer.py", "source": source})

        model = AsyncMock(side_effect=[
            "PYTHON", json.dumps({"steps": ["Multiply the operands", "Double the result"]}),
            action("print(1 / 0)"), action("print(6 * 7)"), action("print(42 * 2)"),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            with (patch("agentproject.runtime.phase1_agent.complete", model),
                  patch("agentproject.runtime.phase1_agent.run_python", lambda a: run_python(a, Path(tmp)))):
                result = await agent.ainvoke({
                    "query": "Solve 6 by 7", "history": [], "candidates": [],
                    "settings": self.settings,
                })
        self.assertEqual([r["status"] for r in result["python_runs"]], ["failed", "ok", "ok"])
        self.assertIn("42", result["answer"])
        self.assertEqual(model.await_count, 5)
        self.assertIn("ZeroDivisionError", model.await_args_list[3].args[0][-2]["content"])
        self.assertIn("42", model.await_args_list[4].args[0][-2]["content"])
        self.assertEqual([r["step"] for r in result["python_runs"]], [1, 1, 2])
        self.assertEqual(result["python_runs"][-1]["stdout"], "84\n")

    async def test_invalid_actions_stop_at_limit(self):
        model = AsyncMock(side_effect=["PYTHON", '{"steps":["Calculate"]}', *["invalid"] * 4])
        with (patch("agentproject.runtime.phase1_agent.complete", model),
              patch("agentproject.runtime.phase1_agent.run_python") as runner):
            result = await agent.ainvoke({
                "query": "Run a computation", "history": [], "candidates": [],
                "settings": self.settings,
            })
        runner.assert_not_called()
        self.assertEqual([r["status"] for r in result["python_runs"]], ["rejected"] * 4)
        self.assertTrue(result["answer"])

    async def test_replans_only_unfinished_work_after_repeated_runtime_failure(self):
        def script(source):
            return json.dumps({"filename": "step.py", "source": source})

        model = AsyncMock(side_effect=[
            "PYTHON", '{"steps":["Get input value","Compute result"]}',
            script("print(21)"), script("print(1 / 0)"), script("print(2 / 0)"),
            '{"steps":["Double the known input with multiplication"]}', script("print(21 * 2)"),
        ])
        with tempfile.TemporaryDirectory() as folder:
            with (patch("agentproject.runtime.phase1_agent.complete", model),
                  patch("agentproject.runtime.phase1_agent.run_python", lambda a: run_python(a, Path(folder)))):
                result = await agent.ainvoke({
                    "query": "Print an input value and its double", "history": [],
                    "candidates": [], "settings": self.settings,
                })
        self.assertEqual(result["task_plan"], ["Get input value", "Double the known input with multiplication"])
        self.assertEqual([r["step"] for r in result["python_runs"]], [1, 2, 2, 2])
        self.assertEqual(result["python_runs"][-1]["stdout"], "42\n")
        self.assertIn("replan", [event["stage"] for event in result["trace"]])

    async def test_chat_does_not_execute(self):
        await self.check_no_execution("CHAT")

    async def test_unknown_route_asks_for_clarification(self):
        model = AsyncMock(side_effect=["maybe PYTHON", "still unclear"])
        with patch("agentproject.runtime.phase1_agent.complete", model):
            result = await agent.ainvoke({
                "query": "Do that", "history": [], "candidates": [], "settings": self.settings,
            })
        self.assertEqual(result["goal_status"], "incomplete")
        self.assertEqual([event["stage"] for event in result["trace"]], ["route", "route_retry"])

    async def check_no_execution(self, decision):
        model = AsyncMock(side_effect=[decision, "normal reply"])
        with (patch("agentproject.runtime.phase1_agent.complete", model),
              patch("agentproject.runtime.phase1_agent.run_python") as runner):
            result = await agent.ainvoke({
                "query": "Explain how Python loops work", "history": [], "candidates": [],
                "settings": self.settings,
            })
        runner.assert_not_called()
        self.assertEqual(result["answer"], "normal reply")
