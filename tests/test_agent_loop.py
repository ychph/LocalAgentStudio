import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, patch

import httpx

from agentproject.config import Settings
from agentproject.permissions import PermissionManager
from agentproject.runtime.agent_loop import agent, context, preview
from agentproject.runtime.audit import audit_scope
from agentproject.runtime.llm import ModelError, complete_tools
from agentproject.runtime.prompt_compression import LocalCompressor
from agentproject.tools.python_runner import run_python


def call(tool, **arguments):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "type": "function", "id": f"call_{tool}",
        "function": {"name": tool, "arguments": json.dumps(arguments)},
    }]}


def finish(answer="Verified result.", status="completed", **kwargs):
    return call("finish_task", answer=answer, status=status, **kwargs)


class LoopTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = Settings(
            _env_file=None, provider="glm", base_url="https://glm.example/v1", api_key="dummy",
            log_enabled=False, workspace_roots=[self.root],
            database_path=self.root / "agent.sqlite3", mcp_enabled=False,
            permission_max_mode="full-access", permission_admin_token="test-admin",
        )

    async def invoke(self, responses, *, settings=None, workdir=None, history=None, query=None,
                     require_project_verification=False):
        model = AsyncMock(side_effect=responses)
        settings = settings or self.settings
        manager = PermissionManager()
        directory = str(self.root if workdir is None else workdir)
        mode = "full-access" if any(
            c["function"]["name"] == "run_command"
            for response in responses for c in response.get("tool_calls", [])
        ) else "workspace"
        grant = manager.change(settings, "fixture", mode, directory if mode == "workspace" else None, "test-admin")
        permission = manager.start(settings, "fixture", mode, directory, grant.token)
        with patch("agentproject.runtime.agent_loop.complete_tools", model):
            result = await agent.ainvoke({
                "query": query or "Exercise the current V13 task.", "history": history or [], "candidates": [],
                "workdir": directory, "permission": permission,
                "settings": settings,
                "require_project_verification": require_project_verification,
            }, config=settings.loop_graph_config())
        return result, model

    async def test_context_keeps_older_artifact_evidence_when_sources_are_large(self):
        settings = self.settings.model_copy(update={"loop_context_chars": 2600})
        objective = "Create two artifacts while preserving this exact completion requirement."
        result, model = await self.invoke([
            call("write_file", path="first.py", content="def normalize(items):\n    return items\n# " + "a" * 3900),
            call("write_file", path="second.txt", content="b" * 4900),
            finish(evidence_ids=[1, 2]),
        ], query=objective, settings=settings)
        self.assertEqual(result["outcome"], "completed")
        messages = model.call_args.args[0]
        state = json.loads(messages[1]["content"])
        self.assertIn(objective, state["request"])
        artifacts = state["execution_state"]["artifacts"]
        self.assertEqual({row["path"]: row["receipt"] for row in artifacts["changes"]},
                         {"first.py": 1, "second.txt": 2})
        self.assertEqual(next(row for row in artifacts["changes"] if row["path"] == "first.py")["symbols"],
                         ["normalize(items)"])
        self.assertEqual(state["execution_state"]["remaining_model_requests"], settings.loop_max_model_calls - 2)
        self.assertNotIn("b" * 1000, json.dumps(messages))

    async def test_prompt_compression_only_changes_eligible_fact_previews(self):
        previous_request = "不要杀死任何进程，不要修改系统配置，不要执行任何写入操作。"
        previous_answer = "目前可见进程列表与内存使用量供参考。" * 12
        query = "只报告结果，不执行写入。"
        history = [
            {"role": "user", "content": previous_request},
            {"role": "assistant", "content": previous_answer},
            {"role": "user", "content": query},
        ]
        notes = [
            {"id": "fact", "kind": "fact", "content": previous_answer, "source_message_id": "source"},
            {"id": "rule", "kind": "fact", "content": previous_answer + "不要删除原文件。"},
            {"id": "project", "kind": "project", "content": previous_answer},
            {"id": "correction", "kind": "fact", "content": previous_answer,
             "origin": "confirmed_correction"},
        ]
        settings = self.settings.model_copy(update={"glm_include_context": True})
        with patch("agentproject.runtime.agent_loop.recall", return_value=notes) as recall_notes, patch(
            "agentproject.runtime.prompt_compression.LocalCompressor.compress", return_value="进程与内存",
        ) as compress:
            for enabled in (False, True):
                result, model = await self.invoke(
                    [{"content": "Done."}], query=query, history=history,
                    settings=settings.model_copy(update={"prompt_compression_enabled": enabled}),
                )
                payload = json.loads(model.call_args.args[0][1]["content"])
                self.assertEqual(payload["request"], query)
                self.assertEqual(payload["recent_context"], history[:-1])
                self.assertEqual(result["memories"], notes)
                normal_preview = [{**note, "content": note["content"][:160]} for note in notes]
                expected = [
                    {**normal_preview[0], "content": "进程与内存"}, *normal_preview[1:],
                ] if enabled else normal_preview
                self.assertEqual(payload["saved_notes"], expected)
            compress.assert_called_once_with(previous_answer[:160], 0.65)
            self.assertEqual(notes[0]["content"], previous_answer)

            compress.side_effect = FileNotFoundError
            with self.assertLogs("agentproject.runtime.prompt_compression", level="WARNING"):
                _, model = await self.invoke(
                    [{"content": "Done."}], query=query, history=history,
                    settings=settings.model_copy(update={"prompt_compression_enabled": True}),
                )
            payload = json.loads(model.call_args.args[0][1]["content"])
            self.assertEqual(payload["saved_notes"], normal_preview)

            recall_notes.reset_mock()
            compress.reset_mock()
            _, model = await self.invoke(
                [{"content": "Done."}], query=query, history=history,
                settings=settings.model_copy(update={
                    "prompt_compression_enabled": True, "glm_include_context": False,
                }),
            )
            payload = json.loads(model.call_args.args[0][1]["content"])
            self.assertNotIn("saved_notes", payload)
            self.assertNotIn("recent_context", payload)
            recall_notes.assert_not_called()
            compress.assert_not_called()

    def test_prompt_compression_cleans_inserted_chinese_spaces_and_checks_savings(self):
        compressor = LocalCompressor(self.root)
        with patch.object(compressor, "model") as model:
            model.oai_tokenizer.encode_ordinary.side_effect = list
            model.compress_prompt.return_value = {"compressed_prompt": "内 存 用 量 。"}
            self.assertEqual(compressor.compress("目前的内存使用量。", 0.65), "内存用量。")
            self.assertEqual(compressor.compress("存储数据。", 0.65), "存储数据。")
            self.assertEqual(compressor.compress("内 存 使用量参考资料。", 0.65), "内 存 用 量 。")

    async def test_file_edit_releases_only_its_prior_reads_from_the_budget(self):
        (self.root / "a.txt").write_text("old a", encoding="utf-8")
        (self.root / "b.txt").write_text("old b", encoding="utf-8")
        settings = self.settings.model_copy(update={"loop_max_tool_calls": 5})
        result, model = await self.invoke([
            call("read_file", path="a.txt"),
            call("read_file", path="b.txt"),
            call("apply_patch", path="b.txt", old="old b", new="new b"),
            call("read_file", path="a.txt"),
            call("apply_patch", path="a.txt", old="old a", new="new a"),
            call("read_file", path="a.txt"),
            call("read_file", path="b.txt"),
            finish(evidence_ids=[6, 7]),
        ], settings=settings)
        self.assertEqual(result["outcome"], "completed")
        receipts = result["tool_runs"]
        self.assertEqual(receipts[3]["failure_kind"], "duplicate")
        self.assertEqual([row["stdout"] for row in receipts[-2:]], ["new a", "new b"])
        context = json.loads(model.call_args.args[0][1]["content"])["execution_state"]
        self.assertEqual(context["remaining_tool_calls"], 1)

    async def test_overlapping_reads_prompt_recovery_and_do_not_reset_stall(self):
        (self.root / "report.txt").write_text("x" * 9000, encoding="utf-8")
        settings = self.settings.model_copy(update={"loop_progress_hint_after": 2,
                                                    "loop_max_stalled_operations": 3})
        result, model = await self.invoke([
            call("read_file", path="report.txt", offset=0),
            call("read_file", path="report.txt", offset=1),
            call("read_output", receipt=1, offset=2),
            call("read_file", path="report.txt", offset=3),
        ], settings=settings)
        self.assertEqual(model.await_count, 4)
        self.assertIn("连续 3 次", result["answer"])
        self.assertIn("大部分读取", result["tool_runs"][-1]["progress"])
        self.assertIn("大部分读取", result["tool_runs"][-2]["progress"])
        state = json.loads(model.call_args.args[0][1]["content"])["execution_state"]
        self.assertIn("复用回执", state["progress"])

    async def test_combined_known_output_does_not_reset_project_progress(self):
        (self.root / "a.txt").write_text("alpha")
        (self.root / "b.txt").write_text("beta")
        result, _ = await self.invoke([
            call("read_file", path="a.txt"), call("read_file", path="b.txt"),
            call("run_command", program="python", args=["-c", "print('alpha');print('beta')"]),
            finish(status="partial"),
        ], require_project_verification=True)
        self.assertIn("先前回执", result["tool_runs"][2]["progress"])

    async def test_replayed_command_page_does_not_count_as_new_output(self):
        result, _ = await self.invoke([
            call("run_command", program="python", args=["-c", "print('x' * 4000)"]),
            call("read_output", receipt=1, offset=1),
            call("read_output", receipt=1, offset=1601),
            finish(evidence_ids=[1]),
        ])
        self.assertIn("大部分读取", result["tool_runs"][1]["progress"])
        self.assertNotIn("progress", result["tool_runs"][2])

    async def test_existing_file_conflict_stays_visible_until_patched(self):
        (self.root / "part.txt").write_text("old text", encoding="utf-8")
        result, model = await self.invoke([
            call("write_file", path="part.txt", content="replacement"),
            call("read_file", path="part.txt"),
            call("apply_patch", path="part.txt", old="old", new="new"),
            finish(evidence_ids=[3]),
        ])
        self.assertEqual(result["tool_runs"][0]["failure_kind"], "already_exists")
        after_read = json.loads(model.await_args_list[2].args[0][1]["content"])["execution_state"]
        self.assertIn("避免通过删除或覆盖绕过冲突", after_read["recovery"][0]["action"])
        after_patch = json.loads(model.await_args_list[3].args[0][1]["content"])["execution_state"]
        self.assertNotIn("recovery", after_patch)
        self.assertEqual((self.root / "part.txt").read_text(encoding="utf-8"), "new text")

    async def test_project_command_reports_deletion_without_requested_tracking(self):
        (self.root / "part.txt").write_text("known file", encoding="utf-8")
        result, model = await self.invoke([
            call("run_command", program="python", args=["-c", "from pathlib import Path; Path('part.txt').unlink()"]),
            finish(status="partial"),
        ], require_project_verification=True)
        receipt = result["tool_runs"][0]
        self.assertTrue(receipt["changes_tracked"])
        self.assertEqual(receipt["changes"][0]["operation"], "deleted")
        prompt = json.dumps(model.await_args_list[1].args[0], ensure_ascii=False)
        self.assertIn("文件已删除", prompt)
        self.assertIn("先恢复再继续", prompt)

    async def test_recovery_tracks_patch_and_matching_retest(self):
        (self.root / "value.txt").write_text("old", encoding="utf-8")
        check = call("run_command", program="python", verification="test", args=[
            "-c", "from pathlib import Path; assert Path('value.txt').read_text() == 'new'",
        ])
        result, model = await self.invoke([
            check,
            call("apply_patch", path="value.txt", old="missing", new="new"),
            call("read_file", path="value.txt"),
            call("apply_patch", path="value.txt", old="old", new="new"),
            call("run_command", program="python", verification="test", args=["-c", "print('other check')"]),
            check,
            finish(),
        ], require_project_verification=True)
        def issues(index):
            return json.loads(model.await_args_list[index].args[0][1]["content"])["execution_state"].get("recovery", [])
        self.assertEqual({row["receipt"] for row in issues(3)}, {1, 2})
        self.assertEqual(issues(3)[0]["observed_receipt"], 3)
        self.assertTrue(all(row["phase"] == "needs_retest" for row in issues(4)))
        self.assertEqual({row["receipt"] for row in issues(5)}, {1, 2})
        self.assertEqual(issues(6), [])
        self.assertEqual(result["outcome"], "completed")

    async def test_malformed_edit_remains_pending_until_a_valid_attempt(self):
        (self.root / "existing.txt").write_text("example", encoding="utf-8")
        malformed = call("write_file", path="new.txt", content="contents")
        malformed["tool_calls"][0]["function"]["arguments"] = '{"path":"new.txt","content":"'
        result, model = await self.invoke([
            malformed,
            call("read_file", path="existing.txt"),
            call("write_file", path="new.txt", content="contents"),
            finish(evidence_ids=[3]),
        ])
        state = json.loads(model.await_args_list[2].args[0][1]["content"])["execution_state"]
        self.assertEqual(state["recovery"][0]["receipt"], 1)
        self.assertEqual(state["recovery"][0]["phase"], "needs_repair")
        self.assertIn("分段补齐", state["recovery"][0]["action"])
        self.assertEqual(result["outcome"], "completed")

    async def test_failed_command_with_changes_stays_visible_after_inspection(self):
        result, model = await self.invoke([
            call("run_command", program="python", args=[
                "-c", "from pathlib import Path; Path('partial.txt').write_text('data'); raise SystemExit(1)",
            ]),
            call("read_file", path="partial.txt"),
            finish(status="partial"),
        ], require_project_verification=True)
        self.assertEqual(result["tool_runs"][0]["exit_code"], 1)
        state = json.loads(model.await_args_list[2].args[0][1]["content"])["execution_state"]
        self.assertEqual(state["recovery"][0]["phase"], "inspect_changes")
        self.assertEqual(state["recovery"][0]["changed_paths"], ["partial.txt"])

    async def test_project_progress_reuses_failed_test_receipt(self):
        settings = self.settings.model_copy(update={"loop_progress_hint_after": 2})
        result, model = await self.invoke([
            call("write_file", path="app.py", content="print('hello')\n"),
            call("run_command", program="python", args=["-c", "raise SystemExit(1)"], verification="test"),
            call("list_files"),
            call("read_file", path="app.py"),
            finish(status="partial"),
        ], settings=settings, require_project_verification=True)
        self.assertEqual(result["outcome"], "partial")
        state = json.loads(model.call_args.args[0][1]["content"])["execution_state"]
        issue = state["recovery"][0]
        self.assertEqual(issue["receipt"], 2)
        self.assertIn("raise SystemExit(1)", issue["command"])
        self.assertEqual(issue["exit_code"], 1)
        self.assertEqual(state["observed"]["verification"]["receipt"], 2)
        self.assertEqual(state["observed"]["recent_file_reads"][0]["path"], "app.py")
        self.assertEqual(state["observed"]["directory_observation"]["receipt"], 3)

    async def test_paged_file_receipt_never_points_past_visible_text(self):
        source = "左" * 4100
        (self.root / "source.txt").write_text(source, encoding="utf-8")
        settings = self.settings.model_copy(update={"loop_context_chars": 12000})
        result, model = await self.invoke([
            call("read_file", path="source.txt", offset=100), finish(evidence_ids=[1]),
        ], settings=settings)
        self.assertEqual(result["outcome"], "completed")
        live = json.loads(model.call_args.args[0][-1]["content"])
        self.assertEqual(len(live["stdout"]), 3000)
        self.assertEqual(live["next_offset"], 3100)
        shortened = preview(result["tool_runs"][0], 220)
        self.assertEqual(shortened["next_offset"], 100 + len(shortened["stdout"]))
        second, second_model = await self.invoke([
            call("write_file", path="another.txt", content=source),
            call("read_file", path="another.txt", offset=0),
            call("read_file", path="another.txt", offset=3000),
            finish(evidence_ids=[1, 3]),
        ], settings=settings)
        self.assertEqual(second["outcome"], "completed")
        state = json.loads(second_model.call_args.args[0][1]["content"])
        self.assertTrue(state["execution_state"]["artifacts"]["changes"][0]["read_through_end_receipts"])

    async def test_duplicate_read_keeps_original_source_and_advances_action(self):
        source = "def connect():\n    path = 'broken'quote'\n" + "# context\n" * 230
        (self.root / "entry.py").write_text(source, encoding="utf-8")
        settings = self.settings
        action = call("read_file", path="entry.py")
        _, model = await self.invoke([action, action, action, finish(status="partial")],
                                     settings=settings, require_project_verification=True)
        state = json.loads(model.await_args_list[3].args[0][1]["content"])["execution_state"]
        self.assertEqual(state["active_read"]["stdout"].replace("\r\n", "\n"), source)
        self.assertEqual(state["active_read"]["id"], 1)
        self.assertIn("读取已完成", state["next_action"])
        self.assertNotIn("工具：", model.await_args_list[0].args[0][0]["content"])

    async def test_duplicate_read_never_pins_stale_file_version(self):
        (self.root / "entry.py").write_text("old", encoding="utf-8")
        _, model = await self.invoke([
            call("read_file", path="entry.py"), call("read_file", path="entry.py"),
            call("apply_patch", path="entry.py", old="old", new="new"),
            finish(evidence_ids=[3]),
        ])
        state = json.loads(model.await_args_list[3].args[0][1]["content"])["execution_state"]
        self.assertNotIn("active_read", state)

    async def test_structured_duplicate_read_preserves_page_within_budget(self):
        from agentproject.runtime.agent_loop import structured_schema, turn_tools
        source = "path = 'broken'quote'\n" + "# source\n" * 270
        read = {"id": 1, "tool": "read_file", "status": "ok", "path": "entry.py",
                "offset": 0, "read_span": (0, len(source)), "stdout": source,
                "file_read_key": "entry.py", "file_read_version": 0}
        state = {
            "query": "Repair this project.", "history": [], "candidates": [], "settings": self.settings,
            "require_project_verification": True, "receipts": [read, {
                "id": 2, "tool": "read_file", "status": "blocked", "failure_kind": "duplicate",
                "repeat_of": 1, "error": "Use receipt #1",
            }],
        }
        messages, _ = context(state, native=False)
        execution = json.loads(messages[1]["content"])["execution_state"]
        self.assertEqual(execution["active_read"]["stdout"], source)
        self.assertIn("读取已完成", execution["next_action"])
        self.assertLessEqual(len(messages[1]["content"]), self.settings.loop_context_chars + len(state["query"]))
        schema = structured_schema(turn_tools(state))
        names = [option["properties"]["tool"]["enum"][0]
                 for option in schema["anyOf"] if "tool" in option.get("properties", {})]
        self.assertEqual(len(names), len(set(names)))

    async def test_structured_schema_uses_the_registered_tool_contract(self):
        from agentproject.runtime.agent_loop import structured_schema
        from agentproject.runtime.functions import Function
        parameters = {"type": "object", "properties": {"value": {"type": "string"}}}
        tool = Function("external", None, "External tool", {
            "type": "function", "function": {"name": "external", "parameters": parameters},
        })
        schema = structured_schema({"external": tool})
        arguments = schema["anyOf"][-1]["properties"]["arguments"]
        self.assertEqual(arguments["properties"], parameters["properties"])
        self.assertNotIn("description", parameters)

    async def test_repeated_continue_messages_do_not_fill_history(self):
        from agentproject.runtime.protocol import task_context
        state = {"query": "continue", "history": [
            {"role": "user", "content": "original task"},
            *[{"role": "user", "content": "continue"} for _ in range(8)],
        ]}
        history = json.loads(task_context(state))["recent_context"]
        self.assertEqual(history, [{"role": "user", "content": "original task"}])

    async def test_older_read_summary_does_not_offer_a_second_continuation_offset(self):
        messages, _ = context({
            "query": "Review the source.", "history": [], "candidates": [], "settings": self.settings,
            "receipts": [
                {"id": 1, "tool": "read_file", "status": "ok", "path": "source.txt",
                 "offset": 0, "next_offset": 3000, "read_span": (0, 3000), "stdout": "x" * 3000},
                {"id": 2, "tool": "list_files", "status": "ok", "stdout": "source.txt"},
            ],
        }, native=False)
        older = json.loads(messages[1]["content"])["execution_state"]["receipts"][0]
        self.assertEqual(older, {"id": 1, "tool": "read_file", "path": "source.txt", "read_span": [0, 3000]})

    async def test_create_python_snake_and_run_headless_verification(self):
        snake = """import random
import sys

SIZE = 12
body = [(3, 3), (2, 3), (1, 3)]
direction = (1, 0)
food = (4, 3)

def move():
    global food
    head = (body[0][0] + direction[0], body[0][1] + direction[1])
    eating = head == food
    if not all(0 <= i < SIZE for i in head) or head in (body if eating else body[:-1]):
        return False
    body.insert(0, head)
    if eating:
        options = [(x, y) for x in range(SIZE) for y in range(SIZE) if (x, y) not in body]
        food = random.choice(options) if options else None
    else:
        body.pop()
    return True

def play():
    import tkinter as tk
    root = tk.Tk()
    root.title("Snake")
    canvas = tk.Canvas(root, width=SIZE*20, height=SIZE*20, background="#222")
    canvas.pack()
    keys = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}
    def steer(event):
        global direction
        wanted = keys.get(event.keysym)
        if wanted and (body[0][0] + wanted[0], body[0][1] + wanted[1]) != body[1]:
            direction = wanted
    def tick():
        if not move():
            canvas.create_text(120, 120, text="Game over", fill="white")
            return
        canvas.delete("all")
        for x, y in body:
            canvas.create_rectangle(x*20, y*20, x*20+20, y*20+20, fill="lime")
        if food:
            x, y = food
            canvas.create_oval(x*20, y*20, x*20+20, y*20+20, fill="tomato")
            root.after(150, tick)
        else:
            canvas.create_text(120, 120, text="You win", fill="white")
    root.bind("<KeyPress>", steer)
    tick()
    root.mainloop()

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        assert move() and len(body) == 4 and body[0] == (4, 3)
        while move():
            pass
        assert body[0][0] == SIZE - 1
        print("Snake movement, growth and collision: OK")
    else:
        play()
"""
        result, model = await self.invoke([
            call("write_file", path="game/snake.py", content=snake),
            call("run_command", program="python", args=["game/snake.py", "--self-test"], verification="test"),
            finish(),
        ])
        self.assertEqual(result["outcome"], "completed", result)
        self.assertEqual((self.root / "game" / "snake.py").read_text(), snake)
        self.assertEqual(result["changed_files"][0]["operation"], "created")
        self.assertEqual(result["verification"][0]["exit_code"], 0)
        self.assertIn("collision: OK", result["verification"][0]["stdout"])
        self.assertEqual(model.await_count, 3)

    async def test_failed_test_repair_and_replan_on_existing_project(self):
        (self.root / "price.py").write_text("def total(x):\n    return x - 1\n", encoding="utf-8")
        (self.root / "test_price.py").write_text(
            "import unittest\nfrom price import total\n"
            "class PriceTest(unittest.TestCase):\n"
            "    def test_total(self): self.assertEqual(total(2), 3)\n", encoding="utf-8",
        )
        test = call("run_command", program="python", args=["-m", "unittest"], verification="test")
        result, model = await self.invoke([
            call("update_plan", steps=[{"objective": "Try tests first", "status": "pending"}]),
            test,
            call("update_plan", steps=[{"objective": "Repair the calculation", "status": "in_progress"}]),
            call("read_file", path="price.py"),
            call("apply_patch", path="price.py", old="return x - 1", new="return x + 1"),
            test,
            call("git_diff"),
            finish(),
        ])
        self.assertEqual(result["outcome"], "completed", result)
        self.assertEqual([r["exit_code"] for r in result["verification"]], [1, 0])
        command_receipts = [row for row in result["memory_receipts"] if row["tool"] == "run_command"]
        self.assertEqual(command_receipts[0]["command_key"], command_receipts[1]["command_key"])
        self.assertNotEqual(command_receipts[0]["action_id"], command_receipts[1]["action_id"])
        self.assertIn("AssertionError", result["verification"][0]["stderr"])
        self.assertIn("+    return x + 1", result["tool_runs"][-1]["stdout"])
        self.assertEqual(result["completed_steps"], 0)
        self.assertEqual(result["task_plan"], ["Repair the calculation"])
        self.assertIn("AssertionError", json.dumps(model.await_args_list[2].args[0]))

    async def test_full_web_result_and_denied_file_operation(self):
        url = "https://docs.example.org/reference"
        def web(action, settings):
            if action.tool == "search_web":
                return {"status": "ok", "has_data": True, "stdout": url, "links": [url]}
            return {"status": "ok", "url": url, "has_data": True, "stdout": "Primary source text."}

        with patch("agentproject.runtime.functions.execute_web", side_effect=web):
            result, model = await self.invoke([
                call("read_file", path="../.env"),
                call("search_web", query="reference"),
                call("read_web", url=url),
                finish("Primary source text. " + url),
            ])
        self.assertEqual(result["outcome"], "completed", result)
        self.assertEqual(result["tool_runs"][0]["failure_kind"], "permission")
        self.assertIn("Primary source text", json.dumps(model.await_args.args[0]))

    async def test_repeat_does_not_reexecute_and_exhaustion_returns_evidence(self):
        action = call("read_file", path="info.txt")
        (self.root / "info.txt").write_text("original", encoding="utf-8")
        result, model = await self.invoke([action] * 10)
        self.assertEqual(result["outcome"], "partial")
        self.assertEqual([r["status"] for r in result["tool_runs"]], ["ok", *(["blocked"] * 8)])
        self.assertIn("连续 8 次", result["completion_reason"])
        self.assertEqual(model.await_count, 9)

    async def test_python_success_reused_after_rejected_variant(self):
        source = "values = [0, 1]\nprint(values)"
        good = call("run_python", filename="fib.py", source=source)
        bad = call("run_python", filename="fib.py", source="values = []\nvalues.append(1)")
        answer = {"role": "assistant", "content": "```python\nvalues.append(1)\n```"}
        result, model = await self.invoke([good, bad, good, answer])
        self.assertEqual(result["outcome"], "reported")
        self.assertIn(source, result["answer"])
        self.assertIn("[0, 1]", result["answer"])
        self.assertNotIn("append", result["answer"])
        self.assertEqual(model.await_count, 4)

    async def test_completion_without_receipts_is_rejected(self):
        result, model = await self.invoke([finish("Claimed edit."), finish("Claimed edit.")])
        self.assertEqual(result["outcome"], "failed")
        self.assertNotIn("Claimed edit", result["answer"])
        self.assertEqual(model.await_count, 2)

    async def test_disabled_loop_budgets_can_finish_after_forty_requests(self):
        (self.root / "info.txt").write_text("original", encoding="utf-8")
        read = call("read_file", path="info.txt")
        settings = self.settings.model_copy(update={"loop_max_model_calls": 0,
                                                    "loop_max_tool_calls": 0,
                                                    "loop_timeout_seconds": 0,
                                                    "loop_max_stalled_operations": 60})
        result, model = await self.invoke([read] * 41 + [finish(evidence_ids=[1])], settings=settings)
        self.assertEqual(model.await_count, 42)
        self.assertEqual(result["outcome"], "completed")

    async def test_project_verification_prompts_to_continue_after_writing_only(self):
        write = call("write_file", path="probe.py", content="print('checked')\n")
        answer = {"role": "assistant", "content": "The file is written."}
        verify = call("run_command", program="python", args=["probe.py"], verification="test")
        result, model = await self.invoke(
            [write, answer, verify, finish(evidence_ids=[1, 2])],
            require_project_verification=True,
        )
        tools = {tool["function"]["name"] for tool in model.await_args_list[0].args[2]}
        self.assertTrue({"read_file", "write_file", "apply_patch", "run_command"} <= tools)
        self.assertNotIn("run_python", tools)
        self.assertIn("当前版本缺少通过的项目测试回执", str(model.await_args_list[2].args[0]))
        self.assertEqual(result["verification"][0]["exit_code"], 0)
        self.assertEqual(result["outcome"], "completed")

    async def test_project_verification_does_not_accept_write_as_test_evidence(self):
        write = call("write_file", path="database.py", content="value = 1\n")
        claim_done = finish(evidence_ids=[1])
        result, model = await self.invoke([write, claim_done, claim_done], require_project_verification=True)
        self.assertEqual(model.await_count, 3)
        self.assertEqual(result["outcome"], "partial")
        self.assertIn("缺少通过的项目测试回执", result["completion_reason"])

    async def test_project_verification_unpauses_planning_after_a_project_action(self):
        plans = [call("update_plan", steps=[{"objective": f"plan {i}", "status": "pending"}])
                 for i in range(3)]
        write = call("write_file", path="start.py", content="print('ready')")
        _, model = await self.invoke([plans[0], plans[1], write, plans[2], finish(status="partial")],
                                     require_project_verification=True)
        names = [{tool["function"]["name"] for tool in c.args[2]} for c in model.await_args_list]
        self.assertIn("update_plan", names[1])
        self.assertNotIn("update_plan", names[2])
        self.assertIn("write_file", names[2])
        self.assertIn("update_plan", names[3])

    async def test_rejected_list_comprehension_requires_a_different_source(self):
        rejected = call("run_python", filename="probe.py", source="print([x for x in [1, 2, 3]])")
        loop = call("run_python", filename="probe.py",
                    source="total = 0\nfor x in [1, 2, 3]:\n    total = total + x\nprint(total)")
        with patch("agentproject.runtime.functions.run_python", wraps=lambda args: run_python(args, self.root)) as runner:
            result, model = await self.invoke([rejected, rejected, loop, finish(evidence_ids=[3])])
        self.assertEqual(runner.call_count, 2)
        first, duplicate, recovered = result["python_runs"]
        self.assertIn("显式 for 循环", first["recovery_hint"])
        self.assertEqual((duplicate["repeat_of"], duplicate["original_failure_kind"]), (1, "unsupported_syntax"))
        self.assertIn("ListComp", duplicate["error"])
        self.assertIn("必须更改", duplicate["recovery_hint"])
        state = json.loads(model.await_args_list[2].args[0][1]["content"])["execution_state"]
        self.assertEqual(state["change_required"]["repeat_of"], 1)
        self.assertEqual(recovered["stdout"].strip(), "6")
        self.assertEqual(result["outcome"], "completed")

    async def test_repeated_invalid_arguments_reference_the_first_rejection(self):
        first = call("run_python", source="print(1)", filename="bad name.py")
        reordered = call("run_python", filename="bad name.py", source="print(1)")
        result, _ = await self.invoke([first, reordered, finish("Unable to run.", status="failed")])
        original, duplicate = result["python_runs"]
        self.assertEqual(original["failure_kind"], "invalid_arguments")
        self.assertEqual(duplicate["failure_kind"], "duplicate")
        self.assertEqual(duplicate["repeat_of"], 1)
        self.assertIn("filename", duplicate["error"])

    async def test_current_query_recovers_from_using_a_historical_value_as_evidence(self):
        (self.root / "info.txt").write_text("CURRENT-42", encoding="utf-8")
        history = [{"role": "assistant", "content": "Last time the value was OLD-17."}]
        result, model = await self.invoke([
            finish("It is OLD-17.", evidence_ids=[1]),
            call("read_file", path="info.txt"),
            finish("It is CURRENT-42.", evidence_ids=[1]),
        ], history=history, query="Read the file and tell me the current value.",
            settings=self.settings.model_copy(update={"glm_include_context": True}))
        self.assertIn("OLD-17", json.dumps(model.await_args_list[0].args[0]))
        self.assertIn("本轮没有可用执行回执", json.dumps(model.await_args_list[1].args[0], ensure_ascii=False))
        self.assertEqual(result["outcome"], "completed")
        self.assertIn("CURRENT-42", result["answer"])
        self.assertNotIn("OLD-17", result["answer"])

    async def test_historical_query_can_answer_after_rejected_finish_without_running_tools(self):
        result, _ = await self.invoke([
            finish("Last result was OLD-17."),
            finish("Last result was OLD-17.", status="historical"),
        ], history=[{"role": "assistant", "content": "Previous result: OLD-17"}],
            query="What was the previous result?",
            settings=self.settings.model_copy(update={"glm_include_context": True}))
        self.assertEqual(result["outcome"], "chat")
        self.assertEqual(result["memory_receipts"], [])
        self.assertIn("根据历史记录（未重新验证）", result["answer"])
        self.assertIn("OLD-17", result["answer"])

    async def test_wrong_citation_cannot_be_replaced_by_an_ungrounded_plain_claim(self):
        (self.root / "info.txt").write_text("verified evidence", encoding="utf-8")
        result, _ = await self.invoke([
            call("read_file", path="info.txt"),
            finish("Claimed result.", evidence_ids=[999]),
            {"role": "assistant", "content": "Claimed result."},
        ])
        self.assertEqual(result["outcome"], "partial")
        self.assertIn("编号并非本轮成功回执", result["answer"])
        self.assertNotIn("Claimed result", result["answer"])

    async def test_failed_verification_overrides_a_completion_claim(self):
        result, _ = await self.invoke([
            call("write_file", path="broken.py", content="raise SystemExit(2)\n"),
            call("run_command", program="python", args=["broken.py"], verification="check"),
            finish("Claimed the check passed."),
            finish("Claimed the check passed."),
        ])
        self.assertEqual(result["outcome"], "partial")
        self.assertEqual(result["verification"][0]["exit_code"], 2)
        self.assertNotIn("Claimed the check passed", result["answer"])

    async def test_blank_finish_requires_a_real_answer(self):
        (self.root / "info.txt").write_text("CURRENT-42", encoding="utf-8")
        result, model = await self.invoke([
            call("read_file", path="info.txt"),
            finish(" \t\n ", evidence_ids=[1]),
            finish("CURRENT-42", evidence_ids=[1]),
        ])
        self.assertEqual(model.await_count, 3)
        self.assertEqual(result["answer"], "CURRENT-42")
        self.assertEqual(result["outcome"], "completed")

    async def test_non_object_native_message_is_a_model_error(self):
        original = httpx.AsyncClient

        def respond(req):
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": None}]})

        with patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(respond), **kwargs
        )):
            with self.assertRaises(ModelError):
                await complete_tools([{"role": "user", "content": "Read."}], self.settings, [])

    async def test_truncated_response_without_message_still_retries(self):
        requests = []
        original = httpx.AsyncClient

        def respond(req):
            requests.append(json.loads(req.content))
            choice = ({"finish_reason": "length"} if len(requests) == 1
                      else {"finish_reason": "stop", "message": {"content": "Recovered."}})
            return httpx.Response(200, json={"choices": [choice]})

        with patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(respond), **kwargs
        )):
            result = await complete_tools([{"role": "user", "content": "Read."}], self.settings, [])
        self.assertEqual(result["content"], "Recovered.")
        self.assertEqual(len(requests), 2)
        self.assertGreater(requests[1]["max_tokens"], requests[0]["max_tokens"])

    async def test_truncated_native_batch_is_discarded_then_retried(self):
        requests = []
        original = httpx.AsyncClient
        def respond(req):
            requests.append(json.loads(req.content))
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "length" if len(requests) == 1 else "tool_calls",
                "message": call("run_python", filename="test.py", source="print(1)") if len(requests) == 1
                else call("run_python", filename="test.py", source="print(2)"),
            }]})
        with patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kwargs: original(
            transport=httpx.MockTransport(respond), **kwargs
        )):
            response = await complete_tools([{"role":"user", "content":"Run."}], self.settings, [])
        self.assertEqual(len(requests), 2)
        self.assertGreater(requests[1]["max_tokens"], requests[0]["max_tokens"])
        self.assertIn("print(2)", response["tool_calls"][0]["function"]["arguments"])

    async def test_command_output_pagination_and_traces(self):
        result, model = await self.invoke([
            call("run_command", program="python", args=["-c", "print('x'*5000+'TAIL')"]),
            call("read_output", receipt=1, offset=3000),
            finish("Read the full output."),
        ])
        self.assertEqual(result["outcome"], "completed", result)
        self.assertEqual(result["tool_runs"][0]["stdout_next_offset"], 3000)
        self.assertEqual(result["tool_runs"][1]["source_receipt"], 1)
        last_messages = model.await_args.args[0]
        receipts = [json.loads(msg["content"]) for msg in last_messages if msg["role"] == "tool"]
        self.assertEqual(receipts[-1]["next_offset"], 4600)
        self.assertTrue(result["tool_runs"][1]["stdout"].endswith("TAIL\n"))

    async def test_failed_query_continues_with_real_command_without_code_verification(self):
        raw = {"role": "assistant", "content": "I will try another command."}
        result, model = await self.invoke([
            call("run_command", program="python", args=["-c", "import time; time.sleep(5)"],
                 timeout=1, verification="check"),
            raw,
            call("run_command", program="python", args=["-c", "print('recovered result')"]),
            finish("recovered result"),
        ])
        self.assertEqual(result["outcome"], "completed", result)
        self.assertEqual(result["tool_runs"][0]["failure_kind"], "timeout")
        self.assertIn("缩小操作范围", result["tool_runs"][0]["recovery_hint"])
        self.assertIn("实际调用工具", json.dumps(model.await_args_list[2].args[0], ensure_ascii=False))
        self.assertTrue(all(not row["changes_tracked"] for row in result["tool_runs"]))
        self.assertEqual(result["changed_files"], [])

    async def test_repeated_prose_only_after_failure_stops_honestly(self):
        raw = {"role": "assistant", "content": "I will try another command."}
        result, _ = await self.invoke([
            call("run_command", program="python", args=["-c", "raise SystemExit(7)"], verification="check"),
            raw, raw,
        ])
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("非零状态 7", result["answer"])
        self.assertNotIn("最后一版文件", result["answer"])
        self.assertNotIn("I will try", result["answer"])

    async def test_failed_output_page_is_not_promoted_to_evidence(self):
        result, model = await self.invoke([
            call("run_command", program="python", args=["-c", "print('STALE'); raise SystemExit(7)"],
                 verification="check"),
            call("read_output", receipt=1),
            finish("The result is STALE.", evidence_ids=[2]),
            finish("The result is STALE.", evidence_ids=[2]),
        ])
        failed, page = result["tool_runs"]
        self.assertEqual(failed["output_quality"], "partial")
        self.assertEqual(page["source_failure_kind"], "nonzero_exit")
        self.assertEqual(page["source_exit_code"], 7)
        self.assertFalse(page["evidence"])
        self.assertEqual(result["verification"], [])
        self.assertEqual(result["outcome"], "failed")
        self.assertNotIn("The result is STALE.", result["answer"])
        self.assertIn("非零状态 7", json.dumps(model.await_args_list[-1].args[0], ensure_ascii=False))

    async def test_explicit_successful_evidence_survives_unrelated_failure(self):
        result, _ = await self.invoke([
            call("run_command", program="python", args=["-c", "print('CURRENT')"]),
            call("run_command", program="python", args=["-c", "raise SystemExit(7)"], verification="check"),
            finish("CURRENT", evidence_ids=[1]),
        ])
        self.assertEqual(result["outcome"], "completed")
        self.assertEqual(result["answer"], "CURRENT")
        self.assertEqual(result["verification"], [])
        self.assertEqual(result["tool_runs"][1]["failure_kind"], "nonzero_exit")

    async def test_failed_status_cannot_present_partial_stdout_as_answer(self):
        result, _ = await self.invoke([
            call("run_command", program="python", args=["-c", "print('STALE'); raise SystemExit(7)"]),
            finish("The result is STALE.", status="failed"),
        ])
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("部分输出仅供诊断", result["answer"])
        self.assertNotIn("The result is STALE.", result["answer"])

    async def test_command_output_is_bounded_in_log_but_pages_include_middle(self):
        log_dir = self.root / "logs"
        cfg = self.settings.model_copy(update={"log_enabled": True, "log_dir": log_dir,
                                               "api_key": "fixture-secret-with-boundary"})
        code = ("import sys; sys.stdout.write('x'*65530+'fixture-secret-with-boundary'+"
                "'x'*230000+'MIDDLE'+'x'*25000)")
        with audit_scope(turn_id="test-large-output"):
            result, model = await self.invoke([
                call("run_command", program="python", args=["-c", code]),
                call("read_output", receipt=1, offset=295000),
                finish("Output read."),
            ], settings=cfg)
        runs = result["tool_runs"]
        target = log_dir / "command-output" / runs[0]["output_ref"] / "stdout.txt"
        full = target.read_text(encoding="utf-8")
        self.assertEqual(len(full), runs[0]["stdout_chars"])
        self.assertIn("MIDDLE", runs[1]["stdout"])
        self.assertNotIn("fixture-secret-with-boundary", full)
        self.assertIn("[REDACTED]", full)
        text = next(log_dir.glob("*.log")).read_text(encoding="utf-8")
        self.assertLess(len(text), 10_000)
        events = [json.loads(line) for line in text.splitlines()]
        command = next(row for row in events if row.get("tool_runs", [{}])[0].get("tool") == "run_command")
        self.assertEqual(command["tool_call_id"], "call_run_command")
        self.assertEqual(command["turn_id"], "test-large-output")
        self.assertLessEqual(len(command["tool_runs"][0]["stdout"]), 800)
        self.assertNotIn("x" * 2000, json.dumps(model.await_args_list[1].args[0]))

    @skipUnless(os.name == "nt", "Windows console encoding")
    async def test_windows_cmd_preserves_chinese_directory_names(self):
        (self.root / "测试目录").mkdir()
        result, _ = await self.invoke([
            call("run_command", program="cmd.exe", args=["/c", "dir /b"]),
            finish("Read directory."),
        ])
        self.assertEqual(result["tool_runs"][0]["status"], "ok")
        self.assertIn("测试目录", result["tool_runs"][0]["stdout"])
        self.assertNotIn("\ufffd", result["tool_runs"][0]["stdout"])
