import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from agentproject.config import Settings
from agentproject.permissions import PermissionManager
from agentproject.runtime.agent_loop import agent, context


def tool_call(tool: str, **arguments):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "type": "function",
            "id": f"call_{tool}_{abs(hash(json.dumps(arguments, sort_keys=True))) % 100000}",
            "function": {"name": tool, "arguments": json.dumps(arguments)},
        }],
    }


def finish(answer="Done.", status="completed", **kwargs):
    return tool_call("finish_task", answer=answer, status=status, **kwargs)


class ContextAndLongFileConfigTests(TestCase):
    def test_effective_context_chars_scales_for_cloud_unless_overridden(self):
        ds_default = Settings(_env_file=None, provider="deepseek", api_key="k")
        glm_default = Settings(_env_file=None, provider="glm", api_key="k")
        local_default = Settings(_env_file=None, provider="lm_studio")
        ds_explicit = Settings(_env_file=None, provider="deepseek", api_key="k", loop_context_chars=12000)
        ds_profile = Settings(_env_file=None, deepseek_api_key="k", loop_context_chars=12000).for_model("deepseek")
        glm_profile = Settings(_env_file=None, glm_api_key="k", loop_context_chars=12000).for_model("glm")
        self.assertEqual(ds_default.effective_context_chars(), 64000)
        self.assertEqual(glm_default.effective_context_chars(), 64000)
        self.assertEqual(local_default.effective_context_chars(), 12000)
        self.assertEqual(ds_explicit.effective_context_chars(), 12000)
        self.assertEqual(ds_profile.effective_context_chars(), 64000)
        self.assertEqual(glm_profile.effective_context_chars(), 64000)


class ContextAndLongFileLoopTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = Settings(
            _env_file=None,
            provider="deepseek",
            base_url="https://api.deepseek.com",
            api_key="dummy",
            deepseek_reasoning_effort="none",
            log_enabled=False,
            workspace_roots=[self.root],
            permission_max_mode="full-access",
            permission_admin_token="test-admin",
        )

    async def invoke(self, responses, *, settings=None, query="Inspect and update files."):
        model = AsyncMock(side_effect=responses)
        settings = settings or self.settings
        manager = PermissionManager()
        directory = str(self.root)
        grant = manager.change(settings, "fixture", "workspace", directory, "test-admin")
        permission = manager.start(settings, "fixture", "workspace", directory, grant.token)
        with patch("agentproject.runtime.agent_loop.complete_tools", model):
            result = await agent.ainvoke({
                "query": query,
                "history": [],
                "candidates": [],
                "workdir": directory,
                "permission": permission,
                "settings": settings,
            }, config=settings.loop_graph_config())
        return result, model

    async def test_long_file_line_range_read_and_apply_patch(self):
        lines = [f"line_{i:04d} = {i}  # padding text for realistic length\n" for i in range(1, 1201)]
        lines[949] = "def target_func(x):\n"
        lines[950] = "    return x + 1\n"
        long_file = self.root / "huge_module.py"
        long_file.write_text("".join(lines), encoding="utf-8")
        self.assertGreater(long_file.stat().st_size, 40000)

        result, _ = await self.invoke([
            tool_call("read_file", path="huge_module.py", start_line=948, end_line=955),
            tool_call("apply_patch", path="huge_module.py", old="def target_func(x):\n    return x + 1",
                      new="def target_func(x):\n    return x * 2"),
            finish(evidence_ids=[1, 2]),
        ])
        self.assertEqual(result["outcome"], "completed")
        read_receipt = result["tool_runs"][0]
        self.assertEqual(read_receipt["start_line"], 948)
        self.assertEqual(read_receipt["end_line"], 955)
        self.assertEqual(read_receipt["total_lines"], 1200)
        self.assertGreater(read_receipt["total_chars"], 40000)
        self.assertIn("def target_func(x):", read_receipt["stdout"])
        self.assertIn("return x * 2", long_file.read_text(encoding="utf-8"))

    async def test_write_file_overwrite_flag(self):
        target = self.root / "small.py"
        target.write_text("x = 1\n", encoding="utf-8")
        result, _ = await self.invoke([
            tool_call("write_file", path="small.py", content="x = 2\n"),
            tool_call("write_file", path="small.py", content="x = 3\n", overwrite=True),
            finish(evidence_ids=[2]),
        ])
        self.assertEqual(result["outcome"], "completed")
        self.assertEqual(result["tool_runs"][0]["failure_kind"], "already_exists")
        self.assertEqual(result["tool_runs"][1]["status"], "ok")
        self.assertEqual(target.read_text(encoding="utf-8"), "x = 3\n")

    async def test_evicted_read_file_can_be_reread_without_duplicate_or_stall(self):
        (self.root / "alpha.py").write_text("ALPHA_MARKER = 1\n" + "# a\n" * 500, encoding="utf-8")
        (self.root / "beta.py").write_text("BETA_MARKER = 2\n" + "# b\n" * 600, encoding="utf-8")
        (self.root / "gamma.py").write_text("GAMMA_MARKER = 3\n" + "# c\n" * 600, encoding="utf-8")
        tight = self.settings.model_copy(update={"loop_context_chars": 4500})

        result, model = await self.invoke([
            tool_call("read_file", path="alpha.py"),
            tool_call("read_file", path="beta.py"),
            tool_call("read_file", path="gamma.py"),
            tool_call("read_file", path="alpha.py"),
            finish(evidence_ids=[4]),
        ], settings=tight)
        self.assertEqual(result["outcome"], "completed")
        reread = result["tool_runs"][3]
        self.assertEqual(reread["status"], "ok")
        self.assertNotIn("failure_kind", reread)
        self.assertNotIn("progress", reread)
        self.assertIn("ALPHA_MARKER = 1", reread["stdout"])
        final_messages = model.await_args_list[-1].args[0]
        self.assertIn("ALPHA_MARKER = 1", json.dumps(final_messages, ensure_ascii=False))

    async def test_large_reasoning_content_does_not_evict_latest_exchange(self):
        (self.root / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
        thinking_settings = self.settings.model_copy(update={
            "deepseek_reasoning_effort": "high",
            "loop_context_chars": 6000,
        })
        first_reply = {
            "role": "assistant",
            "content": None,
            "reasoning_content": "思考过程 " * 3500,
            "tool_calls": [{
                "type": "function",
                "id": "call_read_1",
                "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})},
            }],
        }
        result, model = await self.invoke([first_reply, finish(evidence_ids=[1])], settings=thinking_settings)
        self.assertEqual(result["outcome"], "completed")
        second_request_messages = model.await_args_list[1].args[0]
        tool_msgs = [m for m in second_request_messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("def hello():", tool_msgs[0]["content"])

    async def test_stalled_context_still_preserves_tool_stdout(self):
        read_row = {
            "id": 1, "tool": "read_file", "status": "ok", "path": "app.py",
            "stdout": "def keep_me_visible():\n    return 42\n",
            "progress": "字符 0–40 已大部分读取。",
        }
        exchange = [
            tool_call("read_file", path="app.py"),
            {"role": "tool", "tool_call_id": "call_1", "name_id": 1, "content": json.dumps(read_row)},
        ]
        state = {
            "query": "Fix app.py",
            "history": [],
            "candidates": [],
            "settings": self.settings.model_copy(update={"loop_progress_hint_after": 2}),
            "receipts": [read_row],
            "exchanges": [exchange],
            "stalled": 5,
        }
        messages, kept = context(state, native=True)
        self.assertEqual(len(kept), 1)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("keep_me_visible", tool_msgs[0]["content"])

    async def test_file_outline_and_numbered_read_file_on_long_code(self):
        lines = [f"pad_{i:04d} = {i}\n" for i in range(1, 1180)]
        lines.extend([
            "class InventoryService:\n",
            "    def reserve(self, item_id, qty):\n",
            "        return qty\n",
            "@app.post('/api/orders')\n",
            "async def create_order(payload):\n",
            "    return payload\n",
        ])
        target = self.root / "service_big.py"
        target.write_text("".join(lines), encoding="utf-8")

        result, _ = await self.invoke([
            tool_call("file_outline", path="service_big.py"),
            tool_call("read_file", path="service_big.py", start_line=1180, end_line=1185, numbered=True),
            tool_call("read_file", path="service_big.py", start_line=1180, end_line=1185, numbered=False),
            tool_call("apply_patch", path="service_big.py", old="        return qty", new="        return max(0, qty)"),
            finish(evidence_ids=[1, 3, 4]),
        ])
        self.assertEqual(result["outcome"], "completed")
        outline = result["tool_runs"][0]
        self.assertEqual(outline["status"], "ok")
        self.assertIn("class InventoryService", outline["stdout"])
        self.assertIn("def reserve(self, item_id, qty)", outline["stdout"])
        self.assertIn("async def create_order(payload)", outline["stdout"])
        self.assertIn("L1180-", outline["stdout"])

        numbered_read = result["tool_runs"][1]
        self.assertTrue(numbered_read["numbered"])
        self.assertIn("1180: class InventoryService:", numbered_read["stdout"])
        self.assertIn("1181:     def reserve(self, item_id, qty):", numbered_read["stdout"])

        raw_read = result["tool_runs"][2]
        self.assertNotIn("numbered", raw_read)
        self.assertTrue(raw_read["stdout"].startswith("class InventoryService:"))
        self.assertIn("return max(0, qty)", target.read_text(encoding="utf-8"))

    async def test_file_outline_handles_syntax_error_and_non_python_files(self):
        (self.root / "broken.py").write_text("def good():\n    pass\n\ndef bad(:\n    return 1\n", encoding="utf-8")
        (self.root / "README.md").write_text("# Title\nIntro\n## Usage\nRun\n", encoding="utf-8")
        (self.root / "app.js").write_text("export async function loadOrders() {\n  return [];\n}\n", encoding="utf-8")
        (self.root / "index.html").write_text("<html>\n<h1>Shop</h1>\n<form id='order'>\n</form>\n<script>\nfunction submitOrder() {}\n</script>\n</html>\n", encoding="utf-8")

        result, _ = await self.invoke([
            tool_call("file_outline", path="broken.py"),
            tool_call("file_outline", path="README.md"),
            tool_call("file_outline", path="app.js"),
            tool_call("file_outline", path="index.html"),
            finish(evidence_ids=[1, 2, 3, 4]),
        ])
        self.assertEqual(result["outcome"], "completed")
        self.assertIn("L1: def good():", result["tool_runs"][0]["stdout"])
        self.assertIn("L4: def bad(:", result["tool_runs"][0]["stdout"])
        self.assertIn("L3: ## Usage", result["tool_runs"][1]["stdout"])
        self.assertIn("L1: export async function loadOrders()", result["tool_runs"][2]["stdout"])
        self.assertIn("L6: function submitOrder()", result["tool_runs"][3]["stdout"])
