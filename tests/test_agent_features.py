"""附件、技能与 MCP 工具在统一执行循环中的可用性。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentproject import mcp_bridge, skills
from agentproject.config import Settings
from agentproject.permissions import PermissionManager
from agentproject.runtime.agent_loop import agent
from agentproject.storage.db import initialize
from agentproject.tools import attachments as store


def call(tool, **arguments):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "type": "function", "id": f"call_{tool}",
        "function": {"name": tool, "arguments": json.dumps(arguments)},
    }]}


def finish(answer="已读取附件。", status="completed", **kwargs):
    return call("finish_task", answer=answer, status=status, **kwargs)


class FeatureTurnTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = Settings(
            _env_file=None, provider="glm", base_url="https://glm.example/v1", api_key="dummy",
            log_enabled=False, workspace_roots=[self.root], database_path=self.root / "agent.sqlite3",
            skills_dir=self.root / "skills", permission_max_mode="full-access",
            permission_admin_token="test-admin",
        )
        initialize(self.settings.database_path)
        self.attachment = store.save_upload(self.settings, "方案.md", "# 方案\n先做 A，再做 B。".encode())
        skills.create(self.settings, "report", "写报告", "# 步骤\n1. 列提纲")

    async def invoke(self, responses, **overrides):
        responses = list(responses)
        # The loop may ask again after a rejected finish; repeat the last turn.
        while len(responses) < 6:
            responses.append(responses[-1])
        model = AsyncMock(side_effect=responses)
        manager = PermissionManager()
        grant = manager.change(self.settings, "fixture", "workspace", str(self.root), "test-admin")
        permission = manager.start(self.settings, "fixture", "workspace", str(self.root), grant.token)
        with patch("agentproject.runtime.agent_loop.complete_tools", model):
            result = await agent.ainvoke({
                "query": "看一下附件和技能。", "history": [], "candidates": [],
                "workdir": str(self.root), "permission": permission, "settings": self.settings,
                "attachment_ids": [self.attachment["id"]], "skill_names": ["report"],
                **overrides,
            })
        return result, model

    async def test_attachment_and_skill_tools_are_registered(self):
        result, model = await self.invoke([
            call("list_attachments"),
            call("read_attachment", attachment_id=self.attachment["id"]),
            call("use_skill", name="report"),
            finish(evidence_ids=[2]),
        ])
        names = [tool["function"]["name"] for tool in model.call_args.args[2]]
        self.assertIn("read_attachment", names)
        self.assertIn("list_skills", names)
        receipts = {row["tool"]: row for row in result["tool_runs"]}
        self.assertIn("方案.md", result["tool_runs"][0]["stdout"])
        self.assertIn("先做 A", receipts["read_attachment"]["stdout"])
        self.assertEqual(receipts["use_skill"]["status"], "ok")

    async def test_prompt_lists_attachment_and_skill_body(self):
        _result, model = await self.invoke([finish()])
        system = model.call_args.args[0][0]["content"]
        self.assertIn("方案.md", system)
        self.assertIn("列提纲", system)

    async def test_unknown_attachment_is_ignored(self):
        _result, model = await self.invoke([finish()], attachment_ids=["missing"])
        system = model.call_args.args[0][0]["content"]
        self.assertNotIn("方案.md", system)

    async def test_mcp_tools_are_exposed_and_called(self):
        mcp_bridge.add_server(self.settings, "remote", "http", url="http://127.0.0.1:9/mcp")
        with patch.object(mcp_bridge, "catalogue", AsyncMock(return_value=[{
            "server": "remote", "transport": "http",
            "tool": {"name": "lookup", "description": "查表",
                     "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
        }])), patch.object(mcp_bridge, "call_tool", AsyncMock(return_value={
            "status": "ok", "has_data": True, "stdout": "远程结果"})):
            result, model = await self.invoke([
                call("mcp__remote__lookup", q="abc"),
                finish(evidence_ids=[1]),
            ])
        names = [tool["function"]["name"] for tool in model.call_args.args[2]]
        self.assertIn("mcp__remote__lookup", names)
        receipts = {row["tool"]: row for row in result["tool_runs"]}
        self.assertEqual(receipts["mcp__remote__lookup"]["stdout"], "远程结果")
