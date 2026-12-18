import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from agentproject.config import Settings
from agentproject.runtime.agent_loop import decide, report
from agentproject.runtime.audit import record
from agentproject.runtime.llm import _formatted


class ReliabilityReviewTests(IsolatedAsyncioTestCase):
    async def test_native_schema_is_not_duplicated_in_local_prompt(self):
        settings = Settings(_env_file=None, provider="lm_studio", structured_output=True, log_enabled=False)
        retry = AsyncMock(return_value='{"answer":"ok"}')
        messages = [{"role": "user", "content": "hello"}]
        with patch("agentproject.runtime.llm._retry", retry):
            await _formatted(messages, settings, {"type": "object"})
        self.assertEqual(retry.await_args.args[0], messages)
        self.assertEqual(retry.await_args.args[2]["type"], "json_schema")

    async def test_schema_survives_custom_provider_and_disabled_response_format(self):
        for provider in ("lm_studio",):
            settings = Settings(_env_file=None, provider=provider, structured_output=False,
                                log_enabled=False)
            retry = AsyncMock(return_value='{"answer":"ok"}')
            with patch("agentproject.runtime.llm._retry", retry):
                await _formatted([{"role": "user", "content": "hello"}], settings,
                                 {"type": "object", "additionalProperties": False})
            self.assertIn('"additionalProperties":false', retry.await_args.args[0][-1]["content"])
            self.assertEqual(retry.await_count, 1)

    async def test_invalid_json_then_extra_field_receive_actionable_feedback(self):
        settings = Settings(_env_file=None, provider="custom", log_enabled=False)
        state = {"settings": settings, "query": "explain", "history": [], "candidates": [],
                 "deadline": monotonic() + 30}
        for response, expected in [('{} "', "JSON"), ('{"answer":"cannot","status":"failed"}', "status")]:
            with patch("agentproject.runtime.agent_loop.complete", AsyncMock(return_value=response)):
                result = await decide(state)
            self.assertEqual(result["next_node"], "decide")
            self.assertIn(expected, result["feedback"])
            self.assertNotIn(response, result["feedback"])
        with patch("agentproject.runtime.agent_loop.complete", AsyncMock(return_value='{"answer":"ok"}')):
            corrected = await decide({**state, **result})
        self.assertEqual(corrected["proposal"], "ok")

    async def test_successful_unrelated_check_cannot_erase_failed_check(self):
        change = {"path": "patched.py"}
        workspace = Mock()
        workspace.verified_changes.return_value = [change]
        rows = [
            {"id": 0, "tool": "write_file", "status": "ok", "evidence": True, "changes": [change]},
            {"id": 1, "tool": "run_command", "status": "failed", "evidence": False,
             "verification": "test", "command_key": "suite-a", "exit_code": 1, "revision": 0},
            {"id": 2, "tool": "run_command", "status": "ok", "evidence": True,
             "verification": "test", "command_key": "suite-b", "exit_code": 0, "revision": 0},
        ]
        result = await report({"workspace": workspace, "receipts": rows, "declared_status": "completed",
                               "proposal": "all done"})
        self.assertEqual(result["outcome"], "partial")
        self.assertNotIn("all done", result["answer"])
        rows.append({**rows[2], "id": 3, "command_key": "suite-a"})
        repaired = await report({"workspace": workspace, "receipts": rows, "declared_status": "completed",
                                 "proposal": "verified"})
        self.assertEqual(repaired["outcome"], "completed")

    async def test_inactive_model_credentials_are_redacted_from_text(self):
        with TemporaryDirectory() as tmp:
            settings = Settings(_env_file=None, log_enabled=True, log_dir=Path(tmp), api_key="active-placeholder",
                                glm_api_key="inactive-placeholder")
            record(settings, "test", content="echo inactive-placeholder")
            text = next(Path(tmp).glob("*.log")).read_text(encoding="utf-8")
        self.assertNotIn("inactive-placeholder", text)
        self.assertEqual(json.loads(text)["content"], "echo [REDACTED]")
