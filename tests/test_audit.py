import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx

from agentproject.config import Settings
from agentproject.runtime.audit import audit_scope
from agentproject.runtime.llm import ModelError, complete


class AuditTest(IsolatedAsyncioTestCase):
    async def test_schema_rejection_falls_back_to_plain_request(self):
        original_client = httpx.AsyncClient
        received = []

        def respond(request):
            payload = json.loads(request.content)
            received.append(payload)
            if "response_format" in payload:
                return httpx.Response(400, json={"error": "unsupported response_format"})
            return httpx.Response(200, json={"choices": [{"message": {"content": "CHAT"}}]})

        with patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **options: original_client(
            transport=httpx.MockTransport(respond), **options,
        )):
            self.assertEqual(await complete([{"role": "user", "content": "test"}],
                Settings(log_enabled=False), schema={"type": "object"}), "CHAT")
        self.assertEqual(len(received), 2)
        self.assertIn("response_format", received[0])
        self.assertNotIn("response_format", received[1])

    async def test_records_actual_model_payloads_and_http_failure_without_key(self):
        original_client = httpx.AsyncClient
        key = "synthetic-credential"
        body = "中文输入\n" + "长" * 1100
        answer = "中文输出\n" + "答" * 1100
        captured = []

        def respond(request):
            captured.append(json.loads(request.content))
            self.assertEqual(request.headers["authorization"], "Bearer " + key)
            if len(captured) == 1:
                return httpx.Response(200, json={
                    "choices": [{"message": {"content": answer}}],
                    "usage": {"total_tokens": 12},
                })
            return httpx.Response(401, json={"error": f"invalid key {key}", "api_key": key})

        def mock_client(**options):
            return original_client(transport=httpx.MockTransport(respond), **options)

        with TemporaryDirectory() as directory:
            settings = Settings(log_enabled=True, log_dir=Path(directory), api_key=key, model="agent-qwen")
            with patch("agentproject.runtime.llm.httpx.AsyncClient", mock_client):
                with audit_scope(turn_id="test-turn", stage="chat"):
                    messages = [{"role": "user", "content": body}]
                    self.assertEqual(await complete(messages, settings), answer)
                    with self.assertRaises(ModelError):
                        await complete(messages, settings)
            files = list(Path(directory).glob("*.log"))
            self.assertTrue(files)
            self.assertRegex(files[0].name, r"^\d{4}-\d{2}-\d{2}-\d{2}\.log$")
            content = "".join(path.read_text(encoding="utf-8") for path in sorted(files))
            rows = [json.loads(line) for line in content.splitlines()]
        self.assertNotIn(key, content)
        self.assertEqual(rows[0]["payload"], captured[0])
        self.assertEqual(rows[1]["payload"]["choices"][0]["message"]["content"], answer)
        self.assertEqual(rows[0]["call_id"], rows[1]["call_id"])
        self.assertEqual(rows[3]["status_code"], 401)
        self.assertEqual(rows[4]["event"], "model.error")
        self.assertTrue(all(row["turn_id"] == "test-turn" and row["stage"] == "chat" for row in rows))
