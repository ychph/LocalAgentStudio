import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.runtime.workbench import probe


def read_events(response):
    assert response.headers["content-type"].startswith("text/event-stream")
    return [(headers[0][7:], json.loads(headers[1][6:])) for frame in response.text.split("\n\n")
            if (headers := frame.splitlines()) and headers[0].startswith("event: ")]


class WorkbenchTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        cfg = Settings(_env_file=None, database_path=Path(temp.name) / "agent.sqlite3",
                       model="agent-qwen", memory_backend="sqlite", deepseek_api_key="test-secret",
                       log_enabled=False)
        installed = patch("agentproject.main.get_settings", return_value=cfg)
        installed.start()
        self.addCleanup(installed.stop)
        self.client = self.enterContext(TestClient(app))

    def test_workbench_static_assets_have_browser_compatible_mime_types(self):
        for path, content_type in (("studio.css", "text/css"), ("studio.js", "javascript"),
                                   ("markdown.js", "javascript"), ("studio.svg", "image/svg+xml")):
            response = self.client.get("/assets/" + path)
            self.assertEqual(response.status_code, 200)
            self.assertIn(content_type, response.headers["content-type"])

    def test_glm_profile_uses_separate_key_and_excludes_history_by_default(self):
        from agentproject.runtime.workbench import model_list, resolve
        config = Settings(_env_file=None, glm_api_key="glm-placeholder", deepseek_api_key="ds-placeholder")
        selected = resolve(config, "glm-5.3-flash")
        self.assertEqual(selected.api_key, "glm-placeholder")
        self.assertEqual(selected.base_url, "https://open.bigmodel.cn/api/paas/v4")
        self.assertFalse(selected.includes_saved_context())
        self.assertNotIn("glm-placeholder", str(model_list(config)))

    def test_missing_cloud_key_does_not_prevent_local_fallback(self):
        from agentproject.main import get_settings
        cfg = get_settings().model_copy(update={"active_model": "deepseek"})
        with patch("agentproject.main.get_settings", return_value=Settings(
                   _env_file=None, database_path=cfg.database_path, active_model="deepseek",
                   deepseek_api_key="", model="agent-qwen")):
            models = self.client.get("/api/models").json()
            self.assertEqual(models["default"], "deepseek-flash")
            self.assertTrue(models["models"][0]["configured"])
            self.assertFalse(models["models"][1]["configured"])
            self.assertEqual(self.client.get("/api/models/deepseek-flash/status").status_code, 503)

    def test_stream_persists_selected_model_and_regeneration_keeps_one_user_message(self):
        models = self.client.get("/api/models").json()
        self.assertEqual({m["id"] for m in models["models"]},
                         {"lm_studio", "deepseek-flash", "deepseek-v4-pro", "glm-5.3-flash"})
        self.assertNotIn("test-secret", str(models))
        with (patch("agentproject.runtime.agent_loop.complete_tools", new_callable=AsyncMock,
                    return_value={"content": "Example"}) as complete,
              patch("agentproject.runtime.agent_loop.complete", new_callable=AsyncMock,
                    return_value='{"answer":"Example"}') as structured):
            events = read_events(self.client.post("/api/chat/stream", json={
                "message": "Hello", "model_id": "deepseek-v4-pro",
            }))
            self.assertEqual(events[0][0], "start")
            self.assertEqual(events[-1][0], "done")
            result = events[-1][1]
            self.assertEqual(complete.call_args.args[1].model, "deepseek-v4-pro")
            self.assertNotIn("request", result["trace"][0])
            conversation = result["conversation_id"]
            self.assertEqual(self.client.get("/api/conversations").json()[0]["model_id"], "deepseek-v4-pro")
            self.client.patch(f"/api/conversations/{conversation}", json={"model_id":"lm_studio", "title":"Renamed"})
            again = read_events(self.client.post("/api/chat/stream", json={
                "conversation_id": conversation, "message": "ignored", "retry_message_id": result["turn_id"],
            }))
            self.assertEqual(again[-1][1]["model"], "agent-qwen")
            self.assertIn("Hello", str(structured.call_args.args[0]))
        messages = self.client.get(f"/api/conversations/{conversation}/messages").json()
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "assistant"])
        self.assertEqual(messages[1]["run"]["model"], "deepseek-v4-pro")
        self.client.patch(f"/api/conversations/{conversation}", json={"archived":True})
        self.assertEqual(self.client.get("/api/conversations").json(), [])
        self.assertEqual(self.client.get("/api/conversations?archived=true").json()[0]["title"], "Renamed")
        blocked = read_events(self.client.post("/api/chat/stream", json={
            "conversation_id":conversation, "message":"Hello again",
        }))
        self.assertEqual(blocked[0][1]["status"], 409)
        self.client.patch(f"/api/conversations/{conversation}", json={"archived":False})
        self.assertEqual(self.client.get("/api/conversations").json()[0]["id"], conversation)

    def test_stream_distinguishes_real_tool_failure_from_completion(self):
        failed = {"status":"error", "stderr":"runner offline", "exit_code":1}
        with (patch("agentproject.runtime.agent_loop.complete", new_callable=AsyncMock, side_effect=[
                    '{"tool":"run_python","arguments":{"filename":"a.py","source":"print(42)"}}',
                    '{"tool":"finish_task","arguments":{"answer":"Runner offline.","status":"failed"}}',
              ]),
              patch("agentproject.runtime.agent_loop.execute", new_callable=AsyncMock, return_value=failed)):
            events = read_events(self.client.post("/api/chat/stream", json={
                "message":"Run Python and print 42.", "model_id":"lm_studio",
            }))
        self.assertTrue(any(not val["receipt"]["evidence"] for _, val in events if "receipt" in val))
        self.assertEqual(events[-1][1]["outcome"], "failed")
        self.assertIn("未产生可用结果", events[-1][1]["reason"])


class ProbeTests(IsolatedAsyncioTestCase):
    async def test_local_down_and_installed_but_not_loaded_are_not_ready(self):
        original = httpx.AsyncClient
        config = Settings(_env_file=None, model="agent-qwen")
        for case in ("offline", "unloaded", "loaded"):
            def reply(req):
                if case == "offline":
                    raise httpx.ConnectError("offline", request=req)
                if req.url.path == "/v1/models":
                    return httpx.Response(200, json={"data":[{"id":"agent-qwen"}]})
                active = [{"id":"agent-qwen"}] if case == "loaded" else []
                return httpx.Response(200, json={"models":[{"type":"llm", "loaded_instances":active}]})
            with patch("agentproject.runtime.workbench.httpx.AsyncClient", lambda **kw: original(
                    transport=httpx.MockTransport(reply), **kw)):
                status = await probe(config)
            self.assertEqual(status["state"], "ready" if case == "loaded" else "error")
