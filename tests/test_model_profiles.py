import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.runtime.agent_loop import context
from agentproject.runtime.llm import ModelError, complete, complete_tools, track_attempts


class ProfileTests(TestCase):
    def test_manual_switch_keeps_credentials_separate(self):
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / ".env"
            config.write_text("AGENT_ACTIVE_MODEL=deepseek\nAGENT_MODEL=agent-qwen\n"
                              "AGENT_API_KEY=local-placeholder\nDEEPSEEK_API_KEY=cloud-placeholder\n")
            with patch.dict("os.environ", {}, clear=True):
                raw = Settings(_env_file=config)
            cloud = raw.for_model()
            self.assertEqual((cloud.provider, cloud.base_url, cloud.model, cloud.api_key),
                             ("deepseek", "https://api.deepseek.com", "deepseek-flash", "cloud-placeholder"))
            local = raw.for_model("lm_studio")
            self.assertEqual((local.provider, local.model, local.api_key),
                             ("lm_studio", "agent-qwen", "local-placeholder"))
            self.assertEqual(cloud.database_path, local.database_path)
            self.assertIsNone(Settings(_env_file=None).active_model)

    def test_invalid_profile_fails_before_a_request(self):
        with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
            Settings(_env_file=None, active_model="deepseek", deepseek_api_key="").for_model()
        with self.assertRaisesRegex(ValueError, "本机"):
            Settings(_env_file=None, base_url="https://example.com").for_model("lm_studio")


class DeepSeekProtocolTests(IsolatedAsyncioTestCase):
    async def test_glm_length_discards_partial_action_and_retries_once(self):
        original = httpx.AsyncClient
        payloads = []

        def respond(req):
            payloads.append(json.loads(req.content))
            first = len(payloads) == 1
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "length" if first else "stop",
                "message": {"content": '{"kind":"ACT"}' if first else '{"kind":"ANSWER","answer":"ok"}'},
            }]})
        settings = Settings(_env_file=None, active_model="glm", glm_api_key="dummy",
                            log_enabled=False).for_model()
        with (patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kw: original(
                    transport=httpx.MockTransport(respond), **kw)),
              track_attempts() as attempts):
            result = await complete([{"role":"user","content":"hello"}], settings, schema={})
        self.assertEqual(json.loads(result)["kind"], "ANSWER")
        self.assertEqual([a["finish_reason"] for a in attempts], ["length", "stop"])
        self.assertEqual([p["max_tokens"] for p in payloads], [3072, 6144])
        self.assertTrue(all(p["thinking"] == {"type":"enabled"} and p["reasoning_effort"] == "low"
                            for p in payloads))

    async def test_retry_rate_limit_then_thinking_response_and_usage(self):
        original = httpx.AsyncClient
        payloads = []

        def respond(req):
            payloads.append(json.loads(req.content))
            if len(payloads) == 1:
                return httpx.Response(429, headers={"Retry-After": "2"})
            return httpx.Response(200, json={
                "choices": [{"message": {"content": '{"kind":"ANSWER","answer":"OK"}',
                                         "reasoning_content": "NOT PUBLIC"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
                          "completion_tokens_details": {"reasoning_tokens": 15}},
            })
        s = Settings(_env_file=None, active_model="deepseek", deepseek_api_key="dummy",
                     deepseek_max_retries=1, deepseek_reasoning_effort="low").for_model()
        with (patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kw: original(
                transport=httpx.MockTransport(respond), **kw)),
              patch("agentproject.runtime.llm.asyncio.sleep") as sleep,
              patch("agentproject.runtime.llm.record") as log,
              track_attempts() as attempts):
            result = await complete([{"role": "user", "content": "Hello"}], s, schema={})
        self.assertEqual(json.loads(result)["answer"], "OK")
        sleep.assert_awaited_once_with(2)
        self.assertEqual(payloads[1]["thinking"], {"type": "enabled"})
        self.assertEqual(payloads[1]["reasoning_effort"], "low")
        self.assertNotIn("temperature", payloads[1])
        self.assertNotIn("tools", payloads[1])
        self.assertNotIn("NOT PUBLIC", str(log.call_args_list))
        self.assertEqual([a["status_code"] for a in attempts], [429, 200])
        self.assertEqual(attempts[1]["usage"]["reasoning_tokens"], 15)

    async def test_auth_failure_is_not_retried_and_timeout_is_bounded(self):
        original = httpx.AsyncClient
        s = Settings(_env_file=None, active_model="deepseek", deepseek_api_key="dummy",
                     deepseek_max_retries=1, deepseek_length_retry_tokens=0, log_enabled=False).for_model()
        for mode, count, message in [("auth", 1, "认证失败"), ("timeout", 2, "超时"),
                                     ("malformed", 1, "请求失败"), ("length", 1, "Token 上限")]:
            def respond(req):
                if mode == "timeout":
                    raise httpx.ReadTimeout("private", request=req)
                if mode == "auth":
                    return httpx.Response(401, text="private")
                if mode == "length":
                    return httpx.Response(200, json={"choices": [
                        {"message": {"content": "{partial"}, "finish_reason": "length"}]})
                return httpx.Response(200, text="not json")
            with (patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kw: original(
                    transport=httpx.MockTransport(respond), **kw)),
                  patch("agentproject.runtime.llm.asyncio.sleep"),
                  track_attempts() as attempts,
                  self.assertRaisesRegex(ModelError, message)):
                await complete([{"role": "user", "content": "Hello"}], s)
            self.assertEqual(len(attempts), count)

    async def test_native_truncation_retries_without_replaying_partial_tool_calls(self):
        payloads = []
        original = httpx.AsyncClient
        user = [{"role": "user", "content": "Build."}]
        tools = [{"type": "function", "function": {"name": "write_file"}}]

        def respond(request):
            payloads.append(json.loads(request.content))
            first = len(payloads) == 1
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "length" if first else "tool_calls",
                "message": {"reasoning_content": "private", "tool_calls": [
                    {"id": "partial" if first else "complete", "type": "function",
                     "function": {"name": "write_file", "arguments": "{" if first else "{}"}}
                ]},
            }]})

        settings = Settings(_env_file=None, active_model="deepseek", deepseek_api_key="dummy",
                            deepseek_reasoning_effort="low", log_enabled=False).for_model()
        with (patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kw: original(
                    transport=httpx.MockTransport(respond), **kw)), track_attempts(2) as attempts):
            result = await complete_tools(user, settings, tools)
        self.assertEqual(result["tool_calls"][0]["id"], "complete")
        self.assertEqual([row["finish_reason"] for row in attempts], ["length", "tool_calls"])
        self.assertEqual([item["max_tokens"] for item in payloads], [1536, 8192])
        self.assertTrue(all(item["messages"] == user and item["reasoning_effort"] == "low" for item in payloads))

    async def test_deepseek_keeps_recent_complete_exchange_and_fixed_goal(self):
        settings = Settings(_env_file=None, provider="deepseek", deepseek_reasoning_effort="low",
                            loop_context_chars=4200)
        old = [{"role": "assistant", "reasoning_content": "old" * 1800, "tool_calls": [{"id": "old"}]},
               {"role": "tool", "tool_call_id": "old", "name_id": 1, "content": "{}"}]
        recent = [{"role": "assistant", "reasoning_content": "kept in full", "tool_calls": [{"id": "latest"}]},
                  {"role": "tool", "tool_call_id": "latest", "name_id": 2, "content": "{}"}]
        state = {"settings": settings, "query": "Keep this original goal.", "history": [], "candidates": []}
        before, _ = context(state, native=True)
        after, retained = context({**state, "exchanges": [old, recent], "feedback": "retry"}, native=True)
        self.assertEqual(after[:2], before)
        self.assertEqual(retained, [recent])
        self.assertEqual(after[2]["reasoning_content"], "kept in full")
        self.assertEqual(after[3]["tool_call_id"], "latest")
        self.assertNotIn("name_id", after[3])
        self.assertEqual(after[-1]["role"], "system")

    async def test_json_mode_uses_same_endpoint_for_blank_fallback(self):
        requests = []
        original = httpx.AsyncClient

        def respond(req):
            requests.append((req, json.loads(req.content)))
            return httpx.Response(200, json={"choices": [{"message": {
                "content": " " if len(requests) == 1 else '{"kind":"ANSWER","answer":"OK"}'
            }, "finish_reason": "stop"}]})

        raw = Settings(_env_file=None, active_model="deepseek", deepseek_api_key="dummy",
                       log_enabled=False)
        with patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kw: original(
                transport=httpx.MockTransport(respond), **kw)):
            result = await complete([{"role": "user", "content": "Hello"}], raw.for_model(), schema={})
        self.assertEqual(json.loads(result)["answer"], "OK")
        self.assertEqual(len(requests), 2)
        self.assertTrue(all(str(req.url) == "https://api.deepseek.com/chat/completions" and
                            req.headers["authorization"] == "Bearer dummy" for req, _ in requests))
        self.assertEqual(requests[0][1]["response_format"], {"type": "json_object"})
        self.assertEqual(requests[0][1]["thinking"], {"type": "disabled"})
        self.assertNotIn("response_format", requests[1][1])


class CloudAgentTests(TestCase):
    def test_same_graph_runs_python_and_only_shares_history_when_enabled(self):
        original = httpx.AsyncClient
        requests = []

        def respond(req):
            payload = json.loads(req.content)
            requests.append(payload)
            messages = payload["messages"]
            message = {"content": "OK"}
            if json.loads(messages[1]["content"])["request"].startswith("Run Python"):
                received = any(m["role"] == "tool" for m in messages)
                name = "finish_task" if received else "run_python"
                arguments = ({"answer": "42", "status": "completed"} if received else
                             {"filename": "profile_test.py", "source": "print(42)"})
                message = {"content": None, "tool_calls": [{
                    "id": "tool_" + name, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }]}
            return httpx.Response(200, json={"choices": [{"message": message}]})

        with TemporaryDirectory() as tmp:
            settings = Settings(_env_file=None, database_path=Path(tmp) / "agent.sqlite3", log_enabled=False,
                                memory_backend="sqlite", active_model="deepseek", deepseek_api_key="dummy")
            with (patch("agentproject.main.get_settings", return_value=settings) as config,
                  patch("agentproject.runtime.llm.httpx.AsyncClient", lambda **kw: original(
                      transport=httpx.MockTransport(respond), **kw)),
                  TestClient(app) as client):
                first = client.post("/api/chat", json={"message": "Synthetic history marker"}).json()
                status = client.get("/api/status").json()
                self.assertEqual(status["model"], "deepseek-flash")
                self.assertFalse(status["includes_saved_context"])
                self.assertNotIn("dummy", json.dumps(status))
                req = {"message": "Run Python and print 42.", "conversation_id": first["conversation_id"]}
                second = client.post("/api/chat", json=req).json()
                self.assertEqual(second["goal_status"], "evidence_available")
                self.assertEqual(second["python_runs"][0]["stdout"].strip(), "42")
                self.assertNotIn("Synthetic history marker", json.dumps(requests[-1]))
                config.return_value = settings.model_copy(update={"deepseek_include_context": True})
                client.post("/api/chat", json={"message": "Tell me more.", "conversation_id": first["conversation_id"]})
                self.assertIn("Synthetic history marker", json.dumps(requests[-1]))
