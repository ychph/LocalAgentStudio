import json
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.runtime import context_window as cw
from agentproject.storage.db import connect


def test_context_roundtrip(tmp_path):
    cfg = Settings(
        _env_file=None,
        database_path=tmp_path / "db",
        log_enabled=False,
        mcp_enabled=False,
        memory_dream_enabled=False,
        memory_backend="sqlite",
        lm_studio_context_length=16384,
    )
    cls = httpx.AsyncClient
    bodies = []
    outputs = iter(
        [
            {"answer": "ok"},
            {"answer": "ok"},
            {"tool": "recall_message", "arguments": {"query": "needle"}},
            {"answer": "found"},
        ]
    )

    def reply(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(next(outputs))}, "finish_reason": "stop"}
                ]
            },
        )

    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch("agentproject.main.enqueue", return_value="skipped"),
        patch(
            "httpx.AsyncClient",
            side_effect=lambda **kw: cls(transport=httpx.MockTransport(reply), **kw),
        ),
        TestClient(app) as client,
    ):
        text = (
            "开头。"
            + "背景信息。" * 330
            + "必须保留端口 8123。禁止使用公网。不能覆盖文件。"
            + "背景信息。" * 45
            + "needle。"
            + "背景信息。" * 40
        )
        first = client.post("/api/chat", json={"message": text}).raise_for_status().json()
        cid = first["conversation_id"]
        client.post(
            "/api/chat", json={"message": "second", "conversation_id": cid}
        ).raise_for_status()
        assert text in bodies[-1]["messages"][1]["content"]
        third = (
            client.post(
                "/api/chat",
                json={"message": "find", "conversation_id": cid, "compact_context": True},
            )
            .raise_for_status()
            .json()
        )
        assert third["answer"] == "found"
        assert "needle" not in bodies[-2]["messages"][1]["content"]
        assert "8123" in bodies[-2]["messages"][1]["content"]
        assert "needle" in json.dumps(bodies[-1]["messages"])
        usage = third["context_usage"]
        assert (
            usage["manual"]
            and usage["summary_count"]
            and usage["original"] > usage["history_tokens"]
        )
        response = client.get("/api/context/" + third["assistant_id"])
        assert response.json() == bodies[-1]
        assert response.headers["cache-control"] == "no-store"
        with connect(cfg.database_path) as db:
            assert db.execute(
                "SELECT body FROM context_excerpts WHERE message_id=?", (first["turn_id"],)
            ).fetchone()
            assert (
                db.execute(
                    "SELECT content FROM messages WHERE id=?", (first["turn_id"],)
                ).fetchone()[0]
                == text
            )


def test_budget_and_redaction():
    s = Settings(
        _env_file=None,
        api_key="private-key-123",
        lm_studio_context_length=2048,
        max_output_tokens=900,
    )
    turn = {"info": {}}
    handle = cw.active.set(turn)
    try:
        body = {"request": "preserve private-key-123", "recent_context": ["hello " * 4000]}
        payload = {
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": json.dumps(body)},
            ]
        }
        cw.measure(payload, s)
        sent = json.loads(payload["messages"][1]["content"])
        assert sent["request"] == body["request"] and not sent["recent_context"]
        assert "private-key-123" not in str(turn)
        assert not turn["info"]["over_budget"]
    finally:
        cw.active.reset(handle)


def test_excerpt_retention():
    facts = ["必须使用端口 8123。", "禁止删除旧文件。", "保留 V13.2 配置。", "不要访问外网。"]
    texts = ["背景描述。" * 80 + fact + "补充说明。" * 80 for fact in facts]
    compressed = [cw.excerpt(t) for t in texts]
    assert all(f in c for f, c in zip(facts, compressed, strict=True))
    assert cw.count(compressed) < cw.count(texts)


def test_short_turn_and_isolated_window(tmp_path):
    from agentproject.models import ChatRequest

    s = Settings(
        _env_file=None, database_path=tmp_path / "db", context_windows={"x": 8192}, model="x"
    )
    assert cw.window(s) == 8192
    with connect(s.database_path) as db:
        result = cw.prepare(
            db,
            [
                {},
                {"id": "a" * 36, "role": "user", "content": "short", "body": None, "tokens": None},
            ],
            ChatRequest(message="more", compact_context=True),
            s,
        )
    assert result["summary"] == []
    assert result["recent"] == [{"role": "user", "content": "short"}]
    assert cw.lookup([], "short", 0)["count"] == 0
