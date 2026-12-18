import time
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.platform_core import issue


def config(path):
    return Settings(
        _env_file=None,
        database_path=path / "agent.db",
        log_enabled=False,
        mcp_enabled=False,
        memory_dream_enabled=False,
        memory_backend="sqlite",
        active_model="lm_studio",
        base_url="http://127.0.0.1:1234/v1",
    )


def wait(client):
    for _ in range(180):
        row = client.get("/api/jobs").json()[0]
        if row["status"] not in ("running", "queued"):
            return row
        time.sleep(0.05)
    raise AssertionError(row)


def test_isolation(tmp_path):
    cfg = config(tmp_path)
    owner, guest = [{"Authorization": "Bearer " + issue(cfg, u)} for u in ("alice", "bob")]
    with patch("agentproject.main.get_settings", return_value=cfg), TestClient(app) as c:
        assert c.get("/api/models").status_code == 401
        c.post("/api/memories", headers=owner, json={"content": "owner only"}).raise_for_status()
        with (
            patch(
                "agentproject.runtime.agent_loop.complete_tools",
                AsyncMock(return_value={"content": "hi"}),
            ),
            patch(
                "agentproject.runtime.agent_loop.complete",
                AsyncMock(return_value='{"answer":"hi"}'),
            ),
        ):
            c.post("/api/chat", headers=owner, json={"message": "hello"}).raise_for_status()
        assert c.get("/api/conversations", headers=owner).json()
        job = (
            c.post("/api/jobs", headers=owner, json={"message": "hi", "token_budget": 1})
            .raise_for_status()
            .json()["id"]
        )
        file = (
            c.post("/api/files", headers=owner, files={"file": ("a.txt", b"secret")})
            .raise_for_status()
            .json()["id"]
        )
        role = (
            c.post(
                "/api/platform/agents",
                headers=owner,
                json={"name": "draft", "instructions": "write"},
            )
            .raise_for_status()
            .json()["id"]
        )
        pid = (
            c.post("/api/platform/projects", headers=owner, json={"name": "other"})
            .raise_for_status()
            .json()["id"]
        )
        for h in (guest, {**owner, "X-Project-ID": pid}):
            assert c.get("/api/memories", headers=h).raise_for_status().json() == []
            assert c.get("/api/conversations", headers=h).raise_for_status().json() == []
            assert c.get("/api/jobs/" + job, headers=h).status_code == 404
            assert c.get("/api/files", headers=h).json() == []
            assert c.get("/api/files/" + file + "/text", headers=h).status_code >= 400
            assert c.get("/api/platform", headers=h).json()["agents"] == []
            assert (
                c.post(
                    "/api/jobs", headers=h, json={"message": "go", "agent_chain": [role]}
                ).status_code
                == 422
            )
        for project in ("main", pid):
            assert (
                c.get("/api/platform", headers={**guest, "X-Project-ID": project}).status_code
                == 403
            )
        assert c.post("/api/mcp", headers=guest, json={}).status_code == 403
        assert (
            c.post(
                "/api/platform/agents",
                headers=guest,
                json={"name": "x", "instructions": "hi", "model": "deepseek-flash"},
            ).status_code
            == 422
        )
        assert len(c.get("/api/models", headers=guest).json()["models"]) == 1
        issue(cfg, "bob")
        assert c.get("/api/files", headers=guest).status_code == 401
    with patch("agentproject.main.get_settings", return_value=cfg), TestClient(app) as c:
        assert c.get("/api/platform", headers=owner).json()["agents"][0]["id"] == role


def test_chain(tmp_path):
    cfg = config(tmp_path)
    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch(
            "agentproject.runtime.agent_loop.complete_tools",
            AsyncMock(return_value={"content": "hi"}),
        ),
        patch(
            "agentproject.runtime.agent_loop.complete", AsyncMock(return_value='{"answer":"hi"}')
        ),
        TestClient(app) as c,
    ):
        fid = (
            c.post("/api/files", files={"file": ("e.txt", b"evidence")})
            .raise_for_status()
            .json()["id"]
        )
        ids = [
            c.post(
                "/api/platform/agents",
                json={
                    "name": n,
                    "instructions": "go",
                    "tools": "text" if n == "finish" else "selected",
                },
            )
            .raise_for_status()
            .json()["id"]
            for n in ("draft", "review", "finish")
        ]
        key = (
            c.post("/api/jobs", json={"message": "go", "agent_chain": ids, "attachment_ids": [fid]})
            .raise_for_status()
            .json()["id"]
        )
        c.delete("/api/platform/agents/" + ids[-1]).raise_for_status()
        row = wait(c)
        assert row["status"] == "completed", row
        result = c.get("/api/jobs/" + key).json()
        assert [r["role"] for r in result["handoffs"]] == ["draft", "review", "finish"]
        assert [h["attachments"] for h in result["handoffs"]] == [[fid], [fid], []]
        assert all(r["answer"] == "hi" for r in result["handoffs"])


def test_no_transmission(tmp_path):
    cfg = config(tmp_path)
    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch("httpx.AsyncClient.post", AsyncMock()) as post,
        TestClient(app) as c,
    ):
        assert (
            c.post("/api/jobs", json={"model_id": "deepseek-flash", "message": "hi"}).status_code == 422
        )
        c.post("/api/jobs", json={"message": "hello", "token_budget": 1}).raise_for_status()
        row = wait(c)
        assert row["status"] == "failed" and "Budget" in row["error"], row
        post.assert_not_called()


def test_budget_across_roles_and_restart(tmp_path):
    from httpx import Request, Response

    cfg = config(tmp_path)
    reply = Response(
        200,
        request=Request("POST", cfg.base_url),
        json={"choices": [{"message": {"role": "assistant", "content": '{"answer":"hi"}'}}]},
    )
    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch("httpx.AsyncClient.post", AsyncMock(return_value=reply)) as send,
    ):
        with TestClient(app) as c:
            role = c.post(
                "/api/platform/agents", json={"name": "one", "instructions": "go"}
            ).json()["id"]
            key = (
                c.post(
                    "/api/jobs",
                    json={"message": "hello", "max_calls": 1, "agent_chain": [role, role]},
                )
                .raise_for_status()
                .json()["id"]
            )
            row = wait(c)
            assert (
                row["calls"] == row["batch"] == 1
                and row["tokens"] > 0
                and row["status"] == "failed"
            ), row
        with TestClient(app) as c:
            c.post("/api/jobs/" + key + "/resume").raise_for_status()
            assert wait(c)["status"] == "failed"
        assert send.await_count == 1
