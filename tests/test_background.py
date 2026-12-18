import time
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app


def local(tmp_path):
    return Settings(
        _env_file=None,
        database_path=tmp_path / "agent.db",
        log_enabled=False,
        mcp_enabled=False,
        memory_dream_enabled=False,
        memory_backend="sqlite",
    )


def settled(client, key):
    for _ in range(150):
        job = next(row for row in client.get("/api/jobs").json() if row["id"] == key)
        if job["status"] not in {"running", "queued"}:
            return job
        time.sleep(0.04)
    raise AssertionError(job)


def test_background_paper(tmp_path):
    cfg = local(tmp_path)
    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch(
            "agentproject.runtime.paper_review.complete",
            AsyncMock(return_value='{"candidates":[]}'),
        ),
        TestClient(app) as client,
    ):
        file = client.post("/api/files", files={"file": ("a.tex", b"test " * 2400)}).json()["id"]
        key = (
            client.post(
                "/api/jobs",
                json={"message": "go", "attachment_ids": [file], "agent_mode": "paper_review"},
            )
            .raise_for_status()
            .json()["id"]
        )
        row = settled(client, key)
        assert row["status"] == "completed" and row["batch"] == 2, row
        assert client.get(f"/api/jobs/{key}").json()["paper_review"]["next_unit"] == 5
        assert client.get("/api/conversations").json() == []


def test_background_general(tmp_path):
    cfg = local(tmp_path)
    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch(
            "agentproject.runtime.agent_loop.complete_tools",
            AsyncMock(return_value={"content": "hi"}),
        ),
        patch(
            "agentproject.runtime.agent_loop.complete", AsyncMock(return_value='{"answer":"hi"}')
        ),
        patch("agentproject.runtime.agent_loop.recall") as recall,
        TestClient(app) as client,
    ):
        key = client.post("/api/jobs", json={"message": "hello"}).raise_for_status().json()["id"]
        row = settled(client, key)
        assert row["status"] == "completed", row
        assert client.get(f"/api/jobs/{key}").json()["answer"] == "hi"
        recall.assert_not_called()
        assert (
            client.post(
                "/api/jobs", json={"message": "go", "permission_mode": "workspace"}
            ).status_code
            == 422
        )


def test_resume_after_restart_skips_completed_nodes(tmp_path):
    from agentproject.runtime import paper_review as paper

    cfg = local(tmp_path)
    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch.object(paper, "inventory", wraps=paper.inventory) as inventory,
        patch.object(
            paper, "complete", AsyncMock(side_effect=[RuntimeError("offline"), '{"candidates":[]}'])
        ),
    ):
        with TestClient(app) as client:
            file = client.post("/api/files", files={"file": ("a.tex", b"original")}).json()["id"]
            key = client.post(
                "/api/jobs",
                json={"message": "go", "attachment_ids": [file], "agent_mode": "paper_review"},
            ).json()["id"]
            assert settled(client, key)["status"] == "failed"
        with TestClient(app) as client:
            client.post(f"/api/jobs/{key}/resume").raise_for_status()
            assert settled(client, key)["status"] == "completed"
            assert inventory.await_count == 1


def test_pause_queue_cancel_and_foreground_priority(tmp_path):
    import asyncio
    from threading import Event

    cfg = local(tmp_path)
    entered, release = Event(), Event()

    async def draft(*args, **kwargs):
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.01)
        return '{"candidates":[]}'

    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch("agentproject.runtime.paper_review.complete", draft),
        TestClient(app) as client,
    ):
        file = client.post("/api/files", files={"file": ("a.tex", b"body")}).json()["id"]
        data = {"message": "go", "attachment_ids": [file], "agent_mode": "paper_review"}
        key = client.post("/api/jobs", json=data).json()["id"]
        assert entered.wait(3)
        second = client.post("/api/jobs", json=data).json()["id"]
        assert client.get("/api/jobs").json()[0]["status"] == "queued"
        client.post(f"/api/jobs/{second}/cancel").raise_for_status()
        client.post(f"/api/jobs/{key}/pause").raise_for_status()
        release.set()
        assert settled(client, key)["status"] == "paused"
        assert settled(client, second)["status"] == "cancelled"
        client.post(f"/api/jobs/{key}/resume").raise_for_status()
        assert settled(client, key)["status"] == "completed"


async def test_foreground_precedes_another_node(tmp_path):
    import asyncio

    from agentproject.runtime.background import Scheduler

    s = local(tmp_path)
    manager = Scheduler(s)
    order = []

    async def run(fg):
        async with manager.slot(s, foreground=fg):
            order.append(fg)

    async with manager.slot(s):
        first = asyncio.create_task(run(True))
        await asyncio.sleep(0)
        second = asyncio.create_task(run(False))
    await asyncio.gather(first, second)
    assert order == [True, False]


def test_service_shutdown_resumes_general_tool_checkpoint(tmp_path):
    import asyncio
    import json
    from threading import Event

    from agentproject.runtime import agent_loop

    cfg = local(tmp_path).model_copy(update={"tool_protocol": "structured"})
    entered = Event()
    key = None
    with (
        patch("agentproject.main.get_settings", return_value=cfg),
        patch.object(agent_loop, "execute_calls", wraps=agent_loop.execute_calls) as execute,
    ):
        with TestClient(app) as client:
            file = client.post("/api/files", files={"file": ("a.txt", b"evidence")}).json()["id"]

            async def model(*args, **kwargs):
                if execute.await_count == 0:
                    return json.dumps(
                        {"tool": "read_attachment", "arguments": {"attachment_id": file}}
                    )
                entered.set()
                await asyncio.sleep(30)

            with patch.object(agent_loop, "complete", model):
                key = client.post(
                    "/api/jobs", json={"message": "read", "attachment_ids": [file]}
                ).json()["id"]
                assert entered.wait(4)
        with (
            patch.object(agent_loop, "complete", AsyncMock(return_value='{"answer":"evidence"}')),
            TestClient(app) as client,
        ):
            row = settled(client, key)
            assert row["status"] == "completed", row
            assert execute.await_count == 1
            assert client.get(f"/api/jobs/{key}").json()["answer"] == "evidence"
