from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.storage.db import connect, initialize


def local(tmp_path):
    return Settings(_env_file=None, database_path=tmp_path / "agent.db", log_enabled=False,
                    mcp_enabled=False, memory_dream_enabled=False, memory_backend="sqlite")


def test_snapshot_upgrade_restart_and_deleted_attachment(tmp_path):
    settings = local(tmp_path)
    initialize(settings.database_path)
    with connect(settings.database_path) as db:
        db.execute("DROP TABLE task_snapshots")
        db.execute("DROP TABLE interrupted_tasks")
    graph = AsyncMock(return_value={"answer": "ok", "memories": []})
    with (patch("agentproject.main.get_settings", return_value=settings),
          patch("agentproject.runtime.dispatch.agent.ainvoke", graph),
          patch("agentproject.main.enqueue", return_value="skipped")):
        with TestClient(app) as client:
            key = client.post("/api/files", files={"file": ("sample.tex", b"evidence")}).json()["id"]
            first = client.post("/api/chat", json={"message": "read", "attachment_ids": [key],
                                "skill_names": ["sample"], "loop_version": "v4"}).raise_for_status().json()
        with TestClient(app) as client:
            retry = {"conversation_id": first["conversation_id"], "message": "retry",
                     "retry_message_id": first["turn_id"]}
            client.post("/api/chat", json=retry).raise_for_status()
            inputs = graph.await_args.args[0]
            assert inputs["attachment_ids"] == [key] and inputs["skill_names"] == ["sample"]
            assert inputs["settings"].loop_version == "v4"
            client.delete(f"/api/files/{key}").raise_for_status()
            assert client.post("/api/chat", json=retry).status_code == 409


def test_paper_scope_recheck_isolation_and_deep(tmp_path):
    settings = local(tmp_path)
    model = AsyncMock(return_value='{"candidates":[]}')
    with (patch("agentproject.main.get_settings", return_value=settings),
          patch("agentproject.runtime.paper_review.complete", model),
          patch("agentproject.main.enqueue", return_value="skipped"), TestClient(app) as client):
        key = client.post("/api/files", files={"file": ("paper.tex", b"SSIM 0.9 " * 3000)}).json()["id"]
        first = client.post("/api/chat", json={"agent_mode": "paper_review", "message": "private",
                            "paper_deep": True, "attachment_ids": [key]}).raise_for_status().json()
        assert model.await_count == 2
        data = {"conversation_id": first["conversation_id"], "agent_mode": "paper_review", "message": "numbers"}
        assert client.post("/api/chat", json=data).status_code == 422
        check = client.post("/api/chat", json={**data, "paper_action": "recheck", "paper_unit": 2})
        review = check.raise_for_status().json()["paper_review"]
        assert review["next_unit"] == 4 and review["scope"] == "private"
        following = client.post("/api/chat", json={**data, "paper_action": "scope"}).raise_for_status()
        review = following.json()["paper_review"]
        assert review["start_unit"] == 4 and review["scope"] == "numbers"
        with patch("agentproject.runtime.dispatch.agent.ainvoke", new_callable=AsyncMock,
                   return_value={"answer": "ok", "memories": []}) as general:
            client.post("/api/chat", json={"conversation_id": first["conversation_id"],
                                           "message": "hello"}).raise_for_status()
            assert "private" not in str(general.await_args.args[0]["history"])


def test_stream_interruption_recovery(tmp_path):
    import json

    settings = local(tmp_path)

    async def partial(*args, **kwargs):
        yield {"execute": {"new_receipts": [{"tool": "read_file", "path": "a", "status": "ok"}]}}
        raise RuntimeError("interrupted")

    with (patch("agentproject.main.get_settings", return_value=settings),
          patch("agentproject.runtime.dispatch.agent.astream", partial),
          patch("agentproject.main.enqueue", return_value="skipped"), TestClient(app) as client):
        body = client.post("/api/chat/stream", json={"message": "read"}).text
        assert "event: failure" in body and '"timing"' in body
        start = json.loads(body.split("data: ", 1)[1].splitlines()[0])
        with patch("agentproject.runtime.dispatch.agent.ainvoke", new_callable=AsyncMock,
                   return_value={"answer": "ok", "memories": []}) as graph:
            client.post("/api/chat", json={"message": "retry", "conversation_id": start["conversation_id"],
                                           "retry_message_id": start["turn_id"]}).raise_for_status()
            assert graph.await_args.args[0]["previous_task"]["recent_tools"][0]["path"] == "a"
        with connect(settings.database_path) as db:
            assert not db.execute("SELECT * FROM interrupted_tasks").fetchall()


def test_long_pdf_page_preserves_tail(tmp_path):
    from agentproject.runtime.paper_review import inventory_batch

    files = [{"id": "pdf", "suffix": ".pdf", "data": b"", "name": "a.pdf"}]
    with (patch("agentproject.runtime.paper_review.selected_inputs", return_value=files),
          patch("agentproject.runtime.paper_review.PdfReader") as pdf):
        pdf.return_value.is_encrypted = False
        page = pdf.return_value.pages[0]
        page.extract_text.return_value = "a" * 12000 + "tail"
        pdf.return_value.pages = [page]
        state = inventory_batch({"settings": local(tmp_path).model_copy(update={"model_vision_enabled": False}),
                                 "attachment_ids": ["pdf"], "conversation_id": "c"})
        assert state["total"] == 2 and state["batch"][1]["text"] == "tail"
