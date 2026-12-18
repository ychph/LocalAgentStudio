import json
from io import BytesIO
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from agentproject.config import Settings
from agentproject.main import app


def test_workbench_paper_mode_resumes_and_checks_quotes(tmp_path):
    settings = Settings(_env_file=None, database_path=tmp_path / "agent.db", log_enabled=False,
                        mcp_enabled=False, memory_dream_enabled=False, memory_backend="sqlite")
    candidate = {"unit": "1", "kind": "text", "quote": "invented quotation",
                 "claim": "疑似问题", "suggestion": "回看原文"}
    verdict = {"candidate": 0, "status": "confirmed", "explanation": "确认",
               "source_id": "", "source_quote": ""}
    model = AsyncMock(side_effect=[json.dumps({"candidates": [candidate]}),
                                   json.dumps({"verdicts": [verdict]}), '{"candidates":[]}',
                                   '{"candidates":[]}'])
    with (patch("agentproject.main.get_settings", return_value=settings),
          patch("agentproject.runtime.paper_review.complete", model),
          patch("agentproject.runtime.dispatch.agent.ainvoke") as general, TestClient(app) as client):
        data = {"agent_mode": "paper_review", "message": "只检查内容", "model_id": "lm_studio"}
        assert 'id="agent-mode"' in client.get("/").text
        assert client.post("/api/chat", json=data).status_code == 422
        file = client.post("/api/files", files={"file": ("thesis.tex", b"original evidence\n" * 610)})
        file.raise_for_status()
        key = file.json()["id"]
        first = client.post("/api/chat", json={**data, "attachment_ids": [key]}).raise_for_status().json()
        assert first["paper_review"]["next_unit"] == 4
        assert first["paper_review"]["findings"][0]["status"] == "uncertain"
        assert first["memory_write"] == "skipped"
        resumed = {"agent_mode": "paper_review", "message": "继续", "conversation_id": first["conversation_id"]}
        body = client.post("/api/chat/stream", json=resumed).raise_for_status().text
        assert "event: failure" not in body
        result = next(json.loads(part.split("data: ", 1)[1]) for part in body.split("\n\n") if "event: done" in part)
        assert result["paper_review"]["start_unit"] == 4
        assert result["paper_review"]["next_unit"] == 5
        assert result["paper_review"]["scope"] == data["message"]
        assert "search_web" in result["paper_review"]["tools"]["collect_sources"]
        general.assert_not_called()
        original = model.await_args_list[0].args[0]
        review = model.await_args_list[1].args[0]
        assert "original evidence" in original[-1]["content"]
        assert original[1]["content"] != review[1]["content"]


def test_unavailable_vision_does_not_complete_pdf_layout(tmp_path):
    settings = Settings(_env_file=None, database_path=tmp_path / "agent.db", log_enabled=False,
                        model_vision_enabled=False, memory_dream_enabled=False, memory_backend="sqlite")
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    pdf = BytesIO()
    writer.write(pdf)
    with (patch("agentproject.main.get_settings", return_value=settings),
          patch("agentproject.runtime.paper_review.complete", new_callable=AsyncMock,
                return_value='{"candidates":[]}'),
          patch("agentproject.runtime.paper_review.execute_web") as web, TestClient(app) as client):
        upload = client.post("/api/files", files={"file": ("paper.pdf", pdf.getvalue())}).raise_for_status().json()
        result = client.post("/api/chat", json={"agent_mode": "paper_review", "message": "检查版式",
                                                "attachment_ids": [upload["id"]]}).raise_for_status().json()
        assert result["outcome"] == "partial"
        assert result["paper_review"]["pending_visual"] == ["paper.pdf 物理第 1 页"]
        web.assert_not_called()


def test_web_verification_uses_explicit_query_and_opened_source(tmp_path):
    settings = Settings(_env_file=None, database_path=tmp_path / "agent.db", log_enabled=False,
                        memory_dream_enabled=False, memory_backend="sqlite")
    candidate = {"unit": "1", "kind": "text", "quote": "reference metadata",
                 "claim": "文献页码不符", "suggestion": "使用出版方页码", "requires_external": True}
    verdict = {"candidate": 0, "status": "confirmed", "explanation": "来源有记录",
               "source_id": "W1", "source_quote": "pages 10–20"}
    model = AsyncMock(side_effect=[json.dumps({"candidates": [candidate]}),
                                   json.dumps({"verdicts": [verdict]})])
    url = "https://example.com/article"
    with (patch("agentproject.main.get_settings", return_value=settings),
          patch("agentproject.runtime.paper_review.complete", model),
          patch("agentproject.runtime.paper_review.execute_web", side_effect=[
              {"status": "ok", "links": [url]},
              {"status": "ok", "url": url, "stdout": "Official record, pages 10–20."},
          ]) as web, TestClient(app) as client):
        file = client.post("/api/files", files={"file": ("paper.tex", b"Private draft, reference metadata")})
        key = file.raise_for_status().json()["id"]
        result = client.post("/api/chat", json={"agent_mode": "paper_review", "message": "检查参考文献",
                                                "attachment_ids": [key], "paper_web_query": "Public article DOI"})
        findings = result.raise_for_status().json()["paper_review"]["findings"]
        assert findings[0]["status"] == "confirmed"
        assert findings[0]["url"] == url
        search, opened = [call.args[0] for call in web.call_args_list]
        assert (search.tool, search.query, opened.tool, opened.url) == (
            "search_web", "Public article DOI", "read_web", url)
